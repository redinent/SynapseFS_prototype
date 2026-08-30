import struct
import json
import os
import io
from typing import Dict, List, Optional, Tuple
import torch

from synapsefs.parser.topology import parse_safetensors_header, infer_permutation_groups, PermutationGroup
from synapsefs.io.safetensors_stream import LazySafetensorsReader, file_sha256
from synapsefs.alignment.engine import (
    align_models_pcd_streaming,
    apply_permutation_to_tensor,
    build_axis_group_index,
    UnalignableCheckpointsError
)
from synapsefs.core.compression import compress_residual, decompress_residual

class SchemaMismatchError(Exception):
    pass

MAGIC = b"SYNDIFF\x01"

def create_diff_artifact(
    base_checkpoint_path: str,
    target_checkpoint_path: str,
    output_diff_path: str,
    method: str = "fmpp",
    config_path: Optional[str] = None,
    max_iters: int = 10,
    confidence_threshold: float = 0.40,
    strict_alignable: bool = True
) -> Dict[str, any]:
    """
    Creates a compact, self-sufficient diff artifact between base and target checkpoints.
    Executes fully out-of-core: streams tensors sequentially from disk without loading
    the full models into memory.
    
    The resulting artifact (.syndiff) stores:
      1. The target checkpoint's exact header metadata (for 100% byte-exact reconstruction).
      2. The discovered permutation mappings across all layer groups.
      3. The FM++ compressed tensor residuals.
    """
    # 1. Parse topology from safetensors headers (pure Python, zero tensor load)
    target_shapes = parse_safetensors_header(target_checkpoint_path)
    groups = infer_permutation_groups(target_shapes)
    
    # 2. Out-of-core alignment via PCD
    perms, align_metrics = align_models_pcd_streaming(
        base_checkpoint_path,
        target_checkpoint_path,
        groups,
        max_iters=max_iters,
        confidence_threshold=confidence_threshold,
        strict_alignable=strict_alignable
    )
    
    # Map (tensor_name, axis) -> (group_id, block_size)
    tensor_axis_to_group = build_axis_group_index(groups)

    # 3. Stream tensors, align target to base, compress residual, and write payload
    temp_payload_path = output_diff_path + ".tmp_payload"
    tensor_entries = []
    
    total_raw_bytes = 0
    total_comp_bytes = 0
    
    with LazySafetensorsReader(base_checkpoint_path) as reader_base, \
         LazySafetensorsReader(target_checkpoint_path) as reader_target, \
         open(temp_payload_path, "wb") as f_payload:
         
        target_names = reader_target.get_tensor_names()
        raw_header_str = reader_target.get_raw_header_bytes().decode("utf-8")
        
        base_names = reader_base.get_tensor_names()
        
        for name in target_names:
            if name not in base_names:
                raise SchemaMismatchError(f"Tensor '{name}' not found in base checkpoint.")
            t_base = reader_base.get_tensor(name)
            t_target = reader_target.get_tensor(name)
            if t_base.shape != t_target.shape or t_base.dtype != t_target.dtype:
                raise SchemaMismatchError(
                    f"Schema mismatch for tensor '{name}': base is {t_base.shape} {t_base.dtype}, "
                    f"target is {t_target.shape} {t_target.dtype}"
                )
            
            total_raw_bytes += t_target.numel() * t_target.element_size()
            
            # Align t_target to t_base along each permuted axis
            t_aligned = t_target.clone()
            for axis in (0, 1):
                key = (name, axis)
                if key in tensor_axis_to_group:
                    gid, block = tensor_axis_to_group[key]
                    t_aligned = apply_permutation_to_tensor(t_aligned, perms[gid], axis, block)
                    
            # Compress residual using FM++
            comp_delta = compress_residual(t_aligned, t_base, method=method)
            comp_len = len(comp_delta)
            total_comp_bytes += comp_len
            
            f_payload.write(comp_delta)
            
            tensor_entries.append({
                "name": name,
                "comp_len": comp_len,
                "dtype": str(t_target.dtype).replace("torch.", ""),
                "shape": list(t_target.shape)
            })
            
            del t_base, t_target, t_aligned
            
    # 4. Construct container header
    container_header = {
        "format": "SynapseFS Diff Container",
        "version": 1,
        "compression_method": method,
        "target_header_raw": raw_header_str,
        "permutations": {gid: p.tolist() for gid, p in perms.items()},
        "tensor_entries": tensor_entries,
        "metrics": align_metrics
    }
    
    header_json_bytes = json.dumps(container_header).encode("utf-8")
    header_len = len(header_json_bytes)
    
    # 5. Assemble final .syndiff file
    with open(output_diff_path, "wb") as f_out:
        f_out.write(MAGIC)
        f_out.write(struct.pack("<Q", header_len))
        f_out.write(header_json_bytes)
        with open(temp_payload_path, "rb") as f_in:
            while chunk := f_in.read(1048576):
                f_out.write(chunk)
                
    os.remove(temp_payload_path)
    
    ratio = (total_comp_bytes / (total_raw_bytes + 1e-12)) * 100.0
    align_metrics["compression_ratio_pct"] = ratio
    align_metrics["raw_size_bytes"] = total_raw_bytes
    align_metrics["diff_size_bytes"] = os.path.getsize(output_diff_path)
    
    return align_metrics

def apply_diff_artifact(
    base_checkpoint_path: str,
    diff_artifact_path: str,
    output_target_checkpoint_path: str
) -> None:
    """
    Reconstructs the target checkpoint byte-for-byte identically from the base checkpoint
    and the self-sufficient diff artifact. Streams layer-by-layer to maintain minimum RAM footprint.
    """
    with open(diff_artifact_path, "rb") as f_diff:
        magic = f_diff.read(8)
        if magic != MAGIC:
            raise ValueError(f"Invalid diff artifact format: expected magic {MAGIC}, got {magic}")
            
        header_len = struct.unpack("<Q", f_diff.read(8))[0]
        header_json_bytes = f_diff.read(header_len)
        container_header = json.loads(header_json_bytes.decode("utf-8"))
        
        method = container_header["compression_method"]
        target_header_raw = container_header["target_header_raw"].encode("utf-8")
        perms = {gid: torch.tensor(p) for gid, p in container_header["permutations"].items()}
        # Invert permutations to revert alignment: inv_P = argsort(P)
        inv_perms = {gid: torch.argsort(p) for gid, p in perms.items()}
        tensor_entries = container_header["tensor_entries"]
        
        # Build tensor_axis_to_group from shapes in target_header_raw
        target_schema = json.loads(container_header["target_header_raw"])
        target_shapes = {k: tuple(v["shape"]) for k, v in target_schema.items() if k != "__metadata__"}
        groups = infer_permutation_groups(target_shapes)
        tensor_axis_to_group = build_axis_group_index(groups)

        # Write reconstructed safetensors file
        # First write target safetensors header length and raw header bytes
        with open(output_target_checkpoint_path, "wb") as f_out, \
             LazySafetensorsReader(base_checkpoint_path) as reader_base:
             
            f_out.write(struct.pack("<Q", len(target_header_raw)))
            f_out.write(target_header_raw)
            
            # For each tensor in target schema order
            for entry in tensor_entries:
                name = entry["name"]
                comp_len = entry["comp_len"]
                comp_bytes = f_diff.read(comp_len)
                
                t_base = reader_base.get_tensor(name)
                # Decompress residual to get aligned target tensor
                t_aligned = decompress_residual(comp_bytes, t_base, method=method)
                
                # Invert permutations to restore exact original target tensor
                t_target = t_aligned.clone()
                for axis in (1, 0): # invert in reverse order
                    key = (name, axis)
                    if key in tensor_axis_to_group:
                        gid, block = tensor_axis_to_group[key]
                        t_target = apply_permutation_to_tensor(t_target, inv_perms[gid], axis, block)
                        
                # Write tensor binary data
                t_contig = t_target.contiguous()
                if t_contig.dtype == torch.bfloat16:
                    raw_bytes = t_contig.view(torch.int16).numpy().tobytes()
                else:
                    raw_bytes = t_contig.numpy().tobytes()
                    
                f_out.write(raw_bytes)
                del t_base, t_aligned, t_target
