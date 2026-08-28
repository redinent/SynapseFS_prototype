import time
import os
import tempfile
import struct
import json
import torch

from synapsefs.io.safetensors_stream import LazySafetensorsReader, file_sha256
from synapsefs.core.artifact import create_diff_artifact, apply_diff_artifact

def save_test_safetensors(tensors_dict, output_path):
    raw_bytes = []
    header = {}
    offset = 0
    for k, t in tensors_dict.items():
        raw_b = t.contiguous().numpy().tobytes() if t.dtype != torch.bfloat16 else t.contiguous().view(torch.int16).numpy().tobytes()
        dtype_str = "F16" if t.dtype == torch.float16 else "BF16" if t.dtype == torch.bfloat16 else "F32"
        header[k] = {
            "dtype": dtype_str,
            "shape": list(t.shape),
            "data_offsets": [offset, offset + len(raw_b)]
        }
        offset += len(raw_b)
        raw_bytes.append(raw_b)

    h_json = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(output_path, "wb") as f:
        f.write(struct.pack("<Q", len(h_json)))
        f.write(h_json)
        for b in raw_bytes:
            f.write(b)

def benchmark_e2e():
    print("==================================================================")
    print("SynapseFS End-to-End Out-of-Core Diff Generation & Reconstruction")
    print("==================================================================")
    print()

    with tempfile.TemporaryDirectory() as tmp_dir:
        # 1. Base MLP
        base_mlp_path = "References/mlp_sample.safetensors"
        with LazySafetensorsReader(base_mlp_path) as reader_base:
            tensors_target = {k: reader_base.get_tensor(k).clone() for k in reader_base.get_tensor_names()}

        # Create permuted + fine-tuned target checkpoint
        P1 = torch.randperm(256)
        P2 = torch.randperm(128)
        tensors_target["layers.0.weight"] = tensors_target["layers.0.weight"][P1]
        tensors_target["layers.0.bias"] = tensors_target["layers.0.bias"][P1]
        tensors_target["layers.2.weight"] = tensors_target["layers.2.weight"][P2][:, P1]
        tensors_target["layers.2.bias"] = tensors_target["layers.2.bias"][P2]
        tensors_target["layers.4.weight"] = tensors_target["layers.4.weight"][:, P2]

        for k in tensors_target:
            tensors_target[k] += torch.randn_like(tensors_target[k]) * 0.0001

        target_mlp_path = os.path.join(tmp_dir, "target.safetensors")
        diff_path = os.path.join(tmp_dir, "model.syndiff")
        recon_path = os.path.join(tmp_dir, "reconstructed.safetensors")

        save_test_safetensors(tensors_target, target_mlp_path)
        raw_size = os.path.getsize(target_mlp_path)

        # 2. Benchmark diff artifact creation
        t0 = time.time()
        metrics = create_diff_artifact(base_mlp_path, target_mlp_path, diff_path, method="fmpp")
        diff_time = time.time() - t0
        diff_size = os.path.getsize(diff_path)

        # 3. Benchmark reconstruction
        t0 = time.time()
        apply_diff_artifact(base_mlp_path, diff_path, recon_path)
        recon_time = time.time() - t0

        # 4. Verify exact hash match
        orig_sha = file_sha256(target_mlp_path)
        recon_sha = file_sha256(recon_path)
        is_identical = (orig_sha == recon_sha)

        print(f"Original Target Size:     {raw_size / 1024:.2f} KB")
        print(f"Diff Artifact Size:       {diff_size / 1024:.2f} KB ({diff_size / raw_size * 100:.2f}%)")
        print(f"Diff Generation Time:     {diff_time:.4f}s")
        print(f"Reconstruction Time:      {recon_time:.4f}s")
        print(f"PCD Iterations:           {metrics['iterations']}")
        print(f"L2 Reduction:             {metrics['l2_reduction_pct']:.2f}%")
        print(f"Post-Alignment Corr:      {metrics['correlation']:.4f}")
        print(f"Byte-for-Byte Exact SHA:  {is_identical}")
        print(f"Original SHA256:          {orig_sha}")
        print(f"Reconstructed SHA256:     {recon_sha}")
        print("==================================================================")

if __name__ == "__main__":
    benchmark_e2e()
