import os
import struct
import json
import hashlib
import tempfile
import pytest
import torch

from synapsefs.io.safetensors_stream import LazySafetensorsReader, file_sha256
from synapsefs.core.artifact import create_diff_artifact, apply_diff_artifact
from synapsefs.alignment.engine import UnalignableCheckpointsError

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

def test_mlp_out_of_core_diff_and_reconstruction(tmp_path):
    base_mlp_path = "References/mlp_sample.safetensors"
    with LazySafetensorsReader(base_mlp_path) as reader_base:
        tensors_target = {k: reader_base.get_tensor(k).clone() for k in reader_base.get_tensor_names()}

    P1 = torch.randperm(256)
    P2 = torch.randperm(128)

    tensors_target["layers.0.weight"] = tensors_target["layers.0.weight"][P1]
    tensors_target["layers.0.bias"] = tensors_target["layers.0.bias"][P1]
    tensors_target["layers.2.weight"] = tensors_target["layers.2.weight"][P2][:, P1]
    tensors_target["layers.2.bias"] = tensors_target["layers.2.bias"][P2]
    tensors_target["layers.4.weight"] = tensors_target["layers.4.weight"][:, P2]

    # Add fine-tuning delta
    for k in tensors_target:
        tensors_target[k] += torch.randn_like(tensors_target[k]) * 0.0001

    target_path = str(tmp_path / "target_mlp.safetensors")
    diff_path = str(tmp_path / "mlp.syndiff")
    recon_path = str(tmp_path / "recon_mlp.safetensors")

    save_test_safetensors(tensors_target, target_path)

    # Create streaming diff
    metrics = create_diff_artifact(base_mlp_path, target_path, diff_path, method="fmpp")
    assert metrics["is_alignable"] is True
    assert metrics["correlation"] > 0.99
    assert os.path.exists(diff_path)
    assert os.path.getsize(diff_path) < os.path.getsize(target_path)

    # Apply diff and reconstruct
    apply_diff_artifact(base_mlp_path, diff_path, recon_path)

    # Byte-for-byte exact verification
    assert file_sha256(recon_path) == file_sha256(target_path), "Reconstructed checkpoint was not byte-identical!"

def test_cnn_out_of_core_diff_and_reconstruction(tmp_path):
    base_cnn_path = "References/cnn_sample.safetensors"
    with LazySafetensorsReader(base_cnn_path) as reader_base:
        tensors_target = {k: reader_base.get_tensor(k).clone() for k in reader_base.get_tensor_names()}

    P0 = torch.randperm(8)
    P1 = torch.randperm(16)

    # Group 0
    tensors_target["layers.0.weight"] = tensors_target["layers.0.weight"][P0]
    tensors_target["layers.0.bias"] = tensors_target["layers.0.bias"][P0]
    tensors_target["layers.1.weight"] = tensors_target["layers.1.weight"][P0]
    tensors_target["layers.1.bias"] = tensors_target["layers.1.bias"][P0]
    tensors_target["layers.1.running_mean"] = tensors_target["layers.1.running_mean"][P0]
    tensors_target["layers.1.running_var"] = tensors_target["layers.1.running_var"][P0]
    tensors_target["layers.4.weight"] = tensors_target["layers.4.weight"][:, P0, :, :]

    # Group 1
    tensors_target["layers.4.weight"] = tensors_target["layers.4.weight"][P1]
    tensors_target["layers.4.bias"] = tensors_target["layers.4.bias"][P1]
    tensors_target["layers.5.weight"] = tensors_target["layers.5.weight"][P1]
    tensors_target["layers.5.bias"] = tensors_target["layers.5.bias"][P1]
    tensors_target["layers.5.running_mean"] = tensors_target["layers.5.running_mean"][P1]
    tensors_target["layers.5.running_var"] = tensors_target["layers.5.running_var"][P1]

    # Add fine-tuning delta
    for k in tensors_target:
        tensors_target[k] += torch.randn_like(tensors_target[k]) * 0.0001

    target_path = str(tmp_path / "target_cnn.safetensors")
    diff_path = str(tmp_path / "cnn.syndiff")
    recon_path = str(tmp_path / "recon_cnn.safetensors")

    save_test_safetensors(tensors_target, target_path)

    metrics = create_diff_artifact(base_cnn_path, target_path, diff_path, method="fmpp")
    assert metrics["is_alignable"] is True
    assert metrics["correlation"] > 0.99

    apply_diff_artifact(base_cnn_path, diff_path, recon_path)
    assert file_sha256(recon_path) == file_sha256(target_path), "Reconstructed CNN was not byte-identical!"

def test_unalignable_rejection_streaming(tmp_path):
    base_mlp_path = "References/mlp_sample.safetensors"
    with LazySafetensorsReader(base_mlp_path) as reader_base:
        unrelated = {k: torch.randn_like(reader_base.get_tensor(k)) * 0.02 for k in reader_base.get_tensor_names()}

    unrelated_path = str(tmp_path / "unrelated.safetensors")
    diff_path = str(tmp_path / "unrelated.syndiff")
    save_test_safetensors(unrelated, unrelated_path)

    with pytest.raises(UnalignableCheckpointsError):
        create_diff_artifact(base_mlp_path, unrelated_path, diff_path, strict_alignable=True)
