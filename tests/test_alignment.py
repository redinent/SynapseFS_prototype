"""Isomorphic alignment engine + .syndiff artifact: recovery accuracy and byte-exactness."""
import os

import pytest
import torch

from synapsefs.alignment.engine import (
    align_models_pcd,
    align_models_pcd_streaming,
    UnalignableCheckpointsError,
)
from synapsefs.core.artifact import create_diff_artifact, apply_diff_artifact
from synapsefs.io.safetensors_stream import file_sha256
from synapsefs.parser.topology import (
    parse_safetensors_header,
    infer_permutation_groups,
    load_config,
    find_config_for_checkpoint,
)

from fixture_models import (
    make_mlp, make_cnn, permute_mlp, permute_cnn, perturb, save_checkpoint,
)


def _groups_for(path):
    shapes = parse_safetensors_header(path)
    cfg = load_config(find_config_for_checkpoint(path))
    return infer_permutation_groups(shapes, config=cfg)


# ---------------------------------------------------------------------------
# Permutation recovery
# ---------------------------------------------------------------------------

def test_mlp_pure_permutation_recovered_exactly(tmp_path):
    sd, cfg = make_mlp(depth=5, width=96, dtype=torch.float16, seed=10)
    sd_perm, truth = permute_mlp(sd, seed=11)

    base = save_checkpoint(sd, str(tmp_path / "a.safetensors"), cfg)
    target = save_checkpoint(sd_perm, str(tmp_path / "b.safetensors"), cfg)

    groups = _groups_for(target)
    perms, metrics = align_models_pcd_streaming(base, target, groups)

    # A pure permutation must align to zero residual distance.
    assert metrics["final_l2_dist"] < 1e-3
    assert metrics["correlation"] > 0.9999
    assert metrics["is_alignable"]

    # And the recovered permutation must be the exact inverse of the applied one.
    for g in groups:
        for i, p_true in truth.items():
            if f"layers.{i}.weight" in g.group_id:
                expected = torch.argsort(p_true)
                assert torch.equal(perms[g.group_id], expected), \
                    f"group {g.group_id}: recovered permutation differs from ground truth"


def test_mlp_permutation_plus_noise_recovered(tmp_path):
    sd, cfg = make_mlp(depth=4, width=64, dtype=torch.float16, seed=12)
    tuned = perturb(sd, scale=5e-3, seed=13)
    tuned_perm, truth = permute_mlp(tuned, seed=14)

    base = save_checkpoint(sd, str(tmp_path / "a.safetensors"), cfg)
    target = save_checkpoint(tuned_perm, str(tmp_path / "b.safetensors"), cfg)

    groups = _groups_for(target)
    perms, metrics = align_models_pcd_streaming(base, target, groups)
    assert metrics["is_alignable"]

    hits = total = 0
    for g in groups:
        for i, p_true in truth.items():
            if f"layers.{i}.weight" in g.group_id:
                expected = torch.argsort(p_true)
                hits += int((perms[g.group_id] == expected).sum())
                total += expected.numel()
    assert total > 0
    assert hits / total == 1.0, f"permutation recovery accuracy {hits}/{total}"


def test_in_memory_and_streaming_agree(tmp_path):
    sd, cfg = make_mlp(depth=4, width=48, dtype=torch.float32, seed=15)
    tuned_perm, _ = permute_mlp(perturb(sd, scale=1e-3, seed=16), seed=17)

    base = save_checkpoint(sd, str(tmp_path / "a.safetensors"), cfg)
    target = save_checkpoint(tuned_perm, str(tmp_path / "b.safetensors"), cfg)
    groups = _groups_for(target)

    _, perms_mem, m_mem = align_models_pcd(sd, tuned_perm, groups)
    perms_str, m_str = align_models_pcd_streaming(base, target, groups,
                                                  device=torch.device("cpu"))
    for gid in perms_mem:
        assert torch.equal(perms_mem[gid].cpu(), perms_str[gid].cpu())
    assert abs(m_mem["final_l2_dist"] - m_str["final_l2_dist"]) < 1e-3


def test_unalignable_checkpoints_detected(tmp_path):
    # Two independently initialised models of the same architecture share no
    # functional structure; the engine must say so rather than force a match.
    sd_a, cfg = make_mlp(depth=4, width=64, dtype=torch.float16, seed=20)
    sd_b, _ = make_mlp(depth=4, width=64, dtype=torch.float16, seed=999)

    base = save_checkpoint(sd_a, str(tmp_path / "a.safetensors"), cfg)
    target = save_checkpoint(sd_b, str(tmp_path / "b.safetensors"), cfg)

    with pytest.raises(UnalignableCheckpointsError):
        create_diff_artifact(base, target, str(tmp_path / "out.syndiff"),
                             strict_alignable=True)
    assert not os.path.exists(tmp_path / "out.syndiff")


# ---------------------------------------------------------------------------
# .syndiff artifact: byte-exact reconstruction (clause 1.f)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_artifact_roundtrip_byte_exact_mlp(tmp_path, dtype):
    sd, cfg = make_mlp(depth=4, width=64, dtype=dtype, seed=30)
    tuned_perm, _ = permute_mlp(perturb(sd, scale=1e-3, seed=31), seed=32)

    base = save_checkpoint(sd, str(tmp_path / "base.safetensors"), cfg)
    target = save_checkpoint(tuned_perm, str(tmp_path / "target.safetensors"), cfg)
    diff = str(tmp_path / "d.syndiff")
    recon = str(tmp_path / "recon.safetensors")

    metrics = create_diff_artifact(base, target, diff)
    apply_diff_artifact(base, diff, recon)

    assert file_sha256(recon) == file_sha256(target), "reconstruction is not byte-exact"
    assert metrics["artifact_ratio"] < 0.70, \
        f"aligned near-identical models should delta well, got {metrics['artifact_ratio']:.2f}"


def test_artifact_roundtrip_byte_exact_cnn_with_batchnorm(tmp_path):
    # Covers conv channel permutations, BN affine + running-stat binding, the
    # conv->flatten->linear block permutation, and int64 raw passthrough.
    sd, cfg = make_cnn(dtype=torch.float16, seed=40)
    tuned_perm, _ = permute_cnn(perturb(sd, scale=1e-3, seed=41), seed=42)

    base = save_checkpoint(sd, str(tmp_path / "base.safetensors"), cfg)
    target = save_checkpoint(tuned_perm, str(tmp_path / "target.safetensors"), cfg)
    diff = str(tmp_path / "d.syndiff")
    recon = str(tmp_path / "recon.safetensors")

    metrics = create_diff_artifact(base, target, diff)
    apply_diff_artifact(base, diff, recon)

    assert file_sha256(recon) == file_sha256(target)
    assert metrics["final_l2_dist"] < 0.5, "CNN alignment failed to undo the permutation"


def test_artifact_roundtrip_cnn_shape_only_no_config(tmp_path):
    # Without a config.json the shape heuristic must still find the flatten boundary.
    sd, _ = make_cnn(dtype=torch.float16, seed=43)
    tuned_perm, _ = permute_cnn(perturb(sd, scale=1e-3, seed=44), seed=45)

    base = save_checkpoint(sd, str(tmp_path / "base.safetensors"))
    target = save_checkpoint(tuned_perm, str(tmp_path / "target.safetensors"))
    diff = str(tmp_path / "d.syndiff")
    recon = str(tmp_path / "recon.safetensors")

    create_diff_artifact(base, target, diff, config_path=False)
    apply_diff_artifact(base, diff, recon)
    assert file_sha256(recon) == file_sha256(target)


def test_artifact_preserves_safetensors_metadata(tmp_path):
    # Byte-exact includes the header: user __metadata__ must survive.
    sd, cfg = make_mlp(depth=3, width=32, dtype=torch.float16, seed=50)
    tuned, _ = permute_mlp(perturb(sd, scale=1e-3, seed=51), seed=52)

    base = save_checkpoint(sd, str(tmp_path / "base.safetensors"), cfg)
    target = save_checkpoint(tuned, str(tmp_path / "target.safetensors"), cfg,
                             metadata={"format": "pt", "trained_by": "synapsefs-test"})
    diff = str(tmp_path / "d.syndiff")
    recon = str(tmp_path / "recon.safetensors")

    create_diff_artifact(base, target, diff)
    apply_diff_artifact(base, diff, recon)
    assert file_sha256(recon) == file_sha256(target)

    from safetensors import safe_open
    with safe_open(recon, framework="pt") as f:
        assert f.metadata()["trained_by"] == "synapsefs-test"


def test_artifact_special_float_values_survive(tmp_path):
    # A checkpoint containing inf/nan (diverged training, masked weights) must still
    # reconstruct byte-exactly.
    sd, cfg = make_mlp(depth=4, width=64, dtype=torch.float16, seed=53)
    tuned = perturb(sd, scale=1e-3, seed=54)
    w = tuned["layers.1.weight"].clone()
    w[0, 0] = float("inf")
    w[1, 1] = float("-inf")
    w[2, 2] = float("nan")
    w[3, 3] = -0.0
    tuned["layers.1.weight"] = w

    base = save_checkpoint(sd, str(tmp_path / "base.safetensors"), cfg)
    target = save_checkpoint(tuned, str(tmp_path / "target.safetensors"), cfg)
    diff = str(tmp_path / "d.syndiff")
    recon = str(tmp_path / "recon.safetensors")

    create_diff_artifact(base, target, diff)
    apply_diff_artifact(base, diff, recon)
    assert file_sha256(recon) == file_sha256(target)


def test_schema_mismatch_rejected(tmp_path):
    sd_a, cfg = make_mlp(depth=3, width=32, dtype=torch.float16, seed=60)
    sd_b, cfg_b = make_mlp(depth=3, width=48, dtype=torch.float16, seed=60)

    base = save_checkpoint(sd_a, str(tmp_path / "a.safetensors"), cfg)
    target = save_checkpoint(sd_b, str(tmp_path / "b.safetensors"), cfg_b)

    from synapsefs.core.artifact import SchemaMismatchError
    with pytest.raises(SchemaMismatchError):
        create_diff_artifact(base, target, str(tmp_path / "d.syndiff"))
