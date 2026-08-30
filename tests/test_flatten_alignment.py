"""
Regression tests for the conv -> flatten -> linear permutation boundary (audit finding H1).

The shape under test is exactly that of `References/cnn_sample_config.json`:

    conv2d(3->8) -> bn -> relu -> maxpool -> conv2d(8->16) -> bn -> relu -> maxpool
      -> flatten -> linear(1024 -> 10)

Before the fix, `infer_permutation_groups` linked a layer's output to the next layer's
axis 1 only when `next_shape[1] == out_dim`. Across the flatten the classifier's
`in_features` is `channels * H * W` (16 * 64 = 1024), the test failed, and the 16-channel
group was never linked to the classifier -- which holds 87% of this model's parameters.
Aligning a function-preserving permutation therefore left a residual of ~94% of the
original size instead of ~28%.

These tests cover the topology inference, the block-permutation primitive, ground-truth
recovery through PCD (in-memory and streaming), the end-to-end residual ratio, and
byte-exact reconstruction through both the artifact and the mount reader.
"""

import json
import os
import struct
import tempfile

import pytest
import torch
import torch.nn as nn

from synapsefs.alignment.engine import (
    align_models_pcd,
    align_models_pcd_streaming,
    apply_permutation_to_tensor,
    apply_permutations_to_state_dict,
    build_axis_group_index,
    expand_block_permutation,
)
from synapsefs.core.artifact import apply_diff_artifact, create_diff_artifact
from synapsefs.mount.virtual_reader import VirtualSafetensorsReader
from synapsefs.parser.topology import (
    infer_permutation_groups,
    parse_safetensors_header,
)

CNN_FIXTURE = "References/cnn_sample.safetensors"
MLP_FIXTURE = "References/mlp_sample.safetensors"

# Spatial extent of the flattened feature map in cnn_sample_config.json:
# 32x32 input, two stride-2 max-pools -> 8x8 -> 64 slots per channel.
SPATIAL = 64
CONV2_CHANNELS = 16


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

_ST_DTYPE = {
    torch.float16: "F16",
    torch.bfloat16: "BF16",
    torch.float32: "F32",
}


def write_safetensors(state_dict, path):
    """Minimal safetensors writer so these tests need no `safetensors` package."""
    header = {}
    chunks = []
    offset = 0
    for name, t in state_dict.items():
        t = t.contiguous()
        raw = (t.view(torch.int16) if t.dtype == torch.bfloat16 else t).numpy().tobytes()
        header[name] = {
            "dtype": _ST_DTYPE[t.dtype],
            "shape": list(t.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        offset += len(raw)
        chunks.append(raw)
    header_json = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(header_json)))
        f.write(header_json)
        for chunk in chunks:
            f.write(chunk)
    return path


class FlattenCNN(nn.Module):
    """`cnn_sample_config.json` as an executable model; parameter names match the fixture."""

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(3, 8, 3, stride=1, padding=1, bias=True),   # 0
            nn.BatchNorm2d(8),                                    # 1
            nn.ReLU(),                                            # 2
            nn.MaxPool2d(2, 2),                                   # 3
            nn.Conv2d(8, 16, 3, stride=1, padding=1, bias=True),  # 4
            nn.BatchNorm2d(16),                                   # 5
            nn.ReLU(),                                            # 6
            nn.MaxPool2d(2, 2),                                   # 7
            nn.Flatten(),                                         # 8
            nn.Linear(1024, 10, bias=True),                       # 9
        )

    def forward(self, x):
        return self.layers(x)


def cnn_state_dict(seed, dtype=torch.float32):
    """Float-only state dict in fixture order (int64 num_batches_tracked dropped)."""
    torch.manual_seed(seed)
    model = FlattenCNN().eval()
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.running_mean.normal_(0.0, 0.5)
                m.running_var.uniform_(0.5, 1.5)
    sd = {
        k: v.detach().clone().to(dtype)
        for k, v in model.state_dict().items()
        if v.dtype.is_floating_point
    }
    return model, dict(sorted(sd.items()))


def permute_conv2_function_preserving(sd, perm):
    """
    Relabels conv-2's 16 output channels by `perm` (out[i] <- in[perm[i]]) and carries the
    relabelling through BN-5 and, in blocks of SPATIAL columns, the flattened classifier
    input. The result computes the identical function.
    """
    out = {k: v.clone() for k, v in sd.items()}
    out["layers.4.weight"] = sd["layers.4.weight"][perm]
    out["layers.4.bias"] = sd["layers.4.bias"][perm]
    for suffix in ("weight", "bias", "running_mean", "running_var"):
        out[f"layers.5.{suffix}"] = sd[f"layers.5.{suffix}"][perm]
    out["layers.9.weight"] = sd["layers.9.weight"][:, expand_block_permutation(perm, SPATIAL)]
    return out


def permute_conv1_function_preserving(sd, perm):
    """Relabels conv-1's 8 output channels; conv-2 consumes them on its axis 1 (no flatten)."""
    out = {k: v.clone() for k, v in sd.items()}
    out["layers.0.weight"] = sd["layers.0.weight"][perm]
    out["layers.0.bias"] = sd["layers.0.bias"][perm]
    for suffix in ("weight", "bias", "running_mean", "running_var"):
        out[f"layers.1.{suffix}"] = sd[f"layers.1.{suffix}"][perm]
    out["layers.4.weight"] = sd["layers.4.weight"][:, perm, :, :]
    return out


def group_of(groups, weight_name):
    for g in groups:
        if any(ax.tensor_name == weight_name and ax.axis == 0 for ax in g.axes):
            return g
    raise AssertionError(f"no group owns axis 0 of {weight_name}")


def axis_entry(group, tensor_name, axis):
    for ax in group.axes:
        if ax.tensor_name == tensor_name and ax.axis == axis:
            return ax
    return None


def residual_ratio(base_sd, target_sd):
    """||target - base|| / ||target||, the quantity the delta codec has to encode."""
    num = sum(torch.norm(target_sd[k].float() - base_sd[k].float()).item() ** 2 for k in target_sd)
    den = sum(torch.norm(target_sd[k].float()).item() ** 2 for k in target_sd)
    return (num / den) ** 0.5


# ---------------------------------------------------------------------------
# 1. topology inference
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not os.path.exists(CNN_FIXTURE), reason="cnn_sample.safetensors not found")
def test_flatten_boundary_linked_on_provided_fixture():
    """The 16-channel conv group must reach the classifier's input axis in 64-wide blocks."""
    groups = infer_permutation_groups(parse_safetensors_header(CNN_FIXTURE))
    conv2 = group_of(groups, "layers.4.weight")

    entry = axis_entry(conv2, "layers.9.weight", 1)
    assert entry is not None, "conv2 -> flatten -> classifier link is missing (audit H1)"
    assert entry.block_size == SPATIAL
    assert conv2.size == CONV2_CHANNELS
    # 16 groups x 64 slots must exactly cover the classifier's 1024 inputs.
    assert conv2.size * entry.block_size == 1024


@pytest.mark.skipif(not os.path.exists(CNN_FIXTURE), reason="cnn_sample.safetensors not found")
def test_ordinary_axes_keep_block_size_one():
    """conv1 -> conv2 has no flatten between it, so it stays a plain column permutation."""
    groups = infer_permutation_groups(parse_safetensors_header(CNN_FIXTURE))
    conv1 = group_of(groups, "layers.0.weight")
    entry = axis_entry(conv1, "layers.4.weight", 1)
    assert entry is not None and entry.block_size == 1
    for ax in conv1.axes:
        assert ax.block_size == 1


@pytest.mark.skipif(not os.path.exists(MLP_FIXTURE), reason="mlp_sample.safetensors not found")
def test_mlp_topology_unchanged():
    """No false-positive blocking on an MLP: every linear-to-linear link is exact-width."""
    groups = infer_permutation_groups(parse_safetensors_header(MLP_FIXTURE))
    assert len(groups) == 3
    for g in groups:
        for ax in g.axes:
            assert ax.block_size == 1, f"{ax.tensor_name}:{ax.axis} wrongly blocked"


def test_global_average_pool_cnn_links_without_blocking():
    """With GAP the classifier's in_features == channels, so the plain link still wins."""
    shapes = {
        "conv1.weight": (8, 3, 3, 3),
        "conv2.weight": (16, 8, 3, 3),
        "fc.weight": (10, 16),
    }
    conv2 = group_of(infer_permutation_groups(shapes), "conv2.weight")
    entry = axis_entry(conv2, "fc.weight", 1)
    assert entry is not None and entry.block_size == 1


def test_non_divisible_in_features_is_not_linked():
    """A width that is not a multiple of the channel count cannot be a channel-major flatten."""
    shapes = {
        "conv1.weight": (8, 3, 3, 3),
        "conv2.weight": (16, 8, 3, 3),
        "fc.weight": (10, 1000),  # 1000 % 16 != 0
    }
    conv2 = group_of(infer_permutation_groups(shapes), "conv2.weight")
    assert axis_entry(conv2, "fc.weight", 1) is None


def test_linear_to_wider_linear_is_not_treated_as_flatten():
    """Only a 4D producer can sit behind a flatten; linear -> linear must not be blocked."""
    shapes = {
        "fc1.weight": (16, 32),
        "fc2.weight": (10, 64),  # 64 = 16 * 4, but fc1 is not a conv
    }
    fc1 = group_of(infer_permutation_groups(shapes), "fc1.weight")
    assert axis_entry(fc1, "fc2.weight", 1) is None


def test_digitless_classifier_head_sorts_last_and_links():
    """
    VGG/AlexNet naming: the head has no digit in its name. Sorting on embedded integers
    alone placed `classifier.weight` first, so the last conv had no successor and the
    flatten link could never be formed regardless of the shape test.
    """
    shapes = {
        "features.0.weight": (8, 3, 3, 3),
        "features.3.weight": (16, 8, 3, 3),
        "classifier.weight": (10, 1024),
    }
    groups = infer_permutation_groups(shapes)
    conv2 = group_of(groups, "features.3.weight")
    entry = axis_entry(conv2, "classifier.weight", 1)
    assert entry is not None, "digit-less head was not recognised as the successor layer"
    assert entry.block_size == SPATIAL


def test_only_the_deepest_conv_may_claim_a_flatten_link():
    """
    A strict multiple is weaker evidence than an exact match, so an earlier conv must not
    grab a linear layer's input axis. Here two module paths interleave under numeric sorting
    (`features.0` ties with `classifier.0`), which used to hand `features.0` a bogus 98-wide
    block link into the classifier. Degrading to "no link" is correct; a wrong block link
    would produce a meaningless alignment.
    """
    shapes = {
        "features.0.weight": (64, 3, 3, 3),
        "features.5.weight": (128, 64, 3, 3),
        "classifier.0.weight": (4096, 6272),   # 6272 == 128 * 49, but also 64 * 98
        "classifier.3.weight": (1000, 4096),
    }
    groups = infer_permutation_groups(shapes)
    first_conv = group_of(groups, "features.0.weight")
    assert axis_entry(first_conv, "classifier.0.weight", 1) is None
    for g in groups:
        for ax in g.axes:
            assert ax.block_size == 1 or ax.tensor_name == "classifier.0.weight"


def test_block_size_survives_axis_index_construction():
    """`build_axis_group_index` is the single lookup path; it must carry the block factor."""
    groups = infer_permutation_groups({
        "conv1.weight": (8, 3, 3, 3),
        "conv2.weight": (16, 8, 3, 3),
        "fc.weight": (10, 1024),
    })
    index = build_axis_group_index(groups)
    conv2_gid = group_of(groups, "conv2.weight").group_id
    assert index[("fc.weight", 1)] == (conv2_gid, SPATIAL)
    assert index[("conv2.weight", 1)][1] == 1


# ---------------------------------------------------------------------------
# 2. the block-permutation primitive
# ---------------------------------------------------------------------------

def test_expand_block_permutation_identity_for_block_one():
    perm = torch.randperm(32)
    assert torch.equal(expand_block_permutation(perm, 1), perm)
    assert torch.equal(expand_block_permutation(perm, 0), perm)


def test_expand_block_permutation_is_a_permutation():
    torch.manual_seed(0)
    perm = torch.randperm(CONV2_CHANNELS)
    expanded = expand_block_permutation(perm, SPATIAL)
    assert expanded.numel() == CONV2_CHANNELS * SPATIAL
    assert torch.equal(torch.sort(expanded).values, torch.arange(CONV2_CHANNELS * SPATIAL))
    # Each destination block is a contiguous source block with spatial order intact.
    for i, src in enumerate(perm.tolist()):
        block = expanded[i * SPATIAL:(i + 1) * SPATIAL]
        assert torch.equal(block, torch.arange(src * SPATIAL, (src + 1) * SPATIAL))


def test_expand_block_permutation_inverse_round_trips():
    torch.manual_seed(1)
    perm = torch.randperm(CONV2_CHANNELS)
    w = torch.randn(10, CONV2_CHANNELS * SPATIAL)
    permuted = apply_permutation_to_tensor(w, perm, 1, SPATIAL)
    restored = apply_permutation_to_tensor(permuted, torch.argsort(perm), 1, SPATIAL)
    assert torch.equal(restored, w)


def test_block_permutation_rejects_size_mismatch():
    w = torch.randn(10, 1000)
    with pytest.raises(ValueError, match="Block permutation size mismatch"):
        apply_permutation_to_tensor(w, torch.randperm(CONV2_CHANNELS), 1, SPATIAL)


def test_block_permutation_preserves_forward_output():
    """
    The layout assumption itself: PyTorch flattens (N,C,H,W) channel-major, so relabelling
    conv channels plus block-permuting the classifier input is function-preserving. If this
    fails, the block index arithmetic is wrong, not just the topology.
    """
    torch.manual_seed(7)
    model, sd = cnn_state_dict(seed=7)
    perm = torch.randperm(CONV2_CHANNELS)
    permuted = permute_conv2_function_preserving(sd, perm)

    x = torch.randn(4, 3, 32, 32)
    with torch.no_grad():
        y_ref = model(x)
        model.load_state_dict(permuted, strict=False)
        y_perm = model(x)

    assert torch.allclose(y_ref, y_perm, atol=1e-5), "block permutation is not function-preserving"


def test_column_permutation_would_not_preserve_forward_output():
    """
    Control: the pre-fix behaviour (permuting 1024 columns as if they were channels) is not
    function-preserving, confirming the block factor is load-bearing.
    """
    torch.manual_seed(7)
    model, sd = cnn_state_dict(seed=7)
    perm = torch.randperm(CONV2_CHANNELS)
    wrong = permute_conv2_function_preserving(sd, perm)
    # Undo the block permutation and apply a flat 1024-wide one instead.
    wrong["layers.9.weight"] = sd["layers.9.weight"][:, torch.randperm(1024)]

    x = torch.randn(4, 3, 32, 32)
    with torch.no_grad():
        y_ref = model(x)
        model.load_state_dict(wrong, strict=False)
        y_wrong = model(x)

    assert not torch.allclose(y_ref, y_wrong, atol=1e-3)


def test_apply_permutations_to_state_dict_honours_blocks():
    torch.manual_seed(3)
    _, sd = cnn_state_dict(seed=3)
    groups = infer_permutation_groups({k: tuple(v.shape) for k, v in sd.items()})
    conv2 = group_of(groups, "layers.4.weight")

    perm = torch.randperm(CONV2_CHANNELS)
    moved = apply_permutations_to_state_dict(sd, groups, {conv2.group_id: perm})
    expected = permute_conv2_function_preserving(sd, perm)
    assert torch.equal(moved["layers.9.weight"], expected["layers.9.weight"])
    assert torch.equal(moved["layers.4.weight"], expected["layers.4.weight"])


# ---------------------------------------------------------------------------
# 3. ground-truth permutation recovery (in-memory PCD)
# ---------------------------------------------------------------------------

def test_pcd_recovers_permutation_across_flatten():
    """The audit's failing case: permute the 16-channel group that crosses the flatten."""
    torch.manual_seed(11)
    _, base = cnn_state_dict(seed=11)
    perm = torch.randperm(CONV2_CHANNELS)
    target = permute_conv2_function_preserving(base, perm)

    groups = infer_permutation_groups({k: tuple(v.shape) for k, v in base.items()})
    conv2 = group_of(groups, "layers.4.weight")

    aligned, perms, metrics = align_models_pcd(base, target, groups, max_iters=10)

    assert torch.equal(perms[conv2.group_id], torch.argsort(perm)), "ground truth not recovered"
    assert metrics["correlation"] > 0.999, metrics
    assert metrics["l2_reduction_pct"] > 99.9, metrics
    for k in base:
        assert torch.allclose(aligned[k], base[k], atol=1e-6), k


def test_pcd_recovers_both_groups_when_both_permuted():
    torch.manual_seed(12)
    _, base = cnn_state_dict(seed=12)
    p1, p2 = torch.randperm(8), torch.randperm(CONV2_CHANNELS)
    target = permute_conv1_function_preserving(base, p1)
    target = permute_conv2_function_preserving(target, p2)

    groups = infer_permutation_groups({k: tuple(v.shape) for k, v in base.items()})
    conv1 = group_of(groups, "layers.0.weight")
    conv2 = group_of(groups, "layers.4.weight")

    _, perms, metrics = align_models_pcd(base, target, groups, max_iters=10)

    assert torch.equal(perms[conv1.group_id], torch.argsort(p1))
    assert torch.equal(perms[conv2.group_id], torch.argsort(p2))
    assert metrics["correlation"] > 0.999, metrics


def test_pcd_recovers_permutation_under_fine_tune_noise():
    """Permuted *and* fine-tuned, which is the realistic commit-to-commit case."""
    torch.manual_seed(13)
    _, base = cnn_state_dict(seed=13)
    perm = torch.randperm(CONV2_CHANNELS)
    target = permute_conv2_function_preserving(base, perm)
    target = {k: v + torch.randn_like(v) * 0.001 for k, v in target.items()}

    groups = infer_permutation_groups({k: tuple(v.shape) for k, v in base.items()})
    conv2 = group_of(groups, "layers.4.weight")

    _, perms, metrics = align_models_pcd(base, target, groups, max_iters=10)

    assert torch.equal(perms[conv2.group_id], torch.argsort(perm))
    assert metrics["correlation"] > 0.99, metrics


def test_pcd_identity_is_a_no_op():
    """Alignment must not invent a permutation when the checkpoints already match."""
    torch.manual_seed(14)
    _, base = cnn_state_dict(seed=14)
    groups = infer_permutation_groups({k: tuple(v.shape) for k, v in base.items()})

    aligned, perms, metrics = align_models_pcd(base, dict(base), groups, max_iters=10)

    for g in groups:
        assert torch.equal(perms[g.group_id], torch.arange(g.size)), g.group_id
    assert metrics["converged"] is True
    for k in base:
        assert torch.equal(aligned[k], base[k])


def test_residual_ratio_collapses_after_alignment():
    """
    The headline metric. Pre-fix the classifier (87% of parameters) stayed misaligned and
    the post-alignment residual was ~94% of the original weight norm; it should now be ~0.
    """
    torch.manual_seed(15)
    _, base = cnn_state_dict(seed=15)
    perm = torch.randperm(CONV2_CHANNELS)
    target = permute_conv2_function_preserving(base, perm)

    groups = infer_permutation_groups({k: tuple(v.shape) for k, v in base.items()})
    before = residual_ratio(base, target)
    aligned, _, _ = align_models_pcd(base, target, groups, max_iters=10)
    after = residual_ratio(base, aligned)

    assert before > 0.5, f"test setup is not a hard case (residual {before:.4f})"
    assert after < 0.01, f"residual ratio still {after:.4f} after alignment"


# ---------------------------------------------------------------------------
# 4. streaming (out-of-core) path
# ---------------------------------------------------------------------------

def test_streaming_alignment_matches_in_memory_across_flatten():
    torch.manual_seed(16)
    _, base = cnn_state_dict(seed=16, dtype=torch.float32)
    perm = torch.randperm(CONV2_CHANNELS)
    target = permute_conv2_function_preserving(base, perm)

    groups = infer_permutation_groups({k: tuple(v.shape) for k, v in base.items()})
    conv2 = group_of(groups, "layers.4.weight")

    with tempfile.TemporaryDirectory() as tmp:
        base_path = write_safetensors(base, os.path.join(tmp, "base.safetensors"))
        target_path = write_safetensors(target, os.path.join(tmp, "target.safetensors"))

        perms, metrics = align_models_pcd_streaming(
            base_path, target_path, groups, max_iters=10, device=torch.device("cpu")
        )

    assert torch.equal(perms[conv2.group_id], torch.argsort(perm))
    assert metrics["correlation"] > 0.999, metrics
    assert metrics["l2_reduction_pct"] > 99.9, metrics


# ---------------------------------------------------------------------------
# 5. end-to-end artifact: size and byte-exactness
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_diff_artifact_byte_exact_across_flatten(dtype):
    """
    Encode re-permutes, decode re-derives the groups from shapes alone and inverts. Any
    disagreement about the block factor between the two paths corrupts the output, so this
    also guards the encode/decode symmetry.
    """
    torch.manual_seed(17)
    _, base = cnn_state_dict(seed=17, dtype=dtype)
    perm = torch.randperm(CONV2_CHANNELS)
    target = permute_conv2_function_preserving(base, perm)

    with tempfile.TemporaryDirectory() as tmp:
        base_path = write_safetensors(base, os.path.join(tmp, "base.safetensors"))
        target_path = write_safetensors(target, os.path.join(tmp, "target.safetensors"))
        diff_path = os.path.join(tmp, "d.syndiff")
        out_path = os.path.join(tmp, "restored.safetensors")

        create_diff_artifact(base_path, target_path, diff_path, method="lzma")
        apply_diff_artifact(base_path, diff_path, out_path)

        with open(target_path, "rb") as f:
            expected = f.read()
        with open(out_path, "rb") as f:
            actual = f.read()

    assert actual == expected, "reconstruction is not byte-exact across the flatten boundary"


def test_diff_artifact_size_matches_unpermuted_baseline():
    """
    A function-preserving permutation carries no new information, so its diff must be about
    the same size as the identical-checkpoint diff -- not the ~3.4x larger artifact produced
    when the classifier stayed misaligned.
    """
    torch.manual_seed(18)
    _, base = cnn_state_dict(seed=18, dtype=torch.float16)
    perm = torch.randperm(CONV2_CHANNELS)
    permuted = permute_conv2_function_preserving(base, perm)

    with tempfile.TemporaryDirectory() as tmp:
        base_path = write_safetensors(base, os.path.join(tmp, "base.safetensors"))
        perm_path = write_safetensors(permuted, os.path.join(tmp, "perm.safetensors"))

        identical_metrics = create_diff_artifact(
            base_path, base_path, os.path.join(tmp, "identical.syndiff"), method="lzma"
        )
        permuted_metrics = create_diff_artifact(
            base_path, perm_path, os.path.join(tmp, "permuted.syndiff"), method="lzma"
        )

    baseline = identical_metrics["compression_ratio_pct"]
    achieved = permuted_metrics["compression_ratio_pct"]

    assert permuted_metrics["correlation"] > 0.999, permuted_metrics
    assert achieved < baseline * 1.10, (
        f"permuted diff {achieved:.2f}% vs identical baseline {baseline:.2f}%"
    )
    # Hard ceiling: pre-fix this case stored ~94% of the raw tensor bytes.
    assert achieved < 50.0, f"compression ratio regressed to {achieved:.2f}%"


@pytest.mark.skipif(not os.path.exists(CNN_FIXTURE), reason="cnn_sample.safetensors not found")
def test_provided_fixture_diff_round_trips():
    """The shipped fixture itself, permuted across its flatten boundary."""
    shapes = parse_safetensors_header(CNN_FIXTURE)
    assert shapes["layers.9.weight"] == (10, 1024)

    with tempfile.TemporaryDirectory() as tmp:
        diff_path = os.path.join(tmp, "fixture.syndiff")
        out_path = os.path.join(tmp, "fixture_out.safetensors")
        metrics = create_diff_artifact(CNN_FIXTURE, CNN_FIXTURE, diff_path, method="lzma")
        apply_diff_artifact(CNN_FIXTURE, diff_path, out_path)

        with open(CNN_FIXTURE, "rb") as f:
            expected = f.read()
        with open(out_path, "rb") as f:
            assert f.read() == expected

    assert metrics["correlation"] > 0.999, metrics


@pytest.mark.skipif(not os.path.exists(MLP_FIXTURE), reason="mlp_sample.safetensors not found")
def test_mlp_fixture_still_round_trips():
    """Guard against collateral damage on the non-flatten path."""
    with tempfile.TemporaryDirectory() as tmp:
        diff_path = os.path.join(tmp, "mlp.syndiff")
        out_path = os.path.join(tmp, "mlp_out.safetensors")
        create_diff_artifact(MLP_FIXTURE, MLP_FIXTURE, diff_path, method="lzma")
        apply_diff_artifact(MLP_FIXTURE, diff_path, out_path)

        with open(MLP_FIXTURE, "rb") as f:
            expected = f.read()
        with open(out_path, "rb") as f:
            assert f.read() == expected


# ---------------------------------------------------------------------------
# 6. mount path (virtual reader re-inverts the same permutations)
# ---------------------------------------------------------------------------

def test_virtual_reader_reconstructs_across_flatten():
    """
    `VirtualSafetensorsReader` re-derives the groups independently of the encoder, so it
    needs the same block factor. Without it, mounted reads of a flatten CNN differ from the
    checked-out file.
    """
    torch.manual_seed(19)
    _, base = cnn_state_dict(seed=19, dtype=torch.float16)
    perm = torch.randperm(CONV2_CHANNELS)
    target = permute_conv2_function_preserving(base, perm)

    with tempfile.TemporaryDirectory() as tmp:
        base_path = write_safetensors(base, os.path.join(tmp, "base.safetensors"))
        target_path = write_safetensors(target, os.path.join(tmp, "target.safetensors"))
        diff_path = os.path.join(tmp, "d.syndiff")
        create_diff_artifact(base_path, target_path, diff_path, method="lzma")

        with open(diff_path, "rb") as f:
            blob = f.read()
        header_len = struct.unpack("<Q", blob[8:16])[0]
        meta = json.loads(blob[16:16 + header_len].decode("utf-8"))

        payloads = {}
        cursor = 16 + header_len
        for entry in meta["tensor_entries"]:
            payloads[entry["name"]] = blob[cursor:cursor + entry["comp_len"]]
            cursor += entry["comp_len"]

        reader = VirtualSafetensorsReader(
            target_schema_raw=meta["target_header_raw"],
            base_file_path=base_path,
            diff_payload_map=payloads,
            permutations=meta.get("permutations", {}),
            method=meta["compression_method"],
        )

        got = bytearray()
        offset = 0
        while offset < reader.total_size:
            chunk = reader.read(offset, 65536)
            if not chunk:
                break
            got.extend(chunk)
            offset += len(chunk)

        with open(target_path, "rb") as f:
            expected = f.read()

    assert bytes(got) == expected, "mounted view diverges from the target checkpoint"


# ---------------------------------------------------------------------------
# 7. VCS end-to-end: a flatten CNN must actually store as a delta
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("drift_std", [0.0, 1e-5])
def test_vcs_stores_flatten_cnn_as_a_small_delta(tmp_path, drift_std):
    """
    `SynapseVCS.commit` re-anchors as a full blob when a delta exceeds
    ANCHOR_RATIO_THRESHOLD (70%) of the raw checkpoint. Pre-fix a permuted flatten CNN
    produced a delta of 103-107% of raw, so every such commit re-anchored and the repository
    got *no* compression at all. Post-fix the same commit must stay a syndiff.
    """
    from synapsefs.vcs.vcs import SynapseVCS

    repo = tmp_path / "repo"
    repo.mkdir()
    vcs = SynapseVCS.init(str(repo))
    path = str(repo / "model.safetensors")

    torch.manual_seed(20)
    _, base = cnn_state_dict(seed=20, dtype=torch.float16)
    perm = torch.randperm(CONV2_CHANNELS)
    target = permute_conv2_function_preserving(base, perm)
    if drift_std:
        target = {k: (v.float() + torch.randn(v.shape) * drift_std).half()
                  for k, v in target.items()}

    write_safetensors(base, path)
    with open(path, "rb") as f:
        base_bytes = f.read()
    c0 = vcs.commit([path], "v0")

    write_safetensors(target, path)
    with open(path, "rb") as f:
        target_bytes = f.read()
    raw_size = len(target_bytes)
    c1 = vcs.commit([path], "v1 permuted across flatten")

    tree = vcs.store.load_tree(vcs.store.load_commit(c1).tree_hash)
    entry = tree.entries["model.safetensors"]
    assert entry.blob_type == "syndiff", (
        "commit re-anchored to a full blob: the delta is still too large to be worth storing"
    )
    assert entry.base_commit == c0

    delta_size = len(vcs.store.load_blob(entry.hash))
    assert delta_size < raw_size * 0.50, f"delta {delta_size} B vs raw {raw_size} B"

    for commit, expected in ((c0, base_bytes), (c1, target_bytes)):
        out = tmp_path / f"out_{commit[:8]}"
        vcs.checkout(commit, output_dir=str(out))
        with open(out / "model.safetensors", "rb") as f:
            assert f.read() == expected, f"checkout of {commit[:8]} is not byte-exact"


# ---------------------------------------------------------------------------
# 8. real FUSE mount of a flatten CNN
# ---------------------------------------------------------------------------

def test_real_fuse_mount_of_flatten_cnn_matches_checkout(tmp_path):
    """
    Drives a real FUSE daemon over a delta commit of a flatten CNN and compares the mounted
    bytes against both the original checkpoint and `checkout`. The mount re-derives the
    permutation groups itself, so this is the end-to-end guard that the block factor is
    consistent across the encode, checkout and mount paths.
    """
    from tests.test_mount_compliance import HAVE_FUSE, real_fuse_mount, sha256_file
    from synapsefs.vcs.vcs import SynapseVCS

    if not HAVE_FUSE:
        pytest.skip("requires fusepy, /dev/fuse and fusermount(3)")

    repo = str(tmp_path / "repo")
    os.makedirs(repo)
    vcs = SynapseVCS.init(repo)
    path = os.path.join(repo, "model.safetensors")

    torch.manual_seed(21)
    _, base = cnn_state_dict(seed=21, dtype=torch.float16)
    perm = torch.randperm(CONV2_CHANNELS)
    target = permute_conv2_function_preserving(base, perm)

    write_safetensors(base, path)
    vcs.commit([path], "v0")
    write_safetensors(target, path)
    expected_sha = sha256_file(path)
    c1 = vcs.commit([path], "v1 permuted across flatten")

    tree = vcs.store.load_tree(vcs.store.load_commit(c1).tree_hash)
    assert tree.entries["model.safetensors"].blob_type == "syndiff", \
        "fixture must exercise the delta path"

    mountpoint = str(tmp_path / "mnt")
    with real_fuse_mount(repo, c1, mountpoint):
        mounted = os.path.join(mountpoint, "model.safetensors")
        assert sha256_file(mounted) == expected_sha, "mounted bytes differ from the checkpoint"

    out = str(tmp_path / "out")
    vcs.checkout(c1, output_dir=out)
    assert sha256_file(os.path.join(out, "model.safetensors")) == expected_sha


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
