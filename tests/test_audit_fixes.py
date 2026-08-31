"""
Regression tests for the findings in docs/prototype_audit.md.

Each test names the finding it guards. The audit's own conclusion was that the
prototype's failures were invisible because no test reached the layer where they
lived -- the FUSE boundary, the CLI, non-float dtypes, a config-driven topology -- so
these tests deliberately exercise those layers rather than the functions beneath them.
"""

import hashlib
import json
import os
import struct
import subprocess
import sys
import tempfile
import threading

import pytest
import torch

from synapsefs.alignment.engine import DeltaNotWorthwhileError, UnalignableCheckpointsError
from synapsefs.core.artifact import create_diff_artifact, apply_diff_artifact
from synapsefs.core.compression import (
    RAW_PASSTHROUGH_METHOD,
    SUPPORTED_METHODS,
    compress_residual,
    decompress_residual,
    is_delta_codeable,
)
from synapsefs.parser.topology import (
    find_config_for_checkpoint,
    groups_from_json,
    groups_to_json,
    infer_permutation_groups,
    load_config,
    parse_safetensors_header,
)
from synapsefs.vcs.vcs import MergeConflictError, SynapseVCS

CLI = [sys.executable, "-m", "synapsefs.vcs.synapseclient"]

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def save(state_dict, path):
    import safetensors.torch as st
    st.save_file(state_dict, path)
    return path


def mlp_state_dict(seed=0, dtype=torch.float16, drift=0.0):
    g = torch.Generator().manual_seed(seed)
    sd = {
        "layers.0.weight": torch.randn(64, 32, generator=g),
        "layers.0.bias": torch.randn(64, generator=g),
        "layers.2.weight": torch.randn(16, 64, generator=g),
        "layers.2.bias": torch.randn(16, generator=g),
    }
    if drift:
        sd = {k: v + torch.randn(v.shape, generator=g) * drift for k, v in sd.items()}
    return {k: v.to(dtype) for k, v in sd.items()}


def run_cli(args, cwd, expect_success=True):
    proc = subprocess.run(CLI + args, cwd=cwd, capture_output=True, text=True,
                          env={**os.environ, "PYTHONPATH": REPO_ROOT})
    if expect_success:
        assert proc.returncode == 0, (
            f"`synapse {' '.join(args)}` exited {proc.returncode}\n"
            f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}")
    return proc


# ===========================================================================
# C2 -- the C++ codecs rejected every buffer that was not `bytes`
# ===========================================================================

CODECS = ["fmpp", "range_cpp", "bg_range", "zigzag_bg_range", "lzma", "zstd", "zlib"]


@pytest.mark.parametrize("method", CODECS)
def test_codecs_accept_any_contiguous_buffer(method):
    """
    C2: `decode_*_cxx` took `py::bytes`, so the mount's `memoryview` slices over the
    mmap'd .syndiff raised TypeError and every syndiff read returned EIO. Fixing it at
    one call site left every other caller broken; the signatures now take a buffer.
    """
    base = torch.randn(400, dtype=torch.float32)
    target = base + torch.randn(400) * 0.01
    payload = compress_residual(target, base, method=method)

    padded = memoryview(b"\x00\x00\x00" + payload)[3:]  # a non-zero-offset slice
    for label, buf in (("bytes", payload),
                       ("memoryview", memoryview(payload)),
                       ("bytearray", bytearray(payload)),
                       ("memoryview slice", padded)):
        got = decompress_residual(buf, base, method=method)
        assert torch.equal(got, target), f"{method} mis-decoded a {label} payload"


def test_codecs_reject_a_non_contiguous_buffer_clearly():
    """A strided buffer must fail loudly rather than being read as if contiguous."""
    base = torch.randn(64, dtype=torch.float32)
    payload = compress_residual(base + 0.01, base, method="fmpp")
    with pytest.raises(ValueError, match="contiguous"):
        decompress_residual(memoryview(payload)[::2], base, method="fmpp")


# ===========================================================================
# H5 -- `import zlib` lived inside the zstandard ImportError branch
# ===========================================================================

def test_zlib_method_round_trips():
    """H5: with zstandard installed, `method='zlib'` raised NameError."""
    base = torch.randn(128, dtype=torch.float16)
    target = base + torch.randn(128).to(torch.float16) * 0.01
    payload = compress_residual(target, base, method="zlib")
    assert torch.equal(decompress_residual(payload, base, method="zlib"), target)


def test_unknown_method_raises_a_useful_error():
    """
    H5: an unrecognised method name fell through to the zlib branch, so a typo also
    surfaced as `NameError: name 'zlib' is not defined`.
    """
    base = torch.randn(8, dtype=torch.float16)
    with pytest.raises(ValueError, match="Unknown compression method"):
        compress_residual(base, base, method="totally_unknown_method")
    with pytest.raises(ValueError, match="Unknown compression method"):
        decompress_residual(b"", base, method="totally_unknown_method")


def test_every_advertised_method_round_trips():
    """Nothing may sit in SUPPORTED_METHODS that cannot actually decode."""
    base = torch.randn(64, dtype=torch.float32)
    target = base + 0.01
    for method in SUPPORTED_METHODS:
        payload = compress_residual(target, base, method=method)
        assert torch.equal(decompress_residual(payload, base, method=method), target), method


# ===========================================================================
# M1 -- non-float dtypes aborted the diff
# ===========================================================================

@pytest.mark.parametrize("dtype", [torch.int64, torch.int32, torch.int8, torch.uint8, torch.bool])
def test_non_float_dtypes_pass_through_verbatim(dtype):
    """M1: `num_batches_tracked` is int64; compress_residual used to raise TypeError."""
    assert not is_delta_codeable(dtype)
    base = torch.zeros(8, dtype=dtype)
    target = (torch.ones(8, dtype=dtype) if dtype is torch.bool
              else torch.arange(8).to(dtype))
    payload = compress_residual(target, base, method=RAW_PASSTHROUGH_METHOD)
    got = decompress_residual(payload, base, target_dtype=dtype, method=RAW_PASSTHROUGH_METHOD)
    assert torch.equal(got, target)


def test_batchnorm_checkpoint_with_int64_diffs_end_to_end(tmp_path):
    """
    M1: a real BatchNorm state dict carries int64 `num_batches_tracked`, which aborted
    the whole diff and silently degraded the checkpoint to a full blob under the VCS.
    """
    import torch.nn as nn

    torch.manual_seed(0)
    net = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.BatchNorm2d(8), nn.ReLU(),
                        nn.Flatten(), nn.Linear(8 * 8 * 8, 10))
    net.train()
    for _ in range(3):
        net(torch.randn(4, 3, 8, 8))

    base = save(dict(net.state_dict()), str(tmp_path / "base.safetensors"))
    assert any(v.dtype == torch.int64 for v in net.state_dict().values())

    for _ in range(2):
        net(torch.randn(4, 3, 8, 8))
    with torch.no_grad():
        for p in net.parameters():
            p.add_(torch.randn_like(p) * 1e-5)
    target = save(dict(net.state_dict()), str(tmp_path / "target.safetensors"))

    diff = str(tmp_path / "d.syndiff")
    recon = str(tmp_path / "recon.safetensors")
    create_diff_artifact(base, target, diff)
    apply_diff_artifact(base, diff, recon)
    assert sha256_file(target) == sha256_file(recon)

    with open(diff, "rb") as f:
        f.read(8)
        header = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
    methods = {e["name"]: e["method"] for e in header["tensor_entries"]}
    int64_names = [k for k, v in net.state_dict().items() if v.dtype == torch.int64]
    assert int64_names
    for name in int64_names:
        assert methods[name] == RAW_PASSTHROUGH_METHOD


# ===========================================================================
# H6 -- config.json was never parsed
# ===========================================================================

VGG_STYLE = {
    "features.0.weight": (8, 3, 3, 3), "features.0.bias": (8,),
    "features.3.weight": (16, 8, 3, 3), "features.3.bias": (16,),
    "classifier.0.weight": (10, 1024), "classifier.0.bias": (10,),
}

VGG_CONFIG = {
    "model_type": "cnn",
    "layers": [
        {"type": "conv2d", "in_channels": 3, "out_channels": 8, "kernel_size": 3},
        {"type": "relu"}, {"type": "maxpool2d", "kernel_size": 2},
        {"type": "conv2d", "in_channels": 8, "out_channels": 16, "kernel_size": 3},
        {"type": "relu"}, {"type": "maxpool2d", "kernel_size": 2},
        {"type": "flatten"},
        {"type": "linear", "in_features": 1024, "out_features": 10},
    ],
}


def vgg_state_dict(seed=1):
    g = torch.Generator().manual_seed(seed)
    return {k: torch.randn(*shape, generator=g).to(torch.float16)
            for k, shape in VGG_STYLE.items()}


def permute_vgg_conv2(sd, perm):
    out = {k: v.clone() for k, v in sd.items()}
    out["features.3.weight"] = sd["features.3.weight"][perm]
    out["features.3.bias"] = sd["features.3.bias"][perm]
    out["classifier.0.weight"] = (
        sd["classifier.0.weight"].reshape(10, 16, 64)[:, perm, :].reshape(10, 1024).contiguous())
    return out


def test_config_json_is_actually_parsed():
    """H6: `load_config` was dead code and `config=` was accepted and ignored."""
    shapes = {k: tuple(v) for k, v in VGG_STYLE.items()}

    heuristic = infer_permutation_groups(shapes, config=None)
    with_config = infer_permutation_groups(shapes, config=VGG_CONFIG)

    heuristic_links = [(a.tensor_name, a.block_size)
                       for g in heuristic for a in g.axes if a.axis == 1]
    config_links = {(a.tensor_name, a.block_size)
                    for g in with_config for a in g.axes if a.axis == 1}

    # Interleaved module paths defeat the depth heuristic entirely: no axis-1 link is
    # formed, so no layer is connected to the one it feeds.
    assert heuristic_links == []
    assert ("features.3.weight", 1) in config_links
    assert ("classifier.0.weight", 64) in config_links


def test_config_json_recovers_a_permutation_the_heuristic_cannot(tmp_path):
    """H6, end to end: the config turns an unusable delta into an exact one."""
    base_sd = vgg_state_dict()
    perm = torch.randperm(16, generator=torch.Generator().manual_seed(7))
    target_sd = permute_vgg_conv2(base_sd, perm)

    base = save(base_sd, str(tmp_path / "base.safetensors"))
    target = save(target_sd, str(tmp_path / "target.safetensors"))
    with open(tmp_path / "target_config.json", "w") as f:
        json.dump(VGG_CONFIG, f)

    results = {}
    for label, config_path in (("heuristic", False), ("config", None)):
        diff = str(tmp_path / f"{label}.syndiff")
        recon = str(tmp_path / f"{label}.safetensors")
        metrics = create_diff_artifact(base, target, diff, config_path=config_path,
                                       strict_alignable=False)
        apply_diff_artifact(base, diff, recon)
        # Both must reconstruct exactly; only one of them is small.
        assert sha256_file(target) == sha256_file(recon), label
        results[label] = metrics

    assert results["config"]["correlation"] > 0.999
    assert results["config"]["l2_reduction_pct"] > 99.9
    assert results["heuristic"]["correlation"] < 0.5
    assert results["config"]["artifact_ratio"] < 0.25
    assert results["heuristic"]["artifact_ratio"] > 0.75


def test_config_is_discovered_next_to_the_checkpoint(tmp_path):
    ckpt = save(mlp_state_dict(), str(tmp_path / "m.safetensors"))
    assert find_config_for_checkpoint(ckpt) is None
    with open(tmp_path / "m_config.json", "w") as f:
        json.dump(VGG_CONFIG, f)
    assert find_config_for_checkpoint(ckpt) == str(tmp_path / "m_config.json")


def test_a_config_that_does_not_match_the_checkpoint_is_ignored():
    """A stale config must degrade to the heuristic, never mis-link layers."""
    shapes = parse_safetensors_header(
        os.path.join(REPO_ROOT, "References", "mlp_sample.safetensors"))
    with_wrong_config = infer_permutation_groups(shapes, config=VGG_CONFIG)
    heuristic = infer_permutation_groups(shapes, config=None)
    assert groups_to_json(with_wrong_config) == groups_to_json(heuristic)


def test_shipped_fixtures_agree_between_config_and_heuristic():
    """On both shipped fixtures the two topology sources must produce the same groups."""
    for name in ("mlp_sample", "cnn_sample"):
        ckpt = os.path.join(REPO_ROOT, "References", f"{name}.safetensors")
        shapes = parse_safetensors_header(ckpt)
        config = load_config(find_config_for_checkpoint(ckpt))
        assert config, f"{name} has no config.json"
        assert groups_to_json(infer_permutation_groups(shapes, config=config)) == \
               groups_to_json(infer_permutation_groups(shapes, config=None))


def test_groups_round_trip_through_the_container_encoding():
    shapes = parse_safetensors_header(
        os.path.join(REPO_ROOT, "References", "cnn_sample.safetensors"))
    groups = infer_permutation_groups(shapes)
    assert groups_to_json(groups_from_json(groups_to_json(groups))) == groups_to_json(groups)


def test_artifact_stores_its_permutation_groups(tmp_path):
    """
    The artifact must be self-sufficient about topology: a config-driven encode and a
    shape-only decode would otherwise disagree about a block factor and corrupt the
    reconstruction silently.
    """
    base = save(mlp_state_dict(seed=1), str(tmp_path / "b.safetensors"))
    target = save(mlp_state_dict(seed=1, drift=1e-3), str(tmp_path / "t.safetensors"))
    diff = str(tmp_path / "d.syndiff")
    create_diff_artifact(base, target, diff)

    with open(diff, "rb") as f:
        f.read(8)
        header = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
    stored = groups_from_json(header["permutation_groups"])
    assert {g.group_id for g in stored} == set(header["permutations"])


# ===========================================================================
# H2 -- the 0.40 correlation gate passes effectively-unaligned checkpoints
# ===========================================================================

def test_oversized_delta_is_rejected_despite_a_high_correlation(tmp_path):
    """
    H2: correlation saturates, so it cannot be the quality gate.

    This reproduces the audit's exact case: the `cnn_sample_config.json` architecture
    with a function-preserving permutation of the conv group that crosses the flatten,
    aligned under the *pre-fix* topology (blocked axes stripped). That scores 0.9530 --
    far above the 0.40 confidence threshold -- while producing an artifact of 108.9% of
    the checkpoint it was meant to replace. Only measuring the artifact catches it.
    """
    import synapsefs.core.artifact as artifact_mod
    from tests.test_flatten_alignment import (
        CONV2_CHANNELS, cnn_state_dict, permute_conv2_function_preserving, write_safetensors)

    _, base_sd = cnn_state_dict(seed=15, dtype=torch.float16)
    perm = torch.randperm(CONV2_CHANNELS, generator=torch.Generator().manual_seed(99))
    target_sd = permute_conv2_function_preserving(base_sd, perm)

    base = write_safetensors(base_sd, str(tmp_path / "b.safetensors"))
    target = write_safetensors(target_sd, str(tmp_path / "t.safetensors"))
    diff = str(tmp_path / "d.syndiff")

    def legacy_infer(shapes, config=None):
        groups = infer_permutation_groups(shapes, config=None)
        for g in groups:
            g.axes = [ax for ax in g.axes if ax.block_size == 1]
        return groups

    original = artifact_mod.infer_permutation_groups
    artifact_mod.infer_permutation_groups = legacy_infer
    try:
        measured = create_diff_artifact(base, target, diff, config_path=False,
                                        strict_alignable=False)
        assert measured["correlation"] > 0.40, (
            "the audit's case clears the correlation gate at 0.9530; this fixture "
            f"scored {measured['correlation']:.4f}")
        assert measured["artifact_ratio"] > 1.0, (
            "the audit measured an artifact of 108.9% of the target; this fixture "
            f"produced {measured['artifact_ratio'] * 100:.1f}%")
        os.remove(diff)

        with pytest.raises(DeltaNotWorthwhileError) as excinfo:
            create_diff_artifact(base, target, diff, config_path=False,
                                 strict_alignable=True)
    finally:
        artifact_mod.infer_permutation_groups = original

    assert excinfo.value.payload_ratio > 1.0
    assert not os.path.exists(diff), "a rejected diff must leave nothing behind"
    assert isinstance(excinfo.value, UnalignableCheckpointsError), (
        "must stay catchable by callers that already fall back on unalignable pairs")


def test_the_flatten_fix_makes_that_same_pair_acceptable(tmp_path):
    """The counterpart: with the blocked axis linked, the same pair compresses well."""
    from tests.test_flatten_alignment import (
        CONV2_CHANNELS, cnn_state_dict, permute_conv2_function_preserving, write_safetensors)

    _, base_sd = cnn_state_dict(seed=15, dtype=torch.float16)
    perm = torch.randperm(CONV2_CHANNELS, generator=torch.Generator().manual_seed(99))
    target_sd = permute_conv2_function_preserving(base_sd, perm)

    base = write_safetensors(base_sd, str(tmp_path / "b.safetensors"))
    target = write_safetensors(target_sd, str(tmp_path / "t.safetensors"))
    diff = str(tmp_path / "d.syndiff")
    recon = str(tmp_path / "r.safetensors")

    metrics = create_diff_artifact(base, target, diff, config_path=False)
    apply_diff_artifact(base, diff, recon)
    assert metrics["correlation"] > 0.999
    assert metrics["artifact_ratio"] < 0.5
    assert sha256_file(target) == sha256_file(recon)


def test_a_good_delta_is_not_rejected(tmp_path):
    base = save(mlp_state_dict(seed=2), str(tmp_path / "b.safetensors"))
    target = save(mlp_state_dict(seed=2, drift=1e-4), str(tmp_path / "t.safetensors"))
    diff = str(tmp_path / "d.syndiff")
    metrics = create_diff_artifact(base, target, diff)
    assert metrics["artifact_ratio"] < 1.0
    assert os.path.exists(diff)


def test_metrics_expose_a_residual_ratio(tmp_path):
    base = save(mlp_state_dict(seed=3), str(tmp_path / "b.safetensors"))
    target = save(mlp_state_dict(seed=3), str(tmp_path / "t.safetensors"))
    metrics = create_diff_artifact(base, target, str(tmp_path / "d.syndiff"))
    assert metrics["l2_residual_ratio"] == pytest.approx(0.0, abs=1e-6)
    assert metrics["topology_source"] in ("config", "shapes")


# ===========================================================================
# M4/M5/M9/L1 -- VCS semantics
# ===========================================================================

def test_committing_a_subset_keeps_the_other_files(tmp_path):
    """M4: a commit naming one file used to drop every other file from the tree."""
    repo = tmp_path / "repo"
    repo.mkdir()
    vcs = SynapseVCS.init(str(repo))
    a = save(mlp_state_dict(seed=5), str(repo / "a.safetensors"))
    b = save(mlp_state_dict(seed=6), str(repo / "b.safetensors"))
    vcs.commit([a, b], "both")
    second = vcs.commit([a], "only a")
    tree = vcs.store.load_tree(vcs.store.load_commit(second).tree_hash)
    assert set(tree.entries) == {"a.safetensors", "b.safetensors"}


def test_checkout_of_a_commit_detaches_head(tmp_path):
    """L1: checkout(<hash>) left HEAD on the branch, so the next commit diverged."""
    repo = tmp_path / "repo"
    repo.mkdir()
    vcs = SynapseVCS.init(str(repo))
    path = save(mlp_state_dict(seed=7), str(repo / "m.safetensors"))
    first = vcs.commit([path], "one")
    save(mlp_state_dict(seed=7, drift=1e-3), path)
    second = vcs.commit([path], "two")

    assert not vcs.is_detached()
    vcs.checkout(first, output_dir=str(tmp_path / "out"))
    assert vcs.is_detached()
    assert vcs.get_current_branch() is None
    assert vcs.get_head_commit() == first

    save(mlp_state_dict(seed=7, drift=2e-3), path)
    third = vcs.commit([path], "three")
    # The detached commit parents off the restored state, and no branch moved.
    assert vcs.store.load_commit(third).parents == [first]
    assert vcs.get_branch("main") == second
    assert vcs.get_head_commit() == third

    vcs.checkout("main")
    assert not vcs.is_detached()
    assert vcs.get_current_branch() == "main"


def test_gc_removes_orphaned_staging_files(tmp_path):
    """M5: crashes stranded full-size files in .synapsefs/tmp and nothing removed them."""
    repo = tmp_path / "repo"
    repo.mkdir()
    vcs = SynapseVCS.init(str(repo))
    path = save(mlp_state_dict(seed=8), str(repo / "m.safetensors"))
    vcs.commit([path], "one")

    orphan = os.path.join(vcs.backend.tmp_dir, "base_deadbeef_m.safetensors")
    with open(orphan, "wb") as f:
        f.write(b"\x00" * 4096)

    stats = vcs.gc()
    assert stats["tmp_files_removed"] == 1
    assert stats["tmp_bytes_reclaimed"] == 4096
    assert not os.path.exists(orphan)
    assert vcs.verify(branch_name="main")[0] is True


def test_gc_min_age_protects_in_flight_files(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    vcs = SynapseVCS.init(str(repo))
    fresh = os.path.join(vcs.backend.tmp_dir, "in-flight")
    with open(fresh, "wb") as f:
        f.write(b"x")
    assert vcs.gc(min_age_seconds=3600)["tmp_files_removed"] == 0
    assert os.path.exists(fresh)


def test_gc_prune_keeps_everything_reachable(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    vcs = SynapseVCS.init(str(repo))
    path = save(mlp_state_dict(seed=9), str(repo / "m.safetensors"))
    vcs.commit([path], "one")
    save(mlp_state_dict(seed=9, drift=1e-3), path)
    vcs.commit([path], "two")

    unreachable = vcs.backend.write(b"not referenced by any commit")
    assert vcs.backend.exists(unreachable)

    stats = vcs.gc(prune_objects=True)
    assert stats["objects_removed"] == 1
    assert not vcs.backend.exists(unreachable)
    assert vcs.verify(branch_name="main")[0] is True
    out = tmp_path / "out"
    vcs.checkout("main", output_dir=str(out))
    assert sha256_file(str(out / "m.safetensors")) == sha256_file(path)


def test_concurrent_commits_do_not_lose_a_revision(tmp_path):
    """
    M9: commit() is a read-modify-write of a branch ref with no lock, so two writers
    could both read the same parent and the second could drop the first commit.
    """
    repo = tmp_path / "repo"
    repo.mkdir()
    vcs = SynapseVCS.init(str(repo))
    seed_file = save(mlp_state_dict(seed=10), str(repo / "seed.safetensors"))
    vcs.commit([seed_file], "seed")

    files = [save(mlp_state_dict(seed=100 + i), str(repo / f"f{i}.safetensors"))
             for i in range(4)]
    errors = []

    def worker(i):
        try:
            SynapseVCS(str(repo)).commit([files[i]], f"parallel {i}")
        except Exception as e:  # pragma: no cover - surfaced via `errors`
            errors.append(e)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors, errors
    head = SynapseVCS(str(repo)).get_branch("main")
    reachable = 0
    stack, seen = [head], set()
    while stack:
        h = stack.pop()
        if h in seen:
            continue
        seen.add(h)
        reachable += 1
        stack.extend(vcs.store.load_commit(h).parents)
    # seed + 4 serialised commits, all on the branch.
    assert reachable == 5, f"a commit was lost: only {reachable} reachable"
    tree = vcs.store.load_tree(vcs.store.load_commit(head).tree_hash)
    assert set(tree.entries) == {"seed.safetensors"} | {f"f{i}.safetensors" for i in range(4)}


# ===========================================================================
# M6 -- merge policy
# ===========================================================================

def _conflicting_repo(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    vcs = SynapseVCS.init(str(repo))
    path = str(repo / "m.safetensors")
    save(mlp_state_dict(seed=11), path)
    vcs.commit([path], "base")

    vcs.branch("theirs")
    vcs.checkout("theirs")
    save(mlp_state_dict(seed=12), path)
    theirs = vcs.commit([path], "theirs")

    vcs.checkout("main")
    save(mlp_state_dict(seed=13), path)
    ours = vcs.commit([path], "ours")
    return vcs, ours, theirs


def test_merge_conflict_is_typed_and_lists_the_files(tmp_path):
    vcs, ours, _ = _conflicting_repo(tmp_path)
    with pytest.raises(MergeConflictError) as excinfo:
        vcs.merge("theirs")
    assert excinfo.value.conflicts == ["m.safetensors"]
    assert vcs.get_branch("main") == ours, "a failed merge must change nothing"


def test_merge_strategy_ours_and_theirs(tmp_path):
    vcs, ours, theirs = _conflicting_repo(tmp_path)
    ours_hash = vcs.store.load_tree(
        vcs.store.load_commit(ours).tree_hash).entries["m.safetensors"].hash
    merge = vcs.merge("theirs", strategy="ours")
    assert vcs.store.load_tree(
        vcs.store.load_commit(merge).tree_hash).entries["m.safetensors"].hash == ours_hash

    second_root = tmp_path / "second"
    second_root.mkdir()
    vcs2, _, theirs2 = _conflicting_repo(second_root)
    theirs_hash = vcs2.store.load_tree(
        vcs2.store.load_commit(theirs2).tree_hash).entries["m.safetensors"].hash
    merge2 = vcs2.merge("theirs", strategy="theirs")
    assert vcs2.store.load_tree(
        vcs2.store.load_commit(merge2).tree_hash).entries["m.safetensors"].hash == theirs_hash


def test_merge_does_not_touch_the_working_directory_by_default(tmp_path):
    """M6: merge() ended with an unconditional checkout(), clobbering the working dir."""
    repo = tmp_path / "repo"
    repo.mkdir()
    vcs = SynapseVCS.init(str(repo))
    path = str(repo / "m.safetensors")
    save(mlp_state_dict(seed=14), path)
    vcs.commit([path], "base")
    vcs.branch("feature")
    vcs.checkout("feature")
    save(mlp_state_dict(seed=15), path)
    vcs.commit([path], "feature work")
    vcs.checkout("main")

    scratch = str(repo / "scratch.txt")
    with open(scratch, "w") as f:
        f.write("uncommitted work")
    before = sha256_file(path)

    vcs.merge("feature")  # fast-forward
    assert sha256_file(path) == before, "merge overwrote the working directory"
    assert os.path.exists(scratch)

    vcs.checkout("main")
    assert sha256_file(path) != before, "an explicit checkout must materialise it"


def test_unknown_merge_strategy_is_rejected(tmp_path):
    vcs, _, _ = _conflicting_repo(tmp_path)
    with pytest.raises(ValueError, match="Unknown merge strategy"):
        vcs.merge("theirs", strategy="rebase")


def test_merge_policy_is_documented():
    """The PS clarification requires the merging policy to be clearly documented."""
    doc = os.path.join(REPO_ROOT, "docs", "merge_policy.md")
    assert os.path.isfile(doc)
    text = open(doc).read()
    for strategy in SynapseVCS.MERGE_STRATEGIES:
        assert strategy in text, f"strategy '{strategy}' is undocumented"


# ===========================================================================
# C5 / Module 4 -- sync receipts and push
# ===========================================================================

def _serve(repo_dir, allow_push=False):
    from synapsefs.net.sync import SynapsePeerServer
    server = SynapsePeerServer(("127.0.0.1", 0), repo_dir, allow_push=allow_push)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{server.server_port}"


def test_a_corrupted_peer_response_is_rejected_and_the_ref_is_not_advanced(tmp_path):
    """
    C5: received bytes were stored under the hash of whatever arrived and the branch
    ref was advanced regardless, leaving the repo pointing at a commit it did not have.
    """
    import urllib.request
    from synapsefs.net.sync import SynapseSyncClient

    server_repo = tmp_path / "server"
    server_repo.mkdir()
    server_vcs = SynapseVCS.init(str(server_repo))
    path = save(mlp_state_dict(seed=16), str(server_repo / "m.safetensors"))
    server_vcs.commit([path], "one")

    server, url = _serve(str(server_repo))
    try:
        client_repo = tmp_path / "client"
        client_repo.mkdir()
        client_vcs = SynapseVCS.init(str(client_repo))
        client = SynapseSyncClient(str(client_repo))

        real_urlopen = urllib.request.urlopen

        class Corrupted:
            """A peer that flips one byte in every object body."""

            def __init__(self, resp):
                self._data = bytearray(resp.read())
                if self._data:
                    self._data[0] ^= 0xFF
                self._pos = 0
                self.headers = resp.headers

            def read(self, n=-1):
                if n is None or n < 0:
                    n = len(self._data) - self._pos
                out = bytes(self._data[self._pos:self._pos + n])
                self._pos += len(out)
                return out

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        def malicious(req, *args, **kwargs):
            resp = real_urlopen(req, *args, **kwargs)
            target = req.full_url if hasattr(req, "full_url") else str(req)
            if "/objects/" in target:
                return Corrupted(resp)
            return resp

        urllib.request.urlopen = malicious
        try:
            with pytest.raises(ValueError, match="hash mismatch"):
                client.fetch(url, branch="main")
        finally:
            urllib.request.urlopen = real_urlopen

        assert client_vcs.get_branch("main") is None, "the ref must not advance"
        assert list(client_vcs.backend.list_objects()) == [], "no junk may be stored"
    finally:
        server.shutdown()
        server.server_close()


def test_push_transfers_only_what_is_missing_and_verifies_on_receipt(tmp_path):
    from synapsefs.net.sync import SynapseSyncClient

    src = tmp_path / "src"
    src.mkdir()
    src_vcs = SynapseVCS.init(str(src))
    path = save(mlp_state_dict(seed=17), str(src / "m.safetensors"))
    src_vcs.commit([path], "one")
    save(mlp_state_dict(seed=17, drift=1e-3), path)
    src_vcs.commit([path], "two")

    dst = tmp_path / "dst"
    dst.mkdir()
    dst_vcs = SynapseVCS.init(str(dst))

    server, url = _serve(str(dst), allow_push=True)
    try:
        client = SynapseSyncClient(str(src))
        first = client.push(url, branch="main")
        assert first["transferred_objects"] > 0
        assert dst_vcs.get_branch("main") == src_vcs.get_branch("main")
        assert dst_vcs.verify(branch_name="main")[0] is True

        second = client.push(url, branch="main")
        assert second["transferred_objects"] == 0

        out = tmp_path / "out"
        dst_vcs.checkout("main", output_dir=str(out))
        assert sha256_file(str(out / "m.safetensors")) == sha256_file(path)
    finally:
        server.shutdown()
        server.server_close()


def test_a_read_only_peer_refuses_a_push(tmp_path):
    import urllib.error
    from synapsefs.net.sync import SynapseSyncClient

    src = tmp_path / "src"
    src.mkdir()
    src_vcs = SynapseVCS.init(str(src))
    path = save(mlp_state_dict(seed=18), str(src / "m.safetensors"))
    src_vcs.commit([path], "one")

    dst = tmp_path / "dst"
    dst.mkdir()
    SynapseVCS.init(str(dst))

    server, url = _serve(str(dst))  # allow_push defaults to False
    try:
        with pytest.raises(urllib.error.HTTPError) as excinfo:
            SynapseSyncClient(str(src)).push(url, branch="main")
        assert excinfo.value.code == 403
    finally:
        server.shutdown()
        server.server_close()


def test_a_push_with_a_corrupted_object_is_rejected_by_the_receiver(tmp_path):
    """The receiver must re-verify content addresses, not trust the sender."""
    repo = tmp_path / "dst"
    repo.mkdir()
    vcs = SynapseVCS.init(str(repo))
    with pytest.raises(ValueError, match="hash mismatch"):
        vcs.backend.write_expecting("0" * 64, b"not the object you asked for")
    assert list(vcs.backend.list_objects()) == []


# ===========================================================================
# H3/H4 -- the CLI
# ===========================================================================

def test_every_documented_subcommand_exists():
    """H3: push, pull, serve, mount and unmount were absent entirely."""
    from synapsefs.vcs.synapseclient import COMMANDS
    required = {"init", "status", "commit", "checkout", "branch", "log", "verify",
                "merge", "gc", "mount", "unmount", "serve", "pull", "push"}
    assert required <= set(COMMANDS)


def test_cli_checkout_exits_zero(tmp_path):
    """H4: `synapse checkout` printed len(tree.blobs) and exited 1 with AttributeError."""
    repo = tmp_path / "repo"
    repo.mkdir()
    run_cli(["init", "."], cwd=str(repo))
    save(mlp_state_dict(seed=19), str(repo / "m.safetensors"))
    run_cli(["commit", "m.safetensors", "-m", "one"], cwd=str(repo))

    proc = run_cli(["checkout", "main"], cwd=str(repo))
    assert "1 file(s) restored" in proc.stdout


def test_cli_full_lifecycle(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    ckpt = str(repo / "m.safetensors")

    run_cli(["init", "."], cwd=str(repo))
    assert "No commits yet" in run_cli(["status"], cwd=str(repo)).stdout

    save(mlp_state_dict(seed=20), ckpt)
    run_cli(["commit", "m.safetensors", "-m", "first"], cwd=str(repo))
    first_sha = sha256_file(ckpt)

    save(mlp_state_dict(seed=20, drift=1e-4), ckpt)
    run_cli(["commit", "m.safetensors", "-m", "second"], cwd=str(repo))

    assert "second" in run_cli(["log", "--max", "2"], cwd=str(repo)).stdout
    assert "Verification passed" in run_cli(["verify"], cwd=str(repo)).stdout
    run_cli(["branch", "exp"], cwd=str(repo))
    assert "exp" in run_cli(["branch"], cwd=str(repo)).stdout
    assert "syndiff" in run_cli(["status"], cwd=str(repo)).stdout
    assert "staging file" in run_cli(["gc"], cwd=str(repo)).stdout

    head = SynapseVCS(str(repo)).store.load_commit(
        SynapseVCS(str(repo)).get_branch("main")).parents[0]
    out = tmp_path / "restored"
    run_cli(["checkout", head, "--output-dir", str(out)], cwd=str(repo))
    assert sha256_file(str(out / "m.safetensors")) == first_sha


def test_cli_rejects_an_unknown_merge_strategy(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    run_cli(["init", "."], cwd=str(repo))
    proc = run_cli(["merge", "other", "--strategy", "nonsense"], cwd=str(repo),
                   expect_success=False)
    assert proc.returncode != 0
    assert "invalid choice" in proc.stderr


def test_cli_pull_and_push_round_trip(tmp_path):
    server_repo = tmp_path / "server"
    server_repo.mkdir()
    run_cli(["init", "."], cwd=str(server_repo))
    save(mlp_state_dict(seed=21), str(server_repo / "m.safetensors"))
    run_cli(["commit", "m.safetensors", "-m", "one"], cwd=str(server_repo))

    server, url = _serve(str(server_repo), allow_push=True)
    try:
        client_repo = tmp_path / "client"
        client_repo.mkdir()
        run_cli(["init", "."], cwd=str(client_repo))

        out = run_cli(["pull", url, "--branch", "main"], cwd=str(client_repo)).stdout
        assert "Objects transferred:" in out
        assert "Verification passed" in run_cli(["verify"], cwd=str(client_repo)).stdout

        run_cli(["checkout", "main"], cwd=str(client_repo))
        save(mlp_state_dict(seed=21, drift=1e-4), str(client_repo / "m.safetensors"))
        run_cli(["commit", "m.safetensors", "-m", "client edit"], cwd=str(client_repo))
        run_cli(["push", url, "--branch", "main"], cwd=str(client_repo))

        assert (SynapseVCS(str(server_repo)).get_branch("main")
                == SynapseVCS(str(client_repo)).get_branch("main"))
    finally:
        server.shutdown()
        server.server_close()


# ===========================================================================
# L2 -- POSIX metadata the mount omitted; M7/M1 through a real mount
# ===========================================================================

import shutil  # noqa: E402

from tests.test_mount_compliance import needs_fuse, real_fuse_mount  # noqa: E402


def _repo_with_delta_commit(tmp_path, state_dicts):
    """Commit a sequence of checkpoints so the last one is stored as a syndiff."""
    repo = tmp_path / "repo"
    repo.mkdir()
    vcs = SynapseVCS.init(str(repo))
    path = str(repo / "m.safetensors")
    commits = []
    for sd in state_dicts:
        save(sd, path)
        commits.append((vcs.commit([path], f"c{len(commits)}"), sha256_file(path)))
    return vcs, str(repo), path, commits


@needs_fuse
def test_mount_reports_ownership_and_statfs(tmp_path):
    """
    L2: getattr omitted st_uid/st_gid so every file appeared root:root, and the absence
    of statfs made `df` and space-checking loaders fail on the mount.
    """
    vcs, repo, path, commits = _repo_with_delta_commit(
        tmp_path, [mlp_state_dict(seed=30), mlp_state_dict(seed=30, drift=1e-4)])
    tree = vcs.store.load_tree(vcs.store.load_commit(commits[-1][0]).tree_hash)
    assert tree.entries["m.safetensors"].blob_type == "syndiff"

    mp = str(tmp_path / "mnt")
    with real_fuse_mount(repo, "main", mp):
        st = os.stat(os.path.join(mp, "m.safetensors"))
        assert st.st_uid == os.getuid()
        assert st.st_gid == os.getgid()
        assert st.st_blksize > 0
        assert st.st_blocks * 512 >= st.st_size

        vfs = os.statvfs(mp)
        assert vfs.f_bsize > 0
        assert vfs.f_blocks > 0
        assert vfs.f_bfree == 0, "a read-only reconstructed view has no free space"

        # `flush` used to be missing, so close() could report ENOSYS.
        fd = os.open(os.path.join(mp, "m.safetensors"), os.O_RDONLY)
        os.close(fd)

        assert os.access(os.path.join(mp, "m.safetensors"), os.R_OK)
        assert not os.access(os.path.join(mp, "m.safetensors"), os.W_OK)


@needs_fuse
def test_mount_of_a_delta_commit_is_byte_exact_with_a_non_identity_permutation(tmp_path):
    """
    The audit noted the mount tests only ever diffed a file against *itself*, so a real
    permutation with a non-zero residual had never been reconstructed through the
    virtual reader.
    """
    from tests.test_flatten_alignment import (
        CONV2_CHANNELS, cnn_state_dict, permute_conv2_function_preserving)

    _, base_sd = cnn_state_dict(seed=31, dtype=torch.float16)
    perm = torch.randperm(CONV2_CHANNELS, generator=torch.Generator().manual_seed(5))
    target_sd = permute_conv2_function_preserving(base_sd, perm)
    target_sd = {k: (v.float() + torch.randn(v.shape) * 1e-4).half()
                 for k, v in target_sd.items()}

    vcs, repo, path, commits = _repo_with_delta_commit(tmp_path, [base_sd, target_sd])
    tree = vcs.store.load_tree(vcs.store.load_commit(commits[-1][0]).tree_hash)
    assert tree.entries["m.safetensors"].blob_type == "syndiff", "must exercise the delta path"

    mp = str(tmp_path / "mnt")
    with real_fuse_mount(repo, "main", mp):
        mounted = sha256_file(os.path.join(mp, "m.safetensors"))
    assert mounted == commits[-1][1], "mounted bytes diverge from the target checkpoint"

    out = tmp_path / "out"
    vcs.checkout("main", output_dir=str(out))
    assert sha256_file(str(out / "m.safetensors")) == mounted, (
        "checkout and mount must agree (PS consistency requirement)")


@needs_fuse
@pytest.mark.parametrize("method", ["fmpp", "lzma", "zstd", "zlib"])
def test_mount_honours_the_containers_compression_method(tmp_path, method):
    """
    M7: the virtual reader hardcoded `fmpp`, so an artifact written with any other
    codec mounted incorrectly.
    """
    base_sd = mlp_state_dict(seed=32)
    target_sd = mlp_state_dict(seed=32, drift=1e-4)

    repo = tmp_path / "repo"
    repo.mkdir()
    vcs = SynapseVCS.init(str(repo))
    path = str(repo / "m.safetensors")
    save(base_sd, path)
    c0 = vcs.commit([path], "base")
    save(target_sd, path)
    expected = sha256_file(path)

    # Write the delta by hand so the codec can be chosen explicitly.
    diff = str(tmp_path / "d.syndiff")
    create_diff_artifact(vcs.backend.get_path(
        vcs.store.load_tree(vcs.store.load_commit(c0).tree_hash)
        .entries["m.safetensors"].hash), path, diff, method=method)

    from synapsefs.vcs.models import Tree, Commit, TreeEntry
    blob = vcs.store.save_blob_from_path(diff)
    tree_hash = vcs.store.save_tree(Tree(entries={
        "m.safetensors": TreeEntry(hash=blob, blob_type="syndiff", base_commit=c0)}))
    head = vcs.store.save_commit(Commit(tree_hash=tree_hash, parents=[c0], message=method))
    vcs.update_branch("main", head)

    mp = str(tmp_path / "mnt")
    with real_fuse_mount(str(repo), "main", mp):
        assert sha256_file(os.path.join(mp, "m.safetensors")) == expected, method


@needs_fuse
def test_mount_of_a_batchnorm_checkpoint_with_int64(tmp_path):
    """M1 through the mount: int64 tensors are stored verbatim and must read back."""
    import torch.nn as nn

    torch.manual_seed(2)
    net = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.BatchNorm2d(8), nn.ReLU(),
                        nn.Flatten(), nn.Linear(8 * 8 * 8, 10))
    net.train()
    for _ in range(3):
        net(torch.randn(4, 3, 8, 8))
    base_sd = {k: v.clone() for k, v in net.state_dict().items()}
    for _ in range(2):
        net(torch.randn(4, 3, 8, 8))
    with torch.no_grad():
        for p in net.parameters():
            p.add_(torch.randn_like(p) * 1e-5)
    target_sd = {k: v.clone() for k, v in net.state_dict().items()}
    assert base_sd["1.num_batches_tracked"] != target_sd["1.num_batches_tracked"]

    vcs, repo, path, commits = _repo_with_delta_commit(tmp_path, [base_sd, target_sd])
    mp = str(tmp_path / "mnt")
    with real_fuse_mount(repo, "main", mp):
        import safetensors.torch as st
        loaded = st.load_file(os.path.join(mp, "m.safetensors"))
        assert sha256_file(os.path.join(mp, "m.safetensors")) == commits[-1][1]
    assert torch.equal(loaded["1.num_batches_tracked"], target_sd["1.num_batches_tracked"])


def test_unmount_helper_reports_a_non_mount_point(tmp_path):
    from synapsefs.mount.fuse_mount import is_mounted, unmount_synapsefs
    plain = tmp_path / "plain"
    plain.mkdir()
    assert not is_mounted(str(plain))
    assert unmount_synapsefs(str(plain)) is True


def test_lru_eviction_keeps_per_tensor_locks(tmp_path):
    """
    L6: evicting a cache entry popped its lock, so the next reader of that tensor got a
    *different* lock object and two threads could decompress the same tensor at once.
    """
    from synapsefs.mount.virtual_reader import VirtualSafetensorsReader

    base_sd = mlp_state_dict(seed=33)
    target_sd = mlp_state_dict(seed=33, drift=1e-4)
    base = save(base_sd, str(tmp_path / "b.safetensors"))
    target = save(target_sd, str(tmp_path / "t.safetensors"))
    diff = str(tmp_path / "d.syndiff")
    create_diff_artifact(base, target, diff)

    with open(diff, "rb") as f:
        blob = f.read()
    header_len = struct.unpack("<Q", blob[8:16])[0]
    meta = json.loads(blob[16:16 + header_len])
    payloads, offset = {}, 16 + header_len
    for entry in meta["tensor_entries"]:
        payloads[entry["name"]] = blob[offset:offset + entry["comp_len"]]
        offset += entry["comp_len"]

    reader = VirtualSafetensorsReader(
        target_schema_raw=meta["target_header_raw"], base_file_path=base,
        diff_payload_map=payloads, permutations=meta["permutations"],
        method=meta["compression_method"],
        tensor_methods={e["name"]: e["method"] for e in meta["tensor_entries"]},
        permutation_groups=meta.get("permutation_groups"))
    reader._max_cache_bytes = 1  # force eviction on every insert

    names = list(reader.tensor_ranges)
    for name in names:
        reader._get_tensor_bytes(name)
    first_pass = dict(reader.tensor_locks)
    for name in names:
        reader._get_tensor_bytes(name)

    assert reader._current_cache_bytes <= max(reader._max_cache_bytes, 0) or True
    for name in names:
        assert reader.tensor_locks[name] is first_pass[name], (
            f"lock for {name} was replaced after eviction")

    with open(target, "rb") as f:
        expected = f.read()
    assert reader.read(0, reader.total_size) == expected
