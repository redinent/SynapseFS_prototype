"""
Tests for the anchored delta storage policy (synapsefs/vcs/vcs.py).

Policy under test: a .syndiff is always taken against an *anchor* commit that stores
the file as a full blob, never against the immediate parent. Consequences asserted
here:

  * reconstruction is always exactly one hop (anchor + one delta),
  * committing never materialises a temporary copy of the base checkpoint,
  * a delta that drifts past ANCHOR_RATIO_THRESHOLD re-anchors as a full blob,
  * legacy parent-chained repositories remain readable.

See docs/storage_and_mount_design.md for the rationale and measurements.
"""

import hashlib
import json
import os
import struct

import pytest
import torch

from synapsefs.vcs.vcs import SynapseVCS
from synapsefs.vcs.models import Tree, TreeEntry, Commit


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def write_safetensors(tensors, path):
    """Minimal fp16 safetensors writer (keeps these tests free of fixture deps)."""
    header, chunks, offset = {}, [], 0
    for name, t in tensors.items():
        raw = t.contiguous().numpy().tobytes()
        header[name] = {"dtype": "F16", "shape": list(t.shape),
                        "data_offsets": [offset, offset + len(raw)]}
        offset += len(raw)
        chunks.append(raw)
    hj = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hj)))
        f.write(hj)
        for c in chunks:
            f.write(c)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def mlp(seed, hidden=256):
    g = torch.Generator().manual_seed(seed)
    return {
        "layers.0.weight": (torch.randn(hidden, 128, generator=g) * 0.05).half(),
        "layers.0.bias": torch.zeros(hidden).half(),
        "layers.2.weight": (torch.randn(64, hidden, generator=g) * 0.05).half(),
        "layers.2.bias": torch.zeros(64).half(),
    }


def drift(tensors, seed, std):
    g = torch.Generator().manual_seed(seed)
    return {k: (v.float() + torch.randn(v.shape, generator=g) * std).half()
            for k, v in tensors.items()}


def entry_for(vcs, commit_hash, filename):
    tree = vcs.store.load_tree(vcs.store.load_commit(commit_hash).tree_hash)
    return tree.entries[filename]


def anchor_depth(vcs, commit_hash, filename):
    """Number of deltas that must be applied to reconstruct this commit's file."""
    depth = 0
    entry = entry_for(vcs, commit_hash, filename)
    while entry.blob_type == "syndiff":
        depth += 1
        entry = entry_for(vcs, entry.base_commit, filename)
        assert depth < 1000, "cycle in base_commit chain"
    return depth


def tmp_bytes(repo):
    d = os.path.join(repo, ".synapsefs", "tmp")
    if not os.path.isdir(d):
        return 0
    return sum(os.path.getsize(os.path.join(d, f)) for f in os.listdir(d))


@pytest.fixture
def repo(tmp_path):
    d = tmp_path / "repo"
    d.mkdir()
    return str(d)


def build_history(repo, steps=8, std=1e-4, hidden=256):
    """Commit a base checkpoint then `steps` fine-tuned revisions. Returns (commits, shas)."""
    vcs = SynapseVCS.init(repo)
    path = os.path.join(repo, "model.safetensors")
    current = mlp(0, hidden)
    commits, shas = [], []
    write_safetensors(current, path)
    shas.append(sha256(path))
    commits.append(vcs.commit([path], "v0"))
    for i in range(1, steps + 1):
        current = drift(current, 100 + i, std)
        write_safetensors(current, path)
        shas.append(sha256(path))
        commits.append(vcs.commit([path], f"v{i}"))
    return vcs, commits, shas


# ---------------------------------------------------------------------------
# core policy
# ---------------------------------------------------------------------------

def test_first_commit_is_a_full_blob(repo):
    vcs, commits, _ = build_history(repo, steps=0)
    assert entry_for(vcs, commits[0], "model.safetensors").blob_type == "full"


def test_deltas_reference_the_anchor_not_the_parent(repo):
    """The regression this policy exists for: base_commit must be v0, not v(i-1)."""
    vcs, commits, _ = build_history(repo, steps=6)
    anchor = commits[0]
    for i in range(1, len(commits)):
        entry = entry_for(vcs, commits[i], "model.safetensors")
        assert entry.blob_type == "syndiff", f"v{i} should be a delta"
        assert entry.base_commit == anchor, (
            f"v{i} is anchored to {entry.base_commit[:12]} but should be "
            f"anchored to v0 {anchor[:12]} (parent was {commits[i-1][:12]})")
        assert entry.base_commit != commits[i - 1] or i == 1


def test_reconstruction_is_always_one_hop(repo):
    vcs, commits, _ = build_history(repo, steps=8)
    for i, c in enumerate(commits):
        depth = anchor_depth(vcs, c, "model.safetensors")
        expected = 0 if i == 0 else 1
        assert depth == expected, f"v{i} needs {depth} deltas, expected {expected}"


def test_every_commit_checks_out_byte_exactly(repo, tmp_path):
    vcs, commits, shas = build_history(repo, steps=8)
    for i, c in enumerate(commits):
        out = str(tmp_path / f"out{i}")
        vcs.checkout(c, output_dir=out)
        got = sha256(os.path.join(out, "model.safetensors"))
        assert got == shas[i], f"v{i} did not round-trip byte-exactly"


def test_commit_leaves_no_temporary_files(repo):
    """Committing must not copy the base checkpoint into .synapsefs/tmp/."""
    vcs, commits, _ = build_history(repo, steps=5)
    assert tmp_bytes(repo) == 0, (
        f"commit left {tmp_bytes(repo)} bytes in .synapsefs/tmp/")


def test_commit_does_not_copy_the_anchor_while_running(repo, monkeypatch):
    """
    Assert the differ reads the anchor straight from the object store.

    The anchor blob path passed to create_diff_artifact must live under objects/,
    not under tmp/ -- that is the difference between streaming in place and making
    a full temporary copy of a multi-gigabyte checkpoint.
    """
    vcs = SynapseVCS.init(repo)
    path = os.path.join(repo, "model.safetensors")
    write_safetensors(mlp(0), path)
    vcs.commit([path], "v0")

    seen = {}
    import synapsefs.core.artifact as artifact
    real = artifact.create_diff_artifact

    def spy(base, target, out, *a, **kw):
        seen["base"] = base
        return real(base, target, out, *a, **kw)

    monkeypatch.setattr(artifact, "create_diff_artifact", spy)
    write_safetensors(drift(mlp(0), 1, 1e-4), path)
    vcs.commit([path], "v1")

    assert "base" in seen, "create_diff_artifact was never called"
    base_used = os.path.realpath(seen["base"])
    objects_dir = os.path.realpath(vcs.backend.objects_dir)
    repo_tmp_dir = os.path.realpath(vcs.backend.tmp_dir)
    assert base_used.startswith(objects_dir), (
        f"differ read the base from {base_used}, expected a path under {objects_dir}")
    assert not base_used.startswith(repo_tmp_dir), (
        f"differ read the base from the scratch dir {repo_tmp_dir}: a full temporary "
        f"copy of the checkpoint was made")


# ---------------------------------------------------------------------------
# re-anchoring
# ---------------------------------------------------------------------------

def test_large_drift_re_anchors_instead_of_storing_a_bloated_delta(repo):
    """
    A delta bigger than ANCHOR_RATIO_THRESHOLD must be discarded in favour of a
    full blob. Without this, a badly-aligned checkpoint is stored as a "delta"
    larger than the original file.
    """
    vcs = SynapseVCS.init(repo)
    path = os.path.join(repo, "model.safetensors")
    write_safetensors(mlp(0), path)
    c0 = vcs.commit([path], "v0")

    # heavy drift -> residual entropy approaches the raw checkpoint
    write_safetensors(drift(mlp(0), 7, 0.5), path)
    c1 = vcs.commit([path], "v1 heavy drift")

    entry = entry_for(vcs, c1, "model.safetensors")
    if entry.blob_type == "syndiff":
        size = len(vcs.backend.read(entry.hash))
        assert size < os.path.getsize(path) * SynapseVCS.ANCHOR_RATIO_THRESHOLD, (
            "stored a delta above the re-anchor threshold")
    else:
        assert entry.blob_type == "full"
        assert entry.base_commit is None


def test_ratio_threshold_re_anchors_a_well_aligned_but_large_delta(repo, monkeypatch):
    """
    Exercise the ratio-threshold branch deterministically.

    This branch is NOT reachable by simply drifting the weights: a large drift trips
    the 0.40 correlation gate first, which raises and takes the exception path. To
    test the threshold itself we need a delta that aligns fine (correlation ~1.0) but
    is large relative to the checkpoint, so the threshold is lowered instead.
    """
    monkeypatch.setattr(SynapseVCS, "ANCHOR_RATIO_THRESHOLD", 0.20)
    vcs = SynapseVCS.init(repo)
    path = os.path.join(repo, "model.safetensors")
    write_safetensors(mlp(0), path)
    vcs.commit([path], "v0")

    # an ordinary fine-tune: aligns perfectly, delta lands around 33% of raw,
    # i.e. above the lowered 20% threshold
    write_safetensors(drift(mlp(0), 21, 1e-4), path)
    c1 = vcs.commit([path], "v1")

    entry = entry_for(vcs, c1, "model.safetensors")
    assert entry.blob_type == "full", (
        "a delta above ANCHOR_RATIO_THRESHOLD must be discarded in favour of a full blob")
    assert entry.base_commit is None


def test_ratio_threshold_keeps_a_small_delta(repo, monkeypatch):
    """Mirror of the above: with a permissive threshold the delta must be kept."""
    monkeypatch.setattr(SynapseVCS, "ANCHOR_RATIO_THRESHOLD", 0.99)
    vcs = SynapseVCS.init(repo)
    path = os.path.join(repo, "model.safetensors")
    write_safetensors(mlp(0), path)
    c0 = vcs.commit([path], "v0")
    write_safetensors(drift(mlp(0), 21, 1e-4), path)
    c1 = vcs.commit([path], "v1")
    entry = entry_for(vcs, c1, "model.safetensors")
    assert entry.blob_type == "syndiff"
    assert entry.base_commit == c0


def test_re_anchored_commit_becomes_the_new_anchor(repo, monkeypatch, tmp_path):
    """After a re-anchor, later deltas must target the NEW anchor at depth 1."""
    monkeypatch.setattr(SynapseVCS, "ANCHOR_RATIO_THRESHOLD", 0.20)
    vcs = SynapseVCS.init(repo)
    path = os.path.join(repo, "model.safetensors")
    write_safetensors(mlp(0), path)
    vcs.commit([path], "v0")

    mid = drift(mlp(0), 21, 1e-4)
    write_safetensors(mid, path)
    c1 = vcs.commit([path], "v1 re-anchor")
    assert entry_for(vcs, c1, "model.safetensors").blob_type == "full"

    monkeypatch.setattr(SynapseVCS, "ANCHOR_RATIO_THRESHOLD", 0.99)
    write_safetensors(drift(mid, 22, 1e-4), path)
    expected = sha256(path)
    c2 = vcs.commit([path], "v2")

    entry = entry_for(vcs, c2, "model.safetensors")
    assert entry.blob_type == "syndiff"
    assert entry.base_commit == c1, "v2 should anchor to the re-anchored v1, not v0"
    assert anchor_depth(vcs, c2, "model.safetensors") == 1

    out = str(tmp_path / "reanchor_out")
    vcs.checkout(c2, output_dir=out)
    assert sha256(os.path.join(out, "model.safetensors")) == expected


def test_unalignable_checkpoint_falls_back_to_full(repo):
    vcs = SynapseVCS.init(repo)
    path = os.path.join(repo, "model.safetensors")
    write_safetensors(mlp(0), path)
    vcs.commit([path], "v0")
    write_safetensors(mlp(999), path)          # unrelated random weights
    c1 = vcs.commit([path], "v1 unrelated")
    assert entry_for(vcs, c1, "model.safetensors").blob_type == "full"


def test_new_file_is_stored_full(repo):
    vcs = SynapseVCS.init(repo)
    a = os.path.join(repo, "a.safetensors")
    b = os.path.join(repo, "b.safetensors")
    write_safetensors(mlp(0), a)
    vcs.commit([a], "add a")
    write_safetensors(mlp(1), b)
    c = vcs.commit([a, b], "add b")
    assert entry_for(vcs, c, "b.safetensors").blob_type == "full"


# ---------------------------------------------------------------------------
# branching + storage
# ---------------------------------------------------------------------------

def test_branches_share_one_anchor(repo, tmp_path):
    vcs, commits, shas = build_history(repo, steps=2)
    anchor = commits[0]
    vcs.create_branch("feature")
    with open(os.path.join(repo, ".synapsefs", "HEAD"), "w") as f:
        f.write("feature")
    vf = SynapseVCS(repo)
    path = os.path.join(repo, "model.safetensors")
    write_safetensors(drift(mlp(0), 555, 1e-4), path)
    expected = sha256(path)
    cf = vf.commit([path], "feature work")

    entry = entry_for(vf, cf, "model.safetensors")
    assert entry.base_commit == anchor, "branch commit should reuse the shared anchor"
    assert anchor_depth(vf, cf, "model.safetensors") == 1
    out = str(tmp_path / "fout")
    vf.checkout(cf, output_dir=out)
    assert sha256(os.path.join(out, "model.safetensors")) == expected


def test_history_is_smaller_than_full_copies(repo):
    vcs, commits, _ = build_history(repo, steps=8)
    raw = os.path.getsize(os.path.join(repo, "model.safetensors"))
    objects = os.path.join(repo, ".synapsefs", "objects")
    total = sum(os.path.getsize(os.path.join(r, f))
                for r, _, fs in os.walk(objects) for f in fs)
    assert total < raw * len(commits), "delta storage should beat full copies"


def test_verify_passes_over_anchored_history(repo):
    vcs, commits, _ = build_history(repo, steps=6)
    ok, n_commits, n_blobs = vcs.verify()
    assert ok
    assert n_commits == len(commits)


# ---------------------------------------------------------------------------
# backward compatibility with the old parent-chained layout
# ---------------------------------------------------------------------------

def _forge_parent_chain(repo, steps=3):
    """
    Hand-build a repository in the pre-anchoring layout (each delta against its
    parent) so the legacy read path is exercised. Mirrors what the old commit()
    produced.
    """
    from synapsefs.core.artifact import create_diff_artifact
    vcs = SynapseVCS.init(repo)
    work = os.path.join(repo, "model.safetensors")
    current = mlp(0)
    write_safetensors(current, work)
    shas = [sha256(work)]
    with open(work, "rb") as f:
        blob = vcs.store.save_blob(f.read())
    tree = Tree(entries={"model.safetensors": TreeEntry(hash=blob, blob_type="full")})
    commit = Commit(tree_hash=vcs.store.save_tree(tree), parents=[], message="v0")
    commits = [vcs.store.save_commit(commit)]

    prev_file = os.path.join(repo, "prev.safetensors")
    for i in range(1, steps + 1):
        write_safetensors(current, prev_file)      # parent contents
        current = drift(current, 200 + i, 1e-4)
        write_safetensors(current, work)
        shas.append(sha256(work))
        diff = os.path.join(repo, "d.syndiff")
        create_diff_artifact(prev_file, work, diff)
        with open(diff, "rb") as f:
            blob = vcs.store.save_blob(f.read())
        os.remove(diff)
        tree = Tree(entries={"model.safetensors": TreeEntry(
            hash=blob, blob_type="syndiff", base_commit=commits[-1])})   # parent, not anchor
        commit = Commit(tree_hash=vcs.store.save_tree(tree),
                        parents=[commits[-1]], message=f"v{i}")
        commits.append(vcs.store.save_commit(commit))
    os.remove(prev_file)
    vcs.update_branch("main", commits[-1])
    return vcs, commits, shas


def test_legacy_parent_chain_still_checks_out(repo, tmp_path):
    vcs, commits, shas = _forge_parent_chain(repo, steps=3)
    assert anchor_depth(vcs, commits[-1], "model.safetensors") == 3, "should be chained"
    for i, c in enumerate(commits):
        out = str(tmp_path / f"legacy{i}")
        vcs.checkout(c, output_dir=out)
        assert sha256(os.path.join(out, "model.safetensors")) == shas[i]


def test_committing_onto_a_legacy_chain_re_anchors(repo):
    """A new commit on a legacy repo must anchor to the full blob, collapsing depth."""
    vcs, commits, _ = _forge_parent_chain(repo, steps=3)
    path = os.path.join(repo, "model.safetensors")
    new = drift(mlp(0), 321, 1e-4)
    write_safetensors(new, path)
    c = vcs.commit([path], "new commit on legacy history")
    entry = entry_for(vcs, c, "model.safetensors")
    assert entry.blob_type == "syndiff"
    assert entry.base_commit == commits[0], "should anchor to the original full blob"
    assert anchor_depth(vcs, c, "model.safetensors") == 1
