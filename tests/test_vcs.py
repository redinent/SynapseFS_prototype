"""Merkle VCS: commit/checkout/branch/merge/verify, tamper detection, crash recovery."""
import os

import pytest
import torch

from synapsefs.io.safetensors_stream import file_sha256
from synapsefs.vcs.vcs import SynapseVCS, MergeConflictError, InvalidBranchNameError, validate_branch_name

from fixture_models import make_mlp, permute_mlp, perturb, save_checkpoint


CKPT = "model.safetensors"


@pytest.fixture()
def repo(tmp_path):
    repo_dir = tmp_path / "repo"
    vcs = SynapseVCS.init(str(repo_dir))
    return vcs


def _make_versions(tmp_path, n=3, width=48, depth=3, seed=100):
    """n successive fine-tune states of one model, saved under work/v<i>/."""
    sd, cfg = make_mlp(depth=depth, width=width, dtype=torch.float16, seed=seed)
    versions = []
    cur = sd
    for i in range(n):
        d = tmp_path / "work" / f"v{i}"
        d.mkdir(parents=True, exist_ok=True)
        path = save_checkpoint(cur, str(d / CKPT), cfg)
        versions.append(path)
        nxt = perturb(cur, scale=1e-3, seed=seed + i + 1)
        cur, _ = permute_mlp(nxt, seed=seed + 50 + i)
    return versions


# ---------------------------------------------------------------------------
# Commit / checkout / anchoring
# ---------------------------------------------------------------------------

def test_commit_checkout_byte_exact_across_versions(repo, tmp_path):
    versions = _make_versions(tmp_path, n=3)
    hashes = [repo.commit([v], f"v{i}") for i, v in enumerate(versions)]

    for i, commit_hash in enumerate(hashes):
        out = tmp_path / f"restore{i}"
        repo.checkout(commit_hash, output_dir=str(out))
        assert file_sha256(str(out / CKPT)) == file_sha256(versions[i]), \
            f"version {i} did not restore byte-exactly"


def test_second_commit_stored_as_syndiff(repo, tmp_path):
    versions = _make_versions(tmp_path, n=2)
    repo.commit([versions[0]], "v0")
    h1 = repo.commit([versions[1]], "v1")

    tree = repo.store.load_tree(repo.store.load_commit(h1).tree_hash)
    entry = tree.entries[CKPT]
    assert entry.blob_type == "syndiff"
    assert entry.base_commit is not None
    # The delta must be materially smaller than the checkpoint it replaces.
    diff_size = repo.backend.blob_size(entry.hash)
    raw_size = os.path.getsize(versions[1])
    assert diff_size < raw_size * SynapseVCS.ANCHOR_RATIO_THRESHOLD


def test_single_hop_anchoring(repo, tmp_path):
    # Every syndiff's base_commit must store the file as a FULL blob (one-hop rule).
    versions = _make_versions(tmp_path, n=4)
    hashes = [repo.commit([v], f"v{i}") for i, v in enumerate(versions)]

    for h in hashes[1:]:
        tree = repo.store.load_tree(repo.store.load_commit(h).tree_hash)
        entry = tree.entries[CKPT]
        if entry.blob_type != "syndiff":
            continue
        base_tree = repo.store.load_tree(
            repo.store.load_commit(entry.base_commit).tree_hash)
        assert base_tree.entries[CKPT].blob_type == "full", \
            "syndiff chained onto another syndiff: single-hop anchoring violated"


def test_unrelated_checkpoint_falls_back_to_full_blob(repo, tmp_path):
    sd_a, cfg = make_mlp(depth=3, width=48, dtype=torch.float16, seed=1)
    sd_b, _ = make_mlp(depth=3, width=48, dtype=torch.float16, seed=2)
    d = tmp_path / "w"
    d.mkdir()
    p1 = save_checkpoint(sd_a, str(d / CKPT), cfg)
    repo.commit([p1], "v0")
    p2 = save_checkpoint(sd_b, str(d / CKPT), cfg)
    h = repo.commit([p2], "unrelated")

    tree = repo.store.load_tree(repo.store.load_commit(h).tree_hash)
    assert tree.entries[CKPT].blob_type == "full", \
        "an unalignable checkpoint must re-anchor, not store a useless delta"
    out = tmp_path / "restore"
    repo.checkout(h, output_dir=str(out))
    assert file_sha256(str(out / CKPT)) == file_sha256(p2)


def test_untouched_files_carried_forward(repo, tmp_path):
    versions = _make_versions(tmp_path, n=2)
    other = tmp_path / "notes.txt"
    other.write_text("hyperparams: lr=3e-4")
    repo.commit([versions[0], str(other)], "v0 + notes")
    h1 = repo.commit([versions[1]], "v1 only")

    tree = repo.store.load_tree(repo.store.load_commit(h1).tree_hash)
    assert "notes.txt" in tree.entries, "commit() must snapshot, not drop untouched files"


# ---------------------------------------------------------------------------
# Branch / detached HEAD / log
# ---------------------------------------------------------------------------

def test_branch_and_checkout_semantics(repo, tmp_path):
    versions = _make_versions(tmp_path, n=3)
    h0 = repo.commit([versions[0]], "v0")
    repo.commit([versions[1]], "v1")

    repo.create_branch("experiment")
    assert set(repo.list_branches()) == {"main", "experiment"}

    repo.checkout("experiment", output_dir=str(tmp_path / "exp"))
    assert repo.get_current_branch() == "experiment"
    h2 = repo.commit([versions[2]], "exp v2")
    assert repo.get_branch("experiment") == h2
    assert repo.get_branch("main") != h2, "commit on a branch must not move main"

    # Detached HEAD: checkout a raw commit, commit there, branch it.
    repo.checkout(h0, output_dir=str(tmp_path / "det"))
    assert repo.is_detached()
    hd = repo.commit([versions[2]], "detached work")
    assert repo.get_head_commit() == hd
    repo.create_branch("rescued")
    assert repo.get_branch("rescued") == hd


def test_checkout_invalid_target_leaves_head_untouched(repo, tmp_path):
    versions = _make_versions(tmp_path, n=1)
    repo.commit([versions[0]], "v0")
    head_before = repo.get_head_commit()

    with pytest.raises(ValueError):
        repo.checkout("deadbeef" * 8, output_dir=str(tmp_path / "x"))
    with pytest.raises(ValueError):
        repo.checkout("not-a-ref", output_dir=str(tmp_path / "x"))

    assert not repo.is_detached(), "failed checkout must not detach HEAD"
    assert repo.get_head_commit() == head_before


def test_invalid_branch_names_rejected():
    for bad in ("../../pwned", "/abs", "a//b", "", "a/../b"):
        with pytest.raises(InvalidBranchNameError):
            validate_branch_name(bad)
    assert validate_branch_name("feature/lr-3e-4") == "feature/lr-3e-4"


def test_log_walks_history(repo, tmp_path):
    versions = _make_versions(tmp_path, n=3)
    hashes = [repo.commit([v], f"v{i}") for i, v in enumerate(versions)]
    entries = repo.log()
    assert [h for h, _ in entries] == list(reversed(hashes))


# ---------------------------------------------------------------------------
# Merge
# ---------------------------------------------------------------------------

def _fork(repo, tmp_path, versions):
    repo.commit([versions[0]], "base")
    repo.create_branch("side")
    return repo


def test_fast_forward_merge(repo, tmp_path):
    versions = _make_versions(tmp_path, n=2)
    _fork(repo, tmp_path, versions)
    repo.checkout("side", output_dir=str(tmp_path / "s"))
    h1 = repo.commit([versions[1]], "side v1")
    repo.checkout("main", output_dir=str(tmp_path / "m"))
    result = repo.merge("side")
    assert result == h1
    assert repo.get_branch("main") == h1


def test_three_way_merge_disjoint_files(repo, tmp_path):
    versions = _make_versions(tmp_path, n=1)
    a = tmp_path / "a.txt"; a.write_text("A")
    b = tmp_path / "b.txt"; b.write_text("B")
    _fork(repo, tmp_path, versions)

    repo.checkout("side", output_dir=str(tmp_path / "s"))
    repo.commit([str(b)], "side adds b")
    repo.checkout("main", output_dir=str(tmp_path / "m"))
    repo.commit([str(a)], "main adds a")

    merge_hash = repo.merge("side")
    commit = repo.store.load_commit(merge_hash)
    assert len(commit.parents) == 2
    tree = repo.store.load_tree(commit.tree_hash)
    assert {"a.txt", "b.txt", CKPT} <= set(tree.entries)


def test_merge_conflict_strategies(repo, tmp_path):
    versions = _make_versions(tmp_path, n=3)
    _fork(repo, tmp_path, versions)

    repo.checkout("side", output_dir=str(tmp_path / "s"))
    repo.commit([versions[1]], "side edit")
    side_entry_hash = repo.store.load_tree(
        repo.store.load_commit(repo.get_branch("side")).tree_hash).entries[CKPT].hash

    repo.checkout("main", output_dir=str(tmp_path / "m"))
    repo.commit([versions[2]], "main edit")
    main_entry_hash = repo.store.load_tree(
        repo.store.load_commit(repo.get_branch("main")).tree_hash).entries[CKPT].hash

    # Fork the diverged state now: after the "ours" merge below, `side` becomes an
    # ancestor of main, so the "theirs" case needs its own pre-merge branch.
    repo.create_branch("main2", source_branch="main")

    with pytest.raises(MergeConflictError) as exc:
        repo.merge("side")
    assert CKPT in exc.value.conflicts

    h_ours = repo.merge("side", strategy="ours")
    tree = repo.store.load_tree(repo.store.load_commit(h_ours).tree_hash)
    assert tree.entries[CKPT].hash == main_entry_hash

    repo.checkout("main2", output_dir=str(tmp_path / "m2"))
    h_theirs = repo.merge("side", strategy="theirs")
    tree = repo.store.load_tree(repo.store.load_commit(h_theirs).tree_hash)
    assert tree.entries[CKPT].hash == side_entry_hash


def test_merged_checkpoint_restores_byte_exact(repo, tmp_path):
    versions = _make_versions(tmp_path, n=2)
    _fork(repo, tmp_path, versions)
    repo.checkout("side", output_dir=str(tmp_path / "s"))
    repo.commit([versions[1]], "side v1")
    repo.checkout("main", output_dir=str(tmp_path / "m"))
    repo.merge("side")  # fast-forward

    out = tmp_path / "after_merge"
    repo.checkout("main", output_dir=str(out))
    assert file_sha256(str(out / CKPT)) == file_sha256(versions[1])


# ---------------------------------------------------------------------------
# Verify / tamper detection
# ---------------------------------------------------------------------------

def _all_object_paths(repo):
    for h in repo.backend.list_objects():
        yield h, repo.backend.get_path(h)


def test_verify_clean_repo(repo, tmp_path):
    versions = _make_versions(tmp_path, n=3)
    for i, v in enumerate(versions):
        repo.commit([v], f"v{i}")
    ok, commits, blobs = repo.verify()
    assert ok and commits == 3 and blobs >= 3


def test_verify_detects_bit_rot_in_every_object(repo, tmp_path):
    # Flip one byte in each stored object in turn; verify must fail every time.
    versions = _make_versions(tmp_path, n=2)
    for i, v in enumerate(versions):
        repo.commit([v], f"v{i}")

    tampered = 0
    for h, path in list(_all_object_paths(repo)):
        with open(path, "rb") as f:
            original = f.read()
        corrupted = bytearray(original)
        corrupted[len(corrupted) // 2] ^= 0xFF
        with open(path, "wb") as f:
            f.write(bytes(corrupted))
        try:
            with pytest.raises(ValueError):
                repo.verify()
            tampered += 1
        finally:
            with open(path, "wb") as f:
                f.write(original)
    assert tampered >= 4  # commits, trees, blobs all covered
    ok, _, _ = repo.verify()
    assert ok, "restoring the bytes must restore verifiability"


def test_verify_detects_missing_object(repo, tmp_path):
    versions = _make_versions(tmp_path, n=2)
    for i, v in enumerate(versions):
        repo.commit([v], f"v{i}")

    # Remove the anchor blob (the full checkpoint) - the worst-case loss.
    h0 = repo.log()[-1][0]
    tree0 = repo.store.load_tree(repo.store.load_commit(h0).tree_hash)
    blob = tree0.entries[CKPT].hash
    os.remove(repo.backend.get_path(blob))

    with pytest.raises(ValueError, match="MISSING OBJECT"):
        repo.verify()


def test_commit_refuses_delta_against_corrupt_anchor(repo, tmp_path):
    versions = _make_versions(tmp_path, n=2)
    h0 = repo.commit([versions[0]], "v0")
    tree0 = repo.store.load_tree(repo.store.load_commit(h0).tree_hash)
    anchor_path = repo.backend.get_path(tree0.entries[CKPT].hash)

    data = bytearray(open(anchor_path, "rb").read())
    data[-1] ^= 0x01
    open(anchor_path, "wb").write(bytes(data))

    # The diff must not be silently computed against corrupt bytes: the commit falls
    # back to a full blob (which is correct and self-contained).
    h1 = repo.commit([versions[1]], "v1")
    tree1 = repo.store.load_tree(repo.store.load_commit(h1).tree_hash)
    assert tree1.entries[CKPT].blob_type == "full"


def test_checkout_refuses_corrupt_diff_blob(repo, tmp_path):
    versions = _make_versions(tmp_path, n=2)
    repo.commit([versions[0]], "v0")
    h1 = repo.commit([versions[1]], "v1")
    tree1 = repo.store.load_tree(repo.store.load_commit(h1).tree_hash)
    entry = tree1.entries[CKPT]
    assert entry.blob_type == "syndiff"

    path = repo.backend.get_path(entry.hash)
    data = bytearray(open(path, "rb").read())
    data[len(data) // 2] ^= 0xFF
    open(path, "wb").write(bytes(data))

    with pytest.raises(ValueError, match="CORRUPTION"):
        repo.checkout(h1, output_dir=str(tmp_path / "x"))


# ---------------------------------------------------------------------------
# Crash safety / GC
# ---------------------------------------------------------------------------

def test_gc_sweeps_orphaned_staging_files(repo, tmp_path):
    versions = _make_versions(tmp_path, n=1)
    repo.commit([versions[0]], "v0")

    # Simulate a crash mid-write: a full-size staging file stranded in tmp/.
    stranded = os.path.join(repo.backend.tmp_dir, "tmpabc123")
    with open(stranded, "wb") as f:
        f.write(b"\x00" * 4096)

    stats = repo.gc()
    assert stats["tmp_files_removed"] >= 1
    assert not os.path.exists(stranded)
    ok, _, _ = repo.verify()
    assert ok


def test_gc_prune_removes_only_unreachable(repo, tmp_path):
    versions = _make_versions(tmp_path, n=2)
    repo.commit([versions[0]], "v0")
    repo.commit([versions[1]], "v1")

    # Plant an unreachable object.
    orphan = repo.backend.write(b"orphaned bytes that no commit references")
    assert repo.backend.exists(orphan)

    stats = repo.gc(prune_objects=True)
    assert stats["objects_removed"] == 1
    assert not repo.backend.exists(orphan)
    ok, _, _ = repo.verify()
    assert ok, "prune must never delete reachable history"


def test_gc_prune_refuses_when_graph_has_holes(repo, tmp_path):
    versions = _make_versions(tmp_path, n=2)
    h0 = repo.commit([versions[0]], "v0")
    repo.commit([versions[1]], "v1")

    # Delete a mid-history commit object: everything beneath it must be protected.
    os.remove(repo.backend.get_path(h0))
    with pytest.raises(ValueError, match="Refusing to prune"):
        repo.gc(prune_objects=True)


def test_interrupted_ref_write_is_atomic(repo, tmp_path):
    versions = _make_versions(tmp_path, n=1)
    h0 = repo.commit([versions[0]], "v0")
    # A ref is written tmpfile -> rename; simulate the "crash before rename" state:
    # the stray tmp file must not shadow or corrupt the real ref.
    stray = os.path.join(repo.refs_dir, "tmpXXXXXX")
    with open(stray, "w") as f:
        f.write("garbage-partial-write")
    assert repo.get_branch("main") == h0
    os.remove(stray)
