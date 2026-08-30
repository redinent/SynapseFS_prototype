"""
Tests for the virtual mount's compliance with PS clause 3.e and the cross-module
consistency requirement.

Clause 3.e forbids "reconstructing and saving the entire checkpoint to the disk as a
temporary file upon mounting". These tests encode that as an executable invariant:
mounting and reading must write ZERO bytes, verified two independent ways (byte
accounting, and making the scratch directory read-only so any write fails loudly).

They also drive a REAL FUSE mount rather than calling SynapseFuseOperations
in-process. That distinction matters: the defect these tests were written for
(memoryview returned where fusepy requires bytes -> EIO on read, SIGBUS on mmap)
was invisible to in-process tests and only appeared through the kernel.
"""

import contextlib
import hashlib
import json
import os
import shutil
import stat
import struct
import subprocess
import sys
import time

import pytest
import torch

from synapsefs.vcs.vcs import SynapseVCS
from synapsefs.mount.fuse_mount import SynapseFuseOperations

# ---------------------------------------------------------------------------
# capability detection
# ---------------------------------------------------------------------------

try:
    import fuse as _fusepy  # noqa: F401
    HAVE_FUSEPY = True
except ImportError:
    HAVE_FUSEPY = False

FUSERMOUNT = shutil.which("fusermount3") or shutil.which("fusermount")
HAVE_FUSE = HAVE_FUSEPY and os.path.exists("/dev/fuse") and FUSERMOUNT is not None

needs_fuse = pytest.mark.skipif(
    not HAVE_FUSE, reason="requires fusepy, /dev/fuse and fusermount(3)")


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def write_safetensors(tensors, path):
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


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def mlp(seed, hidden=512):
    g = torch.Generator().manual_seed(seed)
    return {
        "layers.0.weight": (torch.randn(hidden, 256, generator=g) * 0.05).half(),
        "layers.0.bias": torch.zeros(hidden).half(),
        "layers.2.weight": (torch.randn(128, hidden, generator=g) * 0.05).half(),
        "layers.2.bias": torch.zeros(128).half(),
    }


def drift(tensors, seed, std=1e-4):
    g = torch.Generator().manual_seed(seed)
    return {k: (v.float() + torch.randn(v.shape, generator=g) * std).half()
            for k, v in tensors.items()}


def permute_hidden(tensors, seed):
    """Function-preserving permutation of the hidden layer (non-identity)."""
    g = torch.Generator().manual_seed(seed)
    hidden = tensors["layers.0.weight"].shape[0]
    p = torch.randperm(hidden, generator=g)
    out = {k: v.clone() for k, v in tensors.items()}
    out["layers.0.weight"] = out["layers.0.weight"][p]
    out["layers.0.bias"] = out["layers.0.bias"][p]
    out["layers.2.weight"] = out["layers.2.weight"][:, p]
    return out


def tmp_dir_bytes(repo):
    d = os.path.join(repo, ".synapsefs", "tmp")
    if not os.path.isdir(d):
        return 0
    return sum(os.path.getsize(os.path.join(d, f)) for f in os.listdir(d))


def read_all_via_ops(ops, name, size, chunk=65536):
    buf = bytearray()
    off = 0
    while off < size:
        piece = ops.read(f"/{name}", min(chunk, size - off), off, 0)
        if not piece:
            break
        buf.extend(piece)
        off += len(piece)
    return bytes(buf)


@pytest.fixture
def history(tmp_path):
    """A repo with v0 (full blob) and v1 (syndiff). Returns a small record object."""
    repo = str(tmp_path / "repo")
    os.makedirs(repo)
    vcs = SynapseVCS.init(repo)
    path = os.path.join(repo, "model.safetensors")

    base = mlp(0)
    write_safetensors(base, path)
    sha0 = sha256_file(path)
    c0 = vcs.commit([path], "v0")

    write_safetensors(drift(base, 11), path)
    sha1 = sha256_file(path)
    c1 = vcs.commit([path], "v1")

    tree = vcs.store.load_tree(vcs.store.load_commit(c1).tree_hash)
    assert tree.entries["model.safetensors"].blob_type == "syndiff", \
        "fixture must exercise the delta path"

    return dict(repo=repo, vcs=vcs, c0=c0, c1=c1, sha0=sha0, sha1=sha1,
                size=os.path.getsize(path), name="model.safetensors")


@contextlib.contextmanager
def real_fuse_mount(repo, target, mountpoint, timeout=40):
    """Mount via a real FUSE daemon subprocess; always unmount."""
    os.makedirs(mountpoint, exist_ok=True)
    code = ("import sys;"
            "from synapsefs.mount.fuse_mount import mount_synapsefs;"
            "mount_synapsefs(sys.argv[1], sys.argv[2], sys.argv[3], foreground=True)")
    proc = subprocess.Popen(
        [sys.executable, "-c", code, repo, target, mountpoint],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        deadline = time.time() + timeout
        ready = False
        while time.time() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"mount daemon exited early:\n{proc.stdout.read()}")
            try:
                if os.path.ismount(mountpoint) and os.listdir(mountpoint):
                    ready = True
                    break
            except OSError:
                pass
            time.sleep(0.2)
        if not ready:
            raise RuntimeError("mount did not become ready within timeout")
        yield mountpoint
    finally:
        subprocess.run([FUSERMOUNT, "-u", mountpoint], capture_output=True)
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


# ===========================================================================
# clause 3.e -- no pre-materialization
# ===========================================================================

def test_mounting_a_delta_writes_nothing_to_disk(history):
    """The core clause 3.e invariant, asserted by byte accounting."""
    repo, vcs = history["repo"], history["vcs"]
    assert tmp_dir_bytes(repo) == 0

    ops = SynapseFuseOperations(vcs, history["c1"])
    after_mount = tmp_dir_bytes(repo)
    assert after_mount == 0, (
        f"constructing the mount wrote {after_mount} bytes to .synapsefs/tmp/ "
        f"({after_mount / history['size'] * 100:.1f}% of the checkpoint) before any read")

    data = read_all_via_ops(ops, history["name"], history["size"])
    assert hashlib.sha256(data).hexdigest() == history["sha1"]
    assert tmp_dir_bytes(repo) == 0, "reading through the mount wrote to disk"


def test_mount_works_with_a_read_only_scratch_directory(history):
    """
    Independent proof that nothing is written: make .synapsefs/tmp/ unwritable.
    Any attempt to materialise a base checkpoint there raises instead of silently
    succeeding, so this fails loudly if the pre-materialization path returns.
    """
    repo, vcs = history["repo"], history["vcs"]
    scratch = os.path.join(repo, ".synapsefs", "tmp")
    os.makedirs(scratch, exist_ok=True)
    original_mode = stat.S_IMODE(os.stat(scratch).st_mode)
    os.chmod(scratch, 0o500)                      # r-x: readable, NOT writable
    try:
        ops = SynapseFuseOperations(vcs, history["c1"])
        data = read_all_via_ops(ops, history["name"], history["size"])
        assert hashlib.sha256(data).hexdigest() == history["sha1"]
    finally:
        os.chmod(scratch, original_mode)


def test_mount_reads_the_base_from_the_object_store(history):
    """The base must be resolved to a content-addressed object, not a scratch copy."""
    vcs = history["vcs"]
    ops = SynapseFuseOperations(vcs, history["c1"])
    resolved = os.path.realpath(ops._resolve_base_path(history["c0"], history["name"]))
    assert resolved.startswith(os.path.realpath(vcs.backend.objects_dir))
    assert not resolved.startswith(os.path.realpath(vcs.backend.tmp_dir))
    # and that object is byte-identical to the original checkpoint
    assert sha256_file(resolved) == history["sha0"]


def test_deep_history_still_writes_nothing(tmp_path):
    """Anchoring keeps depth at 1, so even a long history mounts without writes."""
    repo = str(tmp_path / "repo")
    os.makedirs(repo)
    vcs = SynapseVCS.init(repo)
    path = os.path.join(repo, "model.safetensors")
    current = mlp(0)
    write_safetensors(current, path)
    commits = [vcs.commit([path], "v0")]
    for i in range(1, 7):
        current = drift(current, 300 + i)
        write_safetensors(current, path)
        commits.append(vcs.commit([path], f"v{i}"))
    expected = sha256_file(path)
    size = os.path.getsize(path)

    assert tmp_dir_bytes(repo) == 0
    ops = SynapseFuseOperations(vcs, commits[-1])
    assert tmp_dir_bytes(repo) == 0, "mounting the tip of a 7-commit history wrote to disk"
    data = read_all_via_ops(ops, "model.safetensors", size)
    assert hashlib.sha256(data).hexdigest() == expected
    assert tmp_dir_bytes(repo) == 0


# ===========================================================================
# consistency: mount == checkout == original
# ===========================================================================

@pytest.mark.parametrize("which", ["c0", "c1"])
def test_mount_matches_checkout_and_original(history, tmp_path, which):
    vcs = history["vcs"]
    commit = history[which]
    expected = history["sha0" if which == "c0" else "sha1"]

    out = str(tmp_path / f"co_{which}")
    vcs.checkout(commit, output_dir=out)
    checkout_sha = sha256_file(os.path.join(out, history["name"]))

    ops = SynapseFuseOperations(vcs, commit)
    size = ops.getattr("/" + history["name"])["st_size"]
    mount_sha = hashlib.sha256(read_all_via_ops(ops, history["name"], size)).hexdigest()

    assert checkout_sha == expected, "checkout diverged from the original"
    assert mount_sha == expected, "mount diverged from the original"
    assert mount_sha == checkout_sha


def test_mount_reconstructs_a_permuted_revision(tmp_path):
    """
    The case the original mount tests never covered: a non-identity permutation with
    a non-zero residual, so the inverse-permutation path is actually exercised.
    (Those tests diffed a file against itself, where perms are identity and the
    residual is all zeros.)
    """
    repo = str(tmp_path / "repo")
    os.makedirs(repo)
    vcs = SynapseVCS.init(repo)
    path = os.path.join(repo, "model.safetensors")

    base = mlp(0)
    write_safetensors(base, path)
    c0 = vcs.commit([path], "v0")

    target = permute_hidden(drift(base, 42), 7)
    write_safetensors(target, path)
    expected = sha256_file(path)
    size = os.path.getsize(path)
    c1 = vcs.commit([path], "v1 permuted + fine-tuned")

    entry = vcs.store.load_tree(vcs.store.load_commit(c1).tree_hash).entries["model.safetensors"]
    assert entry.blob_type == "syndiff", "permuted revision should still delta-compress"

    # the recovered permutation must be non-trivial for this test to mean anything
    container = json.loads(
        vcs.backend.read(entry.hash)[16:16 + struct.unpack(
            "<Q", vcs.backend.read(entry.hash)[8:16])[0]].decode("utf-8"))
    perms = container.get("permutations", {})
    assert any(p != sorted(p) for p in perms.values()), \
        "expected at least one non-identity permutation in the artifact"

    ops = SynapseFuseOperations(vcs, c1)
    got = hashlib.sha256(read_all_via_ops(ops, "model.safetensors", size)).hexdigest()
    assert got == expected, "mount mis-reconstructed a permuted revision"
    assert tmp_dir_bytes(repo) == 0


def test_mount_handles_full_and_delta_files_together(tmp_path):
    repo = str(tmp_path / "repo")
    os.makedirs(repo)
    vcs = SynapseVCS.init(repo)
    a = os.path.join(repo, "a.safetensors")
    b = os.path.join(repo, "b.safetensors")
    write_safetensors(mlp(0), a)
    vcs.commit([a], "add a")
    write_safetensors(drift(mlp(0), 5), a)
    write_safetensors(mlp(3), b)                     # brand new file -> full blob
    c = vcs.commit([a, b], "delta a, add b")
    sha_a, sha_b = sha256_file(a), sha256_file(b)

    tree = vcs.store.load_tree(vcs.store.load_commit(c).tree_hash)
    assert tree.entries["a.safetensors"].blob_type == "syndiff"
    assert tree.entries["b.safetensors"].blob_type == "full"

    ops = SynapseFuseOperations(vcs, c)
    for name, expected in (("a.safetensors", sha_a), ("b.safetensors", sha_b)):
        size = ops.getattr("/" + name)["st_size"]
        got = hashlib.sha256(read_all_via_ops(ops, name, size)).hexdigest()
        assert got == expected, f"{name} mis-reconstructed"
    assert tmp_dir_bytes(repo) == 0


# ===========================================================================
# real FUSE mount (through the kernel)
# ===========================================================================

@needs_fuse
@pytest.mark.parametrize("which", ["c0", "c1"])
def test_real_fuse_sequential_read_is_byte_exact(history, tmp_path, which):
    expected = history["sha0" if which == "c0" else "sha1"]
    mp = str(tmp_path / f"mnt_{which}")
    with real_fuse_mount(history["repo"], history[which], mp):
        target = os.path.join(mp, history["name"])
        assert os.path.getsize(target) == history["size"]
        assert sha256_file(target) == expected


@needs_fuse
def test_real_fuse_supports_safetensors_and_mmap(history, tmp_path):
    """`safetensors.torch.load_file` and mmap previously SIGBUS'd through the mount."""
    mp = str(tmp_path / "mnt_lib")
    with real_fuse_mount(history["repo"], history["c1"], mp):
        target = os.path.join(mp, history["name"])
        probe = (
            "import mmap, sys, hashlib\n"
            "from safetensors.torch import load_file\n"
            "d = load_file(sys.argv[1])\n"
            "assert len(d) == 4, d.keys()\n"
            "f = open(sys.argv[1], 'rb')\n"
            "m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)\n"
            "h = hashlib.sha256(m[:]).hexdigest()\n"
            "m.close(); f.close()\n"
            "print(h)\n")
        r = subprocess.run([sys.executable, "-c", probe, target],
                           capture_output=True, text=True, timeout=180)
        assert r.returncode == 0, f"stdout={r.stdout!r} stderr={r.stderr!r}"
        assert r.stdout.strip() == history["sha1"]


@needs_fuse
def test_real_fuse_random_access(history, tmp_path):
    """lseek + partial reads, including a read that straddles a tensor boundary."""
    mp = str(tmp_path / "mnt_seek")
    with real_fuse_mount(history["repo"], history["c1"], mp):
        target = os.path.join(mp, history["name"])
        with open(target, "rb") as f:
            whole = f.read()
        assert hashlib.sha256(whole).hexdigest() == history["sha1"]
        size = history["size"]
        with open(target, "rb") as f:
            for offset in (0, 1, 4096, size // 3, size // 2, size - 4096):
                f.seek(offset)
                n = min(4096, size - offset)
                got = f.read(n)
                assert got == whole[offset:offset + n], f"mismatch at offset {offset}"
            f.seek(0, os.SEEK_END)
            assert f.tell() == size
            assert f.read(16) == b"", "read past EOF should return empty"


@needs_fuse
def test_real_fuse_concurrent_readers_all_correct(history, tmp_path):
    """Clause 3.f: concurrent readers on a cold cache must all get correct data."""
    mp = str(tmp_path / "mnt_conc")
    n_readers = 8
    with real_fuse_mount(history["repo"], history["c1"], mp):
        target = os.path.join(mp, history["name"])
        probe = ("import hashlib, sys\n"
                 "print(hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest())\n")
        procs = [subprocess.Popen([sys.executable, "-c", probe, target],
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                  text=True) for _ in range(n_readers)]
        results = []
        for p in procs:
            out, err = p.communicate(timeout=240)
            assert p.returncode == 0, f"reader failed: {err}"
            results.append(out.strip())
        assert results == [history["sha1"]] * n_readers, \
            f"concurrent readers disagreed: {set(results)}"
    assert tmp_dir_bytes(history["repo"]) == 0


@needs_fuse
def test_real_fuse_metadata_operations(history, tmp_path):
    mp = str(tmp_path / "mnt_meta")
    with real_fuse_mount(history["repo"], history["c1"], mp):
        assert history["name"] in os.listdir(mp)
        st = os.stat(os.path.join(mp, history["name"]))
        assert st.st_size == history["size"]
        assert stat.S_ISREG(st.st_mode)
        assert not (st.st_mode & stat.S_IWUSR), "mount must be read-only"
        assert stat.S_ISDIR(os.stat(mp).st_mode)
        with pytest.raises(OSError):
            open(os.path.join(mp, "does_not_exist.safetensors"), "rb")
