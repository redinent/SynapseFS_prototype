"""
FUSE virtual filesystem: POSIX correctness, mmap, concurrency, no pre-materialisation.

Real-kernel tests need /dev/fuse and fusermount; they skip cleanly elsewhere. The
VirtualFileHandle tests at the bottom exercise the same reconstruction path without a
kernel mount, so the core logic is covered even on machines without FUSE.
"""
import concurrent.futures
import hashlib
import mmap
import os
import shutil
import subprocess
import sys
import time

import pytest
import torch

from synapsefs.io.safetensors_stream import file_sha256
from synapsefs.vcs.vcs import SynapseVCS

from fixture_models import make_mlp, make_cnn, permute_mlp, permute_cnn, perturb, save_checkpoint

CKPT = "model.safetensors"

_FUSE_OK = (
    sys.platform.startswith("linux")
    and os.path.exists("/dev/fuse")
    and (shutil.which("fusermount3") or shutil.which("fusermount"))
)

requires_fuse = pytest.mark.skipif(not _FUSE_OK, reason="FUSE not available on this host")


def _build_repo(tmp_path, make=make_mlp, permute=permute_mlp, **make_kw):
    """Repo with v0 (full anchor) and v1 (syndiff); returns (vcs, v1_path, head)."""
    repo_dir = tmp_path / "repo"
    vcs = SynapseVCS.init(str(repo_dir))
    sd, cfg = make(dtype=torch.float16, seed=70, **make_kw)
    tuned, _ = permute(perturb(sd, scale=1e-3, seed=71), seed=72)

    work = tmp_path / "work"
    work.mkdir()
    v0 = save_checkpoint(sd, str(work / CKPT), cfg)
    vcs.commit([v0], "v0")
    v1 = save_checkpoint(tuned, str(work / CKPT), cfg)
    head = vcs.commit([v1], "v1")

    tree = vcs.store.load_tree(vcs.store.load_commit(head).tree_hash)
    assert tree.entries[CKPT].blob_type == "syndiff", "fixture must exercise the delta path"
    return vcs, v1, head


@pytest.fixture()
def mounted(tmp_path):
    """A mounted HEAD (syndiff reconstruction) plus the ground-truth file."""
    vcs, v1, head = _build_repo(tmp_path, depth=4, width=192)
    mnt = tmp_path / "mnt"

    from synapsefs.mount.fuse_mount import is_mounted, unmount_synapsefs
    proc = subprocess.run(
        [sys.executable, "-m", "synapsefs.vcs.synapseclient",
         "mount", "main", str(mnt)],
        cwd=str(tmp_path / "repo"), capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr

    deadline = time.time() + 15
    while not is_mounted(str(mnt)):
        if time.time() > deadline:
            pytest.fail("mount did not appear within 15s")
        time.sleep(0.1)

    try:
        yield str(mnt), v1
    finally:
        try:
            unmount_synapsefs(str(mnt))
        except RuntimeError:
            pass


@requires_fuse
class TestFuseMount:

    def test_directory_listing_and_stat(self, mounted):
        mnt, v1 = mounted
        names = os.listdir(mnt)
        assert CKPT in names
        st = os.stat(os.path.join(mnt, CKPT))
        assert st.st_size == os.path.getsize(v1), \
            "virtual file size must equal the reconstructed checkpoint size"
        vfs = os.statvfs(mnt)
        assert vfs.f_bavail == 0  # read-only: no free space to report

    def test_safetensors_load_file_unmodified(self, mounted):
        # The graded contract: an unmodified ML library must read the mount.
        mnt, v1 = mounted
        from safetensors.torch import load_file
        got = load_file(os.path.join(mnt, CKPT))
        want = load_file(v1)
        assert set(got) == set(want)
        for k in want:
            assert torch.equal(got[k].view(torch.int16) if got[k].dtype == torch.float16 else got[k],
                               want[k].view(torch.int16) if want[k].dtype == torch.float16 else want[k]), k

    def test_full_read_is_byte_identical(self, mounted):
        # Consistency requirement: mount bytes == checkout bytes == original bytes.
        mnt, v1 = mounted
        assert file_sha256(os.path.join(mnt, CKPT)) == file_sha256(v1)

    def test_mmap_reads(self, mounted):
        mnt, v1 = mounted
        with open(v1, "rb") as f:
            want = f.read()
        with open(os.path.join(mnt, CKPT), "rb") as f:
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            try:
                assert mm[:4096] == want[:4096]
                assert mm[len(want) - 100:] == want[len(want) - 100:]
                mid = len(want) // 2
                assert mm[mid:mid + 8192] == want[mid:mid + 8192]
                assert bytes(mm) == want
            finally:
                mm.close()

    def test_seek_and_partial_reads(self, mounted):
        mnt, v1 = mounted
        with open(v1, "rb") as f:
            want = f.read()
        with open(os.path.join(mnt, CKPT), "rb") as f:
            f.seek(1000)
            assert f.read(123) == want[1000:1123]
            f.seek(-50, os.SEEK_END)
            assert f.read() == want[-50:]
            f.seek(0)
            assert f.read(1) == want[:1]

    def test_write_rejected(self, mounted):
        mnt, _ = mounted
        with pytest.raises(OSError):
            open(os.path.join(mnt, CKPT), "r+b")
        with pytest.raises(OSError):
            open(os.path.join(mnt, "new_file"), "wb")
        with pytest.raises(OSError):
            os.remove(os.path.join(mnt, CKPT))

    def test_nonexistent_file_enoent(self, mounted):
        mnt, _ = mounted
        with pytest.raises(FileNotFoundError):
            os.stat(os.path.join(mnt, "no_such_file"))

    def test_concurrent_readers_are_consistent(self, mounted):
        # Many threads, random offsets, cold caches: every byte must match.
        mnt, v1 = mounted
        with open(v1, "rb") as f:
            want = f.read()
        path = os.path.join(mnt, CKPT)
        size = len(want)

        import random

        def reader(seed):
            rng = random.Random(seed)
            with open(path, "rb") as f:
                for _ in range(64):
                    off = rng.randrange(0, size)
                    n = rng.randrange(1, 65536)
                    f.seek(off)
                    got = f.read(n)
                    if got != want[off:off + n]:
                        return f"mismatch at offset {off} len {n}"
            return None

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            failures = [r for r in ex.map(reader, range(8)) if r]
        assert not failures, failures

    def test_no_prematerialisation(self, mounted, tmp_path):
        # Clause 3.e: nothing checkpoint-sized may be written on mount or read.
        mnt, v1 = mounted
        tmp_dir = str(tmp_path / "repo" / ".synapsefs" / "tmp")
        before = set(os.listdir(tmp_dir)) if os.path.isdir(tmp_dir) else set()
        file_sha256(os.path.join(mnt, CKPT))  # full sequential read
        after = set(os.listdir(tmp_dir)) if os.path.isdir(tmp_dir) else set()
        assert after <= before, "mount reads must not materialise temp files"


@requires_fuse
def test_mount_of_a_batchnorm_checkpoint(tmp_path):
    # CNN with BN running stats + int64 counters through the kernel round trip.
    vcs, v1, head = _build_repo(tmp_path, make=make_cnn, permute=permute_cnn)
    mnt = tmp_path / "mnt"

    from synapsefs.mount.fuse_mount import is_mounted, unmount_synapsefs
    proc = subprocess.run(
        [sys.executable, "-m", "synapsefs.vcs.synapseclient",
         "mount", str(head), str(mnt)],
        cwd=str(tmp_path / "repo"), capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    deadline = time.time() + 15
    while not is_mounted(str(mnt)):
        assert time.time() < deadline
        time.sleep(0.1)
    try:
        assert file_sha256(os.path.join(str(mnt), CKPT)) == file_sha256(v1)
    finally:
        unmount_synapsefs(str(mnt))


@requires_fuse
def test_unmount_cli(tmp_path):
    vcs, v1, _ = _build_repo(tmp_path, depth=3, width=64)
    mnt = tmp_path / "mnt"
    from synapsefs.mount.fuse_mount import is_mounted

    subprocess.run([sys.executable, "-m", "synapsefs.vcs.synapseclient",
                    "mount", "main", str(mnt)],
                   cwd=str(tmp_path / "repo"), capture_output=True, timeout=60)
    deadline = time.time() + 15
    while not is_mounted(str(mnt)):
        assert time.time() < deadline
        time.sleep(0.1)

    proc = subprocess.run([sys.executable, "-m", "synapsefs.vcs.synapseclient",
                           "unmount", str(mnt)],
                          cwd=str(tmp_path / "repo"), capture_output=True, text=True,
                          timeout=30)
    assert proc.returncode == 0, proc.stderr
    assert not is_mounted(str(mnt))


# ---------------------------------------------------------------------------
# Kernel-independent reconstruction-path tests (always run)
# ---------------------------------------------------------------------------

def _virtual_handle_for_head(vcs, head):
    from synapsefs.mount.fuse_mount import SynapseFuseOperations
    from synapsefs.mount.virtual_reader import VirtualFileHandle
    ops = SynapseFuseOperations(vcs, head)
    return VirtualFileHandle(ops.readers[CKPT])


def test_virtual_reader_byte_identical(tmp_path):
    vcs, v1, head = _build_repo(tmp_path, depth=4, width=128)
    fh = _virtual_handle_for_head(vcs, head)
    with open(v1, "rb") as f:
        want = f.read()
    assert fh.readall() == want


def test_virtual_reader_random_slices(tmp_path):
    import random
    vcs, v1, head = _build_repo(tmp_path, depth=4, width=128)
    fh = _virtual_handle_for_head(vcs, head)
    with open(v1, "rb") as f:
        want = f.read()
    rng = random.Random(0)
    for _ in range(300):
        off = rng.randrange(0, len(want))
        n = rng.randrange(1, 32768)
        fh.seek(off)
        assert fh.read(n) == want[off:off + n], f"offset {off} len {n}"
    # Reads past EOF return empty, exactly like a real file.
    fh.seek(len(want) + 10)
    assert fh.read(10) == b""
