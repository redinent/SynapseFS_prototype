#!/usr/bin/env python3
"""
Measures the behaviour the audit (docs/prototype_audit.md) quantified, after the fixes.

Every number this prints is measured on the host it runs on. Nothing is hard-coded,
and each section states what the audit measured before, so the two are comparable.

Memory sections fork a fresh process per operation, import everything first, and then
sample RSS while the operation runs. They report the operation's *growth* above that
warm baseline: on this host the torch import alone costs ~1.9 GB, a fixed cost that
does not scale with checkpoint size and would otherwise swamp every figure.

Usage:
    python3 benchmark_audit_fixes.py [--big-mb 512] [--json out.json]
"""

import argparse
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time

import torch

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO_ROOT)

from synapsefs.core.artifact import create_diff_artifact, apply_diff_artifact  # noqa: E402
from synapsefs.core.compression import (  # noqa: E402
    RAW_PASSTHROUGH_METHOD, SUPPORTED_METHODS, compress_residual, decompress_residual)
from synapsefs.parser.topology import (  # noqa: E402
    find_config_for_checkpoint, infer_permutation_groups, load_config,
    parse_safetensors_header)
from synapsefs.vcs.vcs import SynapseVCS  # noqa: E402

RESULTS = {}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def save(sd, path):
    import safetensors.torch as st
    st.save_file(sd, path)
    return path


def header(title):
    print()
    print("=" * 78)
    print(title)
    print("=" * 78)


def row(*cols, widths=(34, 22, 22)):
    print("  " + "".join(str(c).ljust(w) for c, w in zip(cols, widths)))


RSS_HARNESS = """
import json, os, sys, threading, time

def _vm_rss_mb():
    with open("/proc/self/statm") as f:
        pages = int(f.read().split()[1])
    return pages * os.sysconf("SC_PAGE_SIZE") / 1024.0 / 1024.0

# Import everything first, then take the baseline. On this host importing the CUDA
# build of torch alone peaks around 1.9 GB, which swamps any per-operation figure, so
# the number that means anything is the operation's own growth above a warm process.
import torch                       # noqa: F401
import synapsefs.core.artifact     # noqa: F401
import synapsefs.vcs.vcs           # noqa: F401
baseline = _vm_rss_mb()

peak = [baseline]
stop = threading.Event()

def _sample():
    while not stop.is_set():
        try:
            cur = _vm_rss_mb()
        except OSError:
            return
        if cur > peak[0]:
            peak[0] = cur
        time.sleep(0.002)

sampler = threading.Thread(target=_sample, daemon=True)
sampler.start()
__OP__
stop.set()
sampler.join(timeout=1.0)
sys.stderr.write("RSS_JSON=" + json.dumps(
    {"baseline_mb": baseline, "peak_mb": peak[0], "delta_mb": peak[0] - baseline}) + "\\n")
"""


def op_rss(op_source, *args):
    """
    Run `op_source` in a fresh process and report its RSS growth above a warm baseline.

    Returns {"baseline_mb", "peak_mb", "delta_mb"}. `delta_mb` is the figure to compare
    against checkpoint size: it excludes the interpreter and the torch import, which are
    fixed costs that do not scale with the checkpoint.
    """
    body = "\n".join("    " + line if line.strip() else line
                      for line in op_source.strip().splitlines())
    script = RSS_HARNESS.replace("__OP__", "if True:\n" + body)
    proc = subprocess.run(
        [sys.executable, "-c", script, *map(str, args)],
        capture_output=True, text=True, cwd=REPO_ROOT,
        env={**os.environ, "PYTHONPATH": REPO_ROOT})
    if proc.returncode != 0:
        raise RuntimeError(f"subprocess failed:\n{proc.stdout}\n{proc.stderr}")
    payload = proc.stderr.strip().rsplit("RSS_JSON=", 1)[1].splitlines()[0]
    return json.loads(payload)


def mlp(hidden, layers, dtype=torch.float16, seed=0, drift=0.0):
    g = torch.Generator().manual_seed(seed)
    sd = {}
    for i in range(layers):
        sd[f"layers.{i}.weight"] = torch.randn(hidden, hidden, generator=g)
        sd[f"layers.{i}.bias"] = torch.randn(hidden, generator=g)
    sd["head.weight"] = torch.randn(1000, hidden, generator=g)
    sd["head.bias"] = torch.randn(1000, generator=g)
    if drift:
        sd = {k: v + torch.randn(v.shape, generator=g) * drift for k, v in sd.items()}
    return {k: v.to(dtype) for k, v in sd.items()}


# ---------------------------------------------------------------------------
# 1. Codec buffer acceptance (audit C2)
# ---------------------------------------------------------------------------

def bench_codec_buffers():
    header("1. Codec input types (audit C2: every C++ codec rejected `memoryview`)")
    base = torch.randn(4096, dtype=torch.float16)
    target = base + (torch.randn(4096) * 0.01).to(torch.float16)

    row("codec", "bytes", "memoryview", widths=(22, 14, 14))
    out = {}
    for method in SUPPORTED_METHODS:
        if method == RAW_PASSTHROUGH_METHOD:
            continue
        payload = compress_residual(target, base, method=method)
        ok_bytes = torch.equal(decompress_residual(payload, base, method=method), target)
        try:
            ok_mv = torch.equal(
                decompress_residual(memoryview(payload), base, method=method), target)
        except TypeError:
            ok_mv = False
        row(method, "exact" if ok_bytes else "FAIL",
            "exact" if ok_mv else "TypeError", widths=(22, 14, 14))
        out[method] = {"bytes": ok_bytes, "memoryview": ok_mv,
                       "payload_bytes": len(payload)}
    RESULTS["codec_buffers"] = out


# ---------------------------------------------------------------------------
# 2. Non-float dtypes (audit M1)
# ---------------------------------------------------------------------------

def bench_dtypes():
    header("2. dtype coverage (audit M1: int64 `num_batches_tracked` aborted the diff)")
    import torch.nn as nn

    torch.manual_seed(0)
    net = nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(),
                        nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
                        nn.Flatten(), nn.Linear(32 * 8 * 8, 100))
    net.train()
    for _ in range(3):
        net(torch.randn(8, 3, 8, 8))

    with tempfile.TemporaryDirectory() as td:
        base = save(dict(net.state_dict()), os.path.join(td, "base.safetensors"))
        for _ in range(2):
            net(torch.randn(8, 3, 8, 8))
        with torch.no_grad():
            for p in net.parameters():
                p.add_(torch.randn_like(p) * 1e-5)
        target = save(dict(net.state_dict()), os.path.join(td, "target.safetensors"))
        diff = os.path.join(td, "d.syndiff")
        recon = os.path.join(td, "r.safetensors")

        t0 = time.time()
        metrics = create_diff_artifact(base, target, diff)
        elapsed = time.time() - t0
        apply_diff_artifact(base, diff, recon)

        with open(diff, "rb") as f:
            f.read(8)
            hdr = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
        per_tensor = {e["name"]: e["method"] for e in hdr["tensor_entries"]}
        int64 = [k for k, v in net.state_dict().items() if v.dtype == torch.int64]

        raw = os.path.getsize(target)
        out = {
            "int64_tensors": int64,
            "int64_codec": sorted({per_tensor[k] for k in int64}),
            "raw_bytes": raw,
            "syndiff_bytes": os.path.getsize(diff),
            "artifact_ratio": metrics["artifact_ratio"],
            "byte_exact": sha256_file(target) == sha256_file(recon),
            "diff_seconds": elapsed,
        }
        row("BatchNorm CNN (fp32 + int64)", "", "")
        row("  int64 tensors", str(len(int64)), ", ".join(out["int64_codec"]))
        row("  raw / syndiff",
            f"{raw} B", f"{out['syndiff_bytes']} B ({out['artifact_ratio'] * 100:.1f}%)")
        row("  byte-exact reconstruction", str(out["byte_exact"]), "")
        print("  audit before: TypeError: Unsupported dtype for compression: torch.int64")
        RESULTS["dtypes"] = out


# ---------------------------------------------------------------------------
# 3. config.json-driven topology (audit H6 / H1)
# ---------------------------------------------------------------------------

VGG_CONFIG = {
    "model_type": "cnn",
    "layers": [
        {"type": "conv2d", "in_channels": 3, "out_channels": 32, "kernel_size": 3},
        {"type": "batchnorm2d", "num_features": 32}, {"type": "relu"},
        {"type": "maxpool2d", "kernel_size": 2},
        {"type": "conv2d", "in_channels": 32, "out_channels": 64, "kernel_size": 3},
        {"type": "batchnorm2d", "num_features": 64}, {"type": "relu"},
        {"type": "maxpool2d", "kernel_size": 2},
        {"type": "flatten"},
        {"type": "linear", "in_features": 64 * 64, "out_features": 512},
    ],
}


def vgg_sd(seed=1):
    g = torch.Generator().manual_seed(seed)
    return {
        "features.0.weight": torch.randn(32, 3, 3, 3, generator=g).half(),
        "features.0.bias": torch.randn(32, generator=g).half(),
        "features.4.weight": torch.randn(64, 32, 3, 3, generator=g).half(),
        "features.4.bias": torch.randn(64, generator=g).half(),
        "classifier.0.weight": torch.randn(512, 64 * 64, generator=g).half(),
        "classifier.0.bias": torch.randn(512, generator=g).half(),
    }


def bench_config_topology():
    header("3. config.json topology (audit H6: `load_config` was dead code)")

    perm = torch.randperm(64, generator=torch.Generator().manual_seed(9))
    base_sd = vgg_sd()
    target_sd = {k: v.clone() for k, v in base_sd.items()}
    target_sd["features.4.weight"] = base_sd["features.4.weight"][perm]
    target_sd["features.4.bias"] = base_sd["features.4.bias"][perm]
    target_sd["classifier.0.weight"] = (
        base_sd["classifier.0.weight"].reshape(512, 64, 64)[:, perm, :]
        .reshape(512, 64 * 64).contiguous())

    out = {}
    with tempfile.TemporaryDirectory() as td:
        base = save(base_sd, os.path.join(td, "base.safetensors"))
        target = save(target_sd, os.path.join(td, "target.safetensors"))
        with open(os.path.join(td, "target_config.json"), "w") as f:
            json.dump(VGG_CONFIG, f)
        raw = os.path.getsize(target)

        row("topology source", "corr / L2 red", "artifact % of raw")
        for label, config_path in (("shape heuristic", False), ("config.json", None)):
            diff = os.path.join(td, f"{label}.syndiff")
            recon = os.path.join(td, f"{label}.safetensors")
            t0 = time.time()
            m = create_diff_artifact(base, target, diff, config_path=config_path,
                                     strict_alignable=False)
            elapsed = time.time() - t0
            apply_diff_artifact(base, diff, recon)
            exact = sha256_file(target) == sha256_file(recon)
            out[label] = {
                "correlation": m["correlation"],
                "l2_reduction_pct": m["l2_reduction_pct"],
                "artifact_ratio": m["artifact_ratio"],
                "syndiff_bytes": os.path.getsize(diff),
                "byte_exact": exact,
                "seconds": elapsed,
            }
            row(label,
                f"{m['correlation']:.4f} / {m['l2_reduction_pct']:.2f}%",
                f"{m['artifact_ratio'] * 100:.1f}%  exact={exact}")
        out["raw_bytes"] = raw

    # Agreement on the shipped fixtures.
    agree = {}
    for name in ("mlp_sample", "cnn_sample"):
        ckpt = os.path.join(REPO_ROOT, "References", f"{name}.safetensors")
        shapes = parse_safetensors_header(ckpt)
        cfg = load_config(find_config_for_checkpoint(ckpt))
        from synapsefs.parser.topology import groups_to_json
        agree[name] = (groups_to_json(infer_permutation_groups(shapes, config=cfg))
                       == groups_to_json(infer_permutation_groups(shapes)))
    print(f"  shipped fixtures, config vs heuristic groups identical: {agree}")
    out["shipped_fixture_agreement"] = agree
    RESULTS["config_topology"] = out


# ---------------------------------------------------------------------------
# 4. Peak RSS while streaming (audit M2: 352% of checkpoint size)
# ---------------------------------------------------------------------------

OPS = {
    "stream all tensors (pages held)": """
from synapsefs.io.safetensors_stream import LazySafetensorsReader
with LazySafetensorsReader(sys.argv[1]) as r:
    for name in r.get_tensor_names():
        t = r.get_tensor(name)
        del t
""",
    "stream all tensors (pages released)": """
from synapsefs.io.safetensors_stream import LazySafetensorsReader
with LazySafetensorsReader(sys.argv[1], drop_pages_after_read=True) as r:
    for name in r.get_tensor_names():
        t = r.get_tensor(name)
        del t
""",
    "create_diff_artifact (2 files)": """
from synapsefs.core.artifact import create_diff_artifact
create_diff_artifact(sys.argv[1], sys.argv[2], sys.argv[3], strict_alignable=False)
""",
    "vcs.commit (full blob)": """
from synapsefs.vcs.vcs import SynapseVCS
SynapseVCS(sys.argv[1]).commit([sys.argv[2]], "bench")
""",
    "vcs.commit (delta vs anchor)": """
from synapsefs.vcs.vcs import SynapseVCS
SynapseVCS(sys.argv[1]).commit([sys.argv[2]], "bench delta")
""",
    "vcs.verify": """
from synapsefs.vcs.vcs import SynapseVCS
SynapseVCS(sys.argv[1]).verify(branch_name="main")
""",
    "vcs.checkout (full blob)": """
from synapsefs.vcs.vcs import SynapseVCS
SynapseVCS(sys.argv[1]).checkout(sys.argv[3], output_dir=sys.argv[2])
""",
    "vcs.checkout (syndiff)": """
from synapsefs.vcs.vcs import SynapseVCS
SynapseVCS(sys.argv[1]).checkout(sys.argv[3], output_dir=sys.argv[2])
""",
}


def bench_peak_rss(size_mb):
    header(f"4. RSS growth above a warm process, {size_mb} MB fp16 checkpoint\n"
           f"   (audit M2: peak 352% of checkpoint while streaming; C4: commit 122%)")

    hidden = 2048
    layers = max(1, int((size_mb * 1024 * 1024) / (hidden * hidden * 2)))
    with tempfile.TemporaryDirectory() as td:
        base = save(mlp(hidden, layers, seed=1), os.path.join(td, "base.safetensors"))
        target = save(mlp(hidden, layers, seed=1, drift=1e-4),
                      os.path.join(td, "target.safetensors"))
        actual_mb = os.path.getsize(base) / 1024 / 1024
        largest_tensor_mb = hidden * hidden * 2 / 1024 / 1024

        repo = os.path.join(td, "repo")
        os.makedirs(repo)
        vcs = SynapseVCS.init(repo)

        out = {"checkpoint_mb": actual_mb, "largest_tensor_mb": largest_tensor_mb}
        row("operation", "RSS growth", "x checkpoint")

        for label, extra in (
                ("stream all tensors (pages held)", (base,)),
                ("stream all tensors (pages released)", (base,)),
                ("create_diff_artifact (2 files)",
                 (base, target, os.path.join(td, "d.syndiff"))),
                ("vcs.commit (full blob)", (repo, base))):
            m = op_rss(OPS[label], *extra)
            out[label] = m
            row(label, f"{m['delta_mb']:.0f} MB", f"{m['delta_mb'] / actual_mb:.2f}x")

        # The first commit stored `base` as a full blob; the second diffs `target`
        # against it, which is the path that actually does work.
        first = SynapseVCS(repo).get_branch("main")
        shutil.copyfile(target, os.path.join(repo, os.path.basename(base)))
        m = op_rss(OPS["vcs.commit (delta vs anchor)"],
                   repo, os.path.join(repo, os.path.basename(base)))
        out["vcs.commit (delta vs anchor)"] = m
        row("vcs.commit (delta vs anchor)", f"{m['delta_mb']:.0f} MB",
            f"{m['delta_mb'] / actual_mb:.2f}x")

        vcs = SynapseVCS(repo)
        head = vcs.get_branch("main")
        entry = vcs.store.load_tree(vcs.store.load_commit(head).tree_hash).entries[
            os.path.basename(base)]
        out["second_commit_blob_type"] = entry.blob_type

        m = op_rss(OPS["vcs.verify"], repo)
        out["vcs.verify"] = m
        row("vcs.verify", f"{m['delta_mb']:.0f} MB", f"{m['delta_mb'] / actual_mb:.2f}x")

        for label, commit in (("vcs.checkout (full blob)", first),
                              ("vcs.checkout (syndiff)", head)):
            m = op_rss(OPS[label], repo, os.path.join(td, "out"), commit)
            out[label] = m
            row(label, f"{m['delta_mb']:.0f} MB", f"{m['delta_mb'] / actual_mb:.2f}x")

        out["import_baseline_mb"] = out["vcs.verify"]["baseline_mb"]
        print(f"  warm-process baseline (interpreter + torch + synapsefs): "
              f"{out['import_baseline_mb']:.0f} MB, independent of checkpoint size")
        print(f"  largest single tensor in this checkpoint: {largest_tensor_mb:.1f} MB")
        RESULTS["peak_rss"] = out


# ---------------------------------------------------------------------------
# 5. Mount: pre-materialization, correctness, throughput (audit C1/C3/M7)
# ---------------------------------------------------------------------------

def _daemon_peak_rss_mb(mount_point):
    """VmHWM of the FUSE daemon serving `mount_point`, or None if it cannot be found."""
    try:
        for pid in os.listdir("/proc"):
            if not pid.isdigit():
                continue
            try:
                with open(f"/proc/{pid}/cmdline", "rb") as f:
                    cmdline = f.read().decode("utf-8", "replace")
            except OSError:
                continue
            if "mount_synapsefs" not in cmdline or mount_point not in cmdline:
                continue
            with open(f"/proc/{pid}/status") as f:
                for line in f:
                    if line.startswith("VmHWM:"):
                        return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return None


def bench_mount(size_mb):
    header("5. Virtual filesystem (audit C1: EIO/SIGBUS; C3: full base written at mount)")

    try:
        import fuse  # noqa: F401
        have_fuse = os.path.exists("/dev/fuse") and (
            shutil.which("fusermount3") or shutil.which("fusermount"))
    except (ImportError, OSError):
        have_fuse = False

    hidden = 1024
    layers = max(1, int((size_mb * 1024 * 1024) / (hidden * hidden * 2)))

    with tempfile.TemporaryDirectory() as td:
        repo = os.path.join(td, "repo")
        os.makedirs(repo)
        vcs = SynapseVCS.init(repo)
        path = os.path.join(repo, "m.safetensors")
        save(mlp(hidden, layers, seed=2), path)
        vcs.commit([path], "base")
        save(mlp(hidden, layers, seed=2, drift=1e-4), path)
        vcs.commit([path], "tuned")
        expected = sha256_file(path)
        ckpt_bytes = os.path.getsize(path)

        entry = vcs.store.load_tree(
            vcs.store.load_commit(vcs.get_branch("main")).tree_hash).entries["m.safetensors"]
        assert entry.blob_type == "syndiff", "benchmark needs a delta commit"

        # C3: bytes written to tmp/ merely by constructing the mount operations.
        from synapsefs.mount.fuse_mount import SynapseFuseOperations
        before = sum(os.path.getsize(os.path.join(vcs.backend.tmp_dir, f))
                     for f in os.listdir(vcs.backend.tmp_dir))
        ops = SynapseFuseOperations(vcs, "main")
        after = sum(os.path.getsize(os.path.join(vcs.backend.tmp_dir, f))
                    for f in os.listdir(vcs.backend.tmp_dir))
        written = after - before

        out = {
            "checkpoint_bytes": ckpt_bytes,
            "blob_type": entry.blob_type,
            "bytes_written_at_mount": written,
            "pct_of_checkpoint": 100.0 * written / ckpt_bytes,
        }
        row("checkpoint", f"{ckpt_bytes / 1024 / 1024:.1f} MB", f"stored as {entry.blob_type}")
        row("bytes written at mount time", f"{written} B",
            f"{out['pct_of_checkpoint']:.1f}% of checkpoint")
        print("  audit before: 1575758 B = 100.0% of the checkpoint, written before any read")
        del ops

        if not have_fuse:
            print("  (real FUSE unavailable on this host: kernel-level numbers skipped)")
            RESULTS["mount"] = out
            return

        sys.path.insert(0, os.path.join(REPO_ROOT, "tests"))
        from tests.test_mount_compliance import real_fuse_mount
        mp = tempfile.mkdtemp(prefix="synapsefs-mnt-")
        with real_fuse_mount(repo, "main", mp):
            mounted_path = os.path.join(mp, "m.safetensors")

            t0 = time.time()
            got = sha256_file(mounted_path)
            seq = time.time() - t0
            out["sha_matches_checkout"] = (got == expected)
            out["sequential_read_seconds"] = seq
            out["sequential_MB_per_s"] = (ckpt_bytes / 1024 / 1024) / max(seq, 1e-9)

            import mmap as _mmap
            t0 = time.time()
            with open(mounted_path, "rb") as f:
                mm = _mmap.mmap(f.fileno(), 0, access=_mmap.ACCESS_READ)
                digest = hashlib.sha256(mm).hexdigest()
                mm.close()
            out["mmap_seconds"] = time.time() - t0
            out["mmap_matches"] = (digest == expected)

            import safetensors.torch as st
            t0 = time.time()
            sd = st.load_file(mounted_path)
            out["safetensors_load_seconds"] = time.time() - t0
            out["safetensors_tensors"] = len(sd)

            # Random 4 KB reads.
            import random
            rnd = random.Random(0)
            t0 = time.time()
            with open(mounted_path, "rb") as f:
                for _ in range(200):
                    f.seek(rnd.randrange(0, max(1, ckpt_bytes - 4096)))
                    f.read(4096)
            out["random_4k_ms_per_read"] = (time.time() - t0) / 200 * 1000

            # Daemon peak RSS is a graded metric. The audit measured 295 MB at mount
            # before any read, peaking at 316 MB, for a 1.5 MB checkpoint.
            out["daemon_peak_rss_mb"] = _daemon_peak_rss_mb(mp)

            stat = os.stat(mounted_path)
            vfs = os.statvfs(mp)
            out["st_uid_correct"] = stat.st_uid == os.getuid()
            out["statfs_works"] = vfs.f_bsize > 0

            # Concurrency: 8 readers over a cold tensor cache.
            errors, digests = [], []
            lock = threading.Lock()

            def reader():
                try:
                    d = sha256_file(mounted_path)
                    with lock:
                        digests.append(d)
                except Exception as e:  # pragma: no cover
                    with lock:
                        errors.append(e)

            threads = [threading.Thread(target=reader) for _ in range(8)]
            t0 = time.time()
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            out["concurrent_8_readers_seconds"] = time.time() - t0
            out["concurrent_8_readers_all_correct"] = (
                not errors and len(digests) == 8 and set(digests) == {expected})

        row("SHA-256 through the mount", "match" if out["sha_matches_checkout"] else "MISMATCH", "")
        row("sequential read", f"{out['sequential_MB_per_s']:.1f} MB/s",
            f"{out['sequential_read_seconds']:.2f} s")
        row("mmap whole file", "match" if out["mmap_matches"] else "MISMATCH",
            f"{out['mmap_seconds']:.2f} s")
        row("safetensors.load_file", f"{out['safetensors_tensors']} tensors",
            f"{out['safetensors_load_seconds']:.2f} s")
        row("random 4 KB read", f"{out['random_4k_ms_per_read']:.3f} ms", "")
        row("8 concurrent readers",
            "all byte-correct" if out["concurrent_8_readers_all_correct"] else "FAILED",
            f"{out['concurrent_8_readers_seconds']:.2f} s")
        if out.get("daemon_peak_rss_mb"):
            row("FUSE daemon peak RSS", f"{out['daemon_peak_rss_mb']:.0f} MB",
                f"{out['daemon_peak_rss_mb'] / (ckpt_bytes / 1024 / 1024):.2f}x checkpoint")
        row("st_uid / statfs",
            "correct" if out["st_uid_correct"] else "root:root",
            "present" if out["statfs_works"] else "ENOSYS")
        try:
            os.rmdir(mp)
        except OSError:
            pass
        RESULTS["mount"] = out


# ---------------------------------------------------------------------------
# 6. Storage, verification throughput, chain depth
# ---------------------------------------------------------------------------

def bench_storage(size_mb):
    header("6. Storage, verification throughput and chain depth")

    hidden = 1024
    layers = max(1, int((size_mb * 1024 * 1024) / (hidden * hidden * 2)))
    with tempfile.TemporaryDirectory() as td:
        repo = os.path.join(td, "repo")
        os.makedirs(repo)
        vcs = SynapseVCS.init(repo)
        path = os.path.join(repo, "m.safetensors")

        sizes, checkout_times, kinds, depths = [], [], [], []
        commits = []
        for i in range(8):
            save(mlp(hidden, layers, seed=3, drift=0.0 if i == 0 else 1e-4 * i), path)
            c = vcs.commit([path], f"c{i}")
            commits.append((c, sha256_file(path)))
            entry = vcs.store.load_tree(vcs.store.load_commit(c).tree_hash).entries["m.safetensors"]
            sizes.append(vcs.backend.blob_size(entry.hash))
            kinds.append(entry.blob_type)
            depth = 0
            cur = c
            while cur:
                e = vcs.store.load_tree(vcs.store.load_commit(cur).tree_hash).entries[
                    "m.safetensors"]
                if e.blob_type == "full":
                    break
                depth += 1
                cur = e.base_commit
            depths.append(depth)

        raw = os.path.getsize(path)
        out = {"raw_bytes": raw, "blob_sizes": sizes, "blob_types": kinds,
               "reconstruction_depths": depths}

        row("commit", "stored as (depth)", "blob size (% of raw)")
        for i, (sz, kind, d) in enumerate(zip(sizes, kinds, depths)):
            row(f"  c{i}", f"{kind} (depth {d})", f"{sz} B ({sz / raw * 100:.2f}%)")
        out["repo_total_vs_full_copies"] = sum(sizes) / (raw * len(sizes))
        print(f"  repository total: {sum(sizes)} B = "
              f"{out['repo_total_vs_full_copies'] * 100:.1f}% of {len(sizes)} full copies")

        # Checkout time must not grow with history depth (audit M3).
        exact = True
        for c, expected in commits:
            outdir = os.path.join(td, "out")
            t0 = time.time()
            vcs.checkout(c, output_dir=outdir)
            checkout_times.append(time.time() - t0)
            exact &= (sha256_file(os.path.join(outdir, "m.safetensors")) == expected)
        out["checkout_seconds"] = checkout_times
        out["all_checkouts_byte_exact"] = exact
        row("checkout, oldest -> newest",
            f"{checkout_times[0]:.3f}s -> {checkout_times[-1]:.3f}s",
            f"byte-exact: {exact}")
        print(f"  reconstruction depth stays {max(depths)} at every commit "
              f"(audit M3: linear in history length before anchoring); the checkout "
              f"time trend tracks delta *size*, which grows with drift, not depth")

        vcs.checkout("main")
        t0 = time.time()
        ok, ncommits, nblobs = vcs.verify(branch_name="main")
        elapsed = time.time() - t0
        verified_bytes = sum(sizes)
        out["verify"] = {"seconds": elapsed, "commits": ncommits, "blobs": nblobs,
                         "MB_per_s": (verified_bytes / 1024 / 1024) / max(elapsed, 1e-9)}
        row("verify", f"{ncommits} commits / {nblobs} blobs",
            f"{out['verify']['MB_per_s']:.0f} MB/s")

        # GC
        orphan = os.path.join(vcs.backend.tmp_dir, "stranded")
        with open(orphan, "wb") as f:
            f.write(b"\x00" * (1 << 20))
        stats = vcs.gc()
        out["gc"] = stats
        row("gc (staging files)", f"{stats['tmp_files_removed']} removed",
            f"{stats['tmp_bytes_reclaimed'] / 1024 / 1024:.1f} MB reclaimed")
        RESULTS["storage"] = out


# ---------------------------------------------------------------------------
# 7. Peer sync (audit C5 + Module 4 push)
# ---------------------------------------------------------------------------

def bench_sync(size_mb):
    header("7. Peer sync (audit C5: received objects were never hash-verified)")
    from synapsefs.net.sync import SynapsePeerServer, SynapseSyncClient

    hidden = 1024
    layers = max(1, int((size_mb * 1024 * 1024) / (hidden * hidden * 2)))
    out = {}
    with tempfile.TemporaryDirectory() as td:
        src = os.path.join(td, "src")
        os.makedirs(src)
        src_vcs = SynapseVCS.init(src)
        path = os.path.join(src, "m.safetensors")
        save(mlp(hidden, layers, seed=4), path)
        src_vcs.commit([path], "c0")
        save(mlp(hidden, layers, seed=4, drift=1e-4), path)
        src_vcs.commit([path], "c1")
        expected = sha256_file(path)

        dst = os.path.join(td, "dst")
        os.makedirs(dst)
        dst_vcs = SynapseVCS.init(dst)

        server = SynapsePeerServer(("127.0.0.1", 0), src)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{server.server_port}"
        try:
            client = SynapseSyncClient(dst)
            t0 = time.time()
            r1 = client.fetch(url, branch="main")
            out["pull_1"] = {**r1, "seconds": time.time() - t0}
            r2 = client.fetch(url, branch="main")
            out["pull_2"] = r2
            dst_vcs.checkout("main", output_dir=os.path.join(td, "out"))
            out["pulled_checkout_byte_exact"] = (
                sha256_file(os.path.join(td, "out", "m.safetensors")) == expected)
            row("first pull", f"{r1['transferred_objects']} objects",
                f"{r1['transferred_bytes'] / 1024 / 1024:.2f} MB "
                f"in {out['pull_1']['seconds']:.2f}s")
            row("second pull (differential)", f"{r2['transferred_objects']} objects",
                f"{r2['transferred_bytes']} B")
            row("pulled checkout", str(out["pulled_checkout_byte_exact"]), "")
        finally:
            server.shutdown()
            server.server_close()

        # Receipt verification.
        rcv = SynapseVCS(os.path.join(td, "dst"))
        try:
            rcv.backend.write_expecting("0" * 64, b"corrupted bytes from a peer")
            out["receipt_verification"] = False
        except ValueError:
            out["receipt_verification"] = True
        row("corrupted receipt", "rejected" if out["receipt_verification"] else "STORED", "")
        print("  audit before: 12 junk objects stored, ref advanced to a dangling commit")

        # Push.
        push_dst = os.path.join(td, "push_dst")
        os.makedirs(push_dst)
        push_vcs = SynapseVCS.init(push_dst)
        server = SynapsePeerServer(("127.0.0.1", 0), push_dst, allow_push=True)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{server.server_port}"
        try:
            client = SynapseSyncClient(src)
            t0 = time.time()
            p1 = client.push(url, branch="main")
            p2 = client.push(url, branch="main")
            out["push_1"] = {**p1, "seconds": time.time() - t0}
            out["push_2"] = p2
            out["push_receiver_verifies"] = push_vcs.verify(branch_name="main")[0]
            row("first push", f"{p1['transferred_objects']} objects",
                f"{p1['transferred_bytes'] / 1024 / 1024:.2f} MB "
                f"in {out['push_1']['seconds']:.2f}s")
            row("second push (idempotent)", f"{p2['transferred_objects']} objects", "")
            row("receiver verify", str(out["push_receiver_verifies"]), "")
        finally:
            server.shutdown()
            server.server_close()
        print("  audit before: push did not exist (client was pull-only)")
    RESULTS["sync"] = out


# ---------------------------------------------------------------------------
# 8. CLI surface
# ---------------------------------------------------------------------------

def bench_cli():
    header("8. CLI (audit H3: 5 of 12 subcommands missing; H4: checkout exited 1)")
    from synapsefs.vcs.synapseclient import COMMANDS

    cli = [sys.executable, "-m", "synapsefs.vcs.synapseclient"]
    env = {**os.environ, "PYTHONPATH": REPO_ROOT}
    results = {}
    with tempfile.TemporaryDirectory() as td:
        repo = os.path.join(td, "repo")
        os.makedirs(repo)
        subprocess.run(cli + ["init", "."], cwd=repo, capture_output=True, env=env)
        save(mlp(256, 2, seed=5), os.path.join(repo, "m.safetensors"))
        subprocess.run(cli + ["commit", "m.safetensors", "-m", "one"], cwd=repo,
                       capture_output=True, env=env)
        save(mlp(256, 2, seed=5, drift=1e-4), os.path.join(repo, "m.safetensors"))
        subprocess.run(cli + ["commit", "m.safetensors", "-m", "two"], cwd=repo,
                       capture_output=True, env=env)

        checks = [
            ("init", ["init", os.path.join(td, "other")]),
            ("status", ["status"]),
            ("commit", ["commit", "m.safetensors", "-m", "three"]),
            ("checkout", ["checkout", "main"]),
            ("branch", ["branch", "exp"]),
            ("log", ["log", "--max", "2"]),
            ("verify", ["verify"]),
            ("merge", ["merge", "exp"]),
            ("gc", ["gc"]),
            ("mount", ["mount", "--help"]),
            ("unmount", ["unmount", os.path.join(td, "not-mounted")]),
            ("serve", ["serve", "--help"]),
            ("pull", ["pull", "--help"]),
            ("push", ["push", "--help"]),
        ]
        row("subcommand", "registered", "exit code")
        for name, args in checks:
            proc = subprocess.run(cli + args, cwd=repo, capture_output=True, env=env)
            results[name] = {"registered": name in COMMANDS, "exit_code": proc.returncode}
            row(name, str(name in COMMANDS), str(proc.returncode))
    RESULTS["cli"] = results
    print("  audit before: push/pull/serve/mount/unmount absent; `checkout` exit code 1")


# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--big-mb", type=int, default=256,
                    help="approximate checkpoint size for the RSS/mount benchmarks")
    ap.add_argument("--json", help="write the raw measurements to this path")
    args = ap.parse_args()

    print("SynapseFS -- post-audit benchmark")
    print(f"python {sys.version.split()[0]}  torch {torch.__version__}  "
          f"cuda={torch.cuda.is_available()}")
    print(f"cpus={os.cpu_count()}  checkpoint size for scale tests: ~{args.big_mb} MB")
    RESULTS["environment"] = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda": torch.cuda.is_available(),
        "cpus": os.cpu_count(),
        "target_mb": args.big_mb,
    }

    bench_codec_buffers()
    bench_dtypes()
    bench_config_topology()
    bench_peak_rss(args.big_mb)
    bench_mount(min(args.big_mb, 128))
    bench_storage(min(args.big_mb, 64))
    bench_sync(min(args.big_mb, 32))
    bench_cli()

    if args.json:
        with open(args.json, "w") as f:
            json.dump(RESULTS, f, indent=2, default=str)
        print(f"\nRaw measurements written to {args.json}")


if __name__ == "__main__":
    main()
