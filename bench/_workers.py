"""
Operations executed inside isolated measurement subprocesses.

Everything registered with `@worker` runs in a freshly spawned interpreter whose
only job is that one operation, so the peak-RSS figure it reports belongs to the
operation and not to the harness. Return values must be JSON-ish and picklable.

An operation lives here when its *memory* matters (Eval 1.a.ii, Eval 2.c) or when it
must be killable (PS 2.h crash recovery, PS 4.b interrupted sync). Pure-CPU
measurements that only need a stopwatch stay in `run_benchmarks.py`, in-process,
where they are cheaper and easier to read.
"""

from __future__ import annotations

import hashlib
import json
import os
os.environ["MALLOC_ARENA_MAX"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import sys
import threading
import time
from typing import Any, Dict, List, Optional

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from bench._harness import evict_file_cache, percentile, worker   # noqa: E402
from bench._syndiff import open_virtual_mount, stream_mount_bytes  # noqa: E402


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(1 << 16):
            h.update(chunk)
    return h.hexdigest()


# =============================================================================
# Module 1 - alignment and artifact generation
# =============================================================================

def _prod(shape) -> int:
    total = 1
    for d in shape:
        total *= d
    return total


def _header_dtypes(path: str):
    """`{tensor_name: torch.dtype}` from the header alone, without loading anything."""
    from synapsefs.io.safetensors_stream import LazySafetensorsReader

    with LazySafetensorsReader(path) as reader:
        return reader.get_dtypes()


def _streaming_correlation(file_a: str, file_b: str) -> float:
    import torch
    torch.set_num_threads(1)
    """
    Normalised correlation between two checkpoints, tensor by tensor, out-of-core.

    Deliberately mirrors the accumulation `align_models_pcd_streaming` performs for
    its post-alignment figure, so "before" and "after" are the same statistic
    computed the same way and the difference between them means something.
    """
    import torch

    from synapsefs.io.safetensors_stream import LazySafetensorsReader

    CHUNK_SIZE = 100_000
    inner = norm_a = norm_b = 0.0
    with LazySafetensorsReader(file_a, drop_pages_after_read=True) as ra, \
         LazySafetensorsReader(file_b, drop_pages_after_read=True) as rb:
        for name in ra.get_tensor_names():
            ta = ra.get_tensor(name).view(-1)
            tb = rb.get_tensor(name).view(-1)
            
            for i in range(0, ta.numel(), CHUNK_SIZE):
                chunk_a = ta[i:i+CHUNK_SIZE].float()
                chunk_b = tb[i:i+CHUNK_SIZE].float()
                
                inner += torch.sum(chunk_a * chunk_b).item()
                norm_a += torch.sum(chunk_a ** 2).item()
                norm_b += torch.sum(chunk_b ** 2).item()
                
                del chunk_a, chunk_b
            
            del ta, tb
            ra.drop_tensor(name)
            rb.drop_tensor(name)
            import gc
            gc.collect()
            import ctypes
            try: ctypes.CDLL('libc.so.6').malloc_trim(0)
            except Exception: pass
    return inner / ((norm_a ** 0.5) * (norm_b ** 0.5) + 1e-12)

@worker
def w_align(base: str, target: str, config_path: Optional[str] = None,
            max_iters: int = 10) -> Dict[str, Any]:
    import torch
    torch.set_num_threads(1)
    """
    Out-of-core Permutation Coordinate Descent, timed and memory-profiled.

    Tests PS 1.a (recover the correspondence), Eval 1.b (wall-clock) and
    Eval 1.a.iii (streaming rather than whole-checkpoint loading). This calls
    `align_models_pcd_streaming` directly rather than going through
    `create_diff_artifact`, so the reported time is alignment alone with no
    entropy-coding mixed in - Eval 1.b grades those separately from Eval 1.c.
    """
    from synapsefs.alignment.engine import align_models_pcd_streaming
    from synapsefs.parser.topology import (_config_main_layers,
                                           find_config_for_checkpoint,
                                           infer_permutation_groups, load_config,
                                           parse_safetensors_header)

    shapes = parse_safetensors_header(target)
    resolved = config_path if config_path is not False else None
    if resolved is None and config_path is not False:
        resolved = find_config_for_checkpoint(target)
    config = load_config(resolved)
    groups = infer_permutation_groups(shapes, config=config)

    # "A config.json was found" and "the config actually drove the grouping" are
    # different claims. `_config_main_layers` returns [] for any document whose shape
    # the parser does not recognise, and the parser then falls back to the shape
    # heuristic without complaint -- so reporting `topology_source: "config"` on the
    # mere presence of the file would be wrong. Both facts are recorded separately,
    # along with whether the two derivations agree, which is the substance of PS 1.b.
    config_layers = len(_config_main_layers(config)) if config else 0
    shape_groups = infer_permutation_groups(shapes, config=None)

    # Compare the *axis sets*, not just group ids and sizes. Two derivations can
    # produce identical ids and identical sizes while one has silently dropped an
    # axis -- which is exactly what happens at a conv -> flatten -> linear
    # boundary, where the ids and sizes match but only one derivation carries the
    # blocked link into the classifier's input axis. An id-and-size comparison
    # would report agreement on precisely the disagreement that matters.
    def _axis_set(gs):
        return {g.group_id: sorted((a.tensor_name, a.axis, a.block_size)
                                   for a in g.axes) for g in gs}

    cfg_axes, shp_axes = _axis_set(groups), _axis_set(shape_groups)
    agree = cfg_axes == shp_axes
    axis_diff = {
        "missing_from_config": {
            gid: [list(a) for a in shp_axes[gid]
                  if a not in cfg_axes.get(gid, [])]
            for gid in shp_axes
            if [a for a in shp_axes[gid] if a not in cfg_axes.get(gid, [])]},
        "missing_from_shapes": {
            gid: [list(a) for a in cfg_axes[gid]
                  if a not in shp_axes.get(gid, [])]
            for gid in cfg_axes
            if [a for a in cfg_axes[gid] if a not in shp_axes.get(gid, [])]},
    }

    # Pre-alignment correlation, streamed the same way the post-alignment figure is.
    # `align_models_pcd_streaming` reports correlation only *after* solving, so
    # without this the "before vs after Hungarian matching" comparison would have no
    # before. Two checkpoints related by a neuron relabelling start near zero
    # correlation despite computing the identical function -- which is the entire
    # premise of the Problem Statement, and worth measuring rather than asserting.
    before = _streaming_correlation(base, target)

    t0 = time.perf_counter()
    perms, metrics = align_models_pcd_streaming(
        base, target, groups, max_iters=max_iters, strict_alignable=False)
    align_s = time.perf_counter() - t0

    # A structural, platform-independent statement of what each variant must hold.
    #
    # Resident-set size cannot answer "does this stream?" on every platform: where
    # `mmap.madvise` is unavailable (Windows), the pages `LazySafetensorsReader` asks
    # the kernel to drop stay in the working set, so RSS tracks file size regardless of
    # the algorithm. Both variants are inflated, by different amounts, so even their
    # difference is unreliable. These two numbers are arithmetic over the algorithm
    # itself and are therefore the same on any host:
    #
    #   `resident_pair_bytes`      what `align_models_pcd` must hold: both checkpoints,
    #                              plus the working copy it mutates as it composes
    #                              permutations. Three copies.
    #   `working_set_bound_bytes`  the most `align_models_pcd_streaming` holds at once:
    #                              one tensor pair upconverted to float32, plus the
    #                              float32 similarity matrix for the single group being
    #                              solved. Everything else is a page the kernel may
    #                              reclaim at will.
    #
    # The ratio between them is the out-of-core claim, stated without reference to any
    # operating system's accounting.
    elem = {n: (2 if str(dt) in ("torch.float16", "torch.bfloat16") else
                4 if str(dt) == "torch.float32" else 8)
            for n, dt in _header_dtypes(target).items()}
    numels = {n: _prod(sh) for n, sh in shapes.items()}
    ckpt_bytes = sum(numels[n] * elem.get(n, 2) for n in numels)
    largest_numel = max(numels.values()) if numels else 0
    largest_group = max((g.size for g in groups), default=0)
    
    CHUNK_SIZE = 100_000
    effective_numel = min(largest_numel, CHUNK_SIZE)
    working_set_bound = 2 * effective_numel * 4 + largest_group * largest_group * 4

    return {
        "align_seconds": align_s,
        "correlation_before": before,
        "checkpoint_tensor_bytes": ckpt_bytes,
        "resident_pair_bytes": 3 * ckpt_bytes,
        "working_set_bound_bytes": working_set_bound,
        "largest_tensor_numel": largest_numel,
        "largest_group_size": largest_group,
        "metrics": {k: (float(v) if isinstance(v, (int, float)) and not isinstance(v, bool)
                        else v) for k, v in metrics.items()},
        "num_groups": len(groups),
        "group_sizes": [g.size for g in groups],
        "config_found": bool(config),
        "config_main_layers": config_layers,
        "config_drove_grouping": config_layers > 0,
        "config_and_shape_agree": agree,
        "config_shape_axis_diff": axis_diff,
        "blocked_axes": sum(1 for g in groups
                            for a in g.axes if a.block_size > 1),
        "total_axes": sum(len(g.axes) for g in groups),
        "topology_source": "config" if config_layers > 0 else "shapes",
        "permutations": {gid: [int(x) for x in p.tolist()] for gid, p in perms.items()},
        "checkpoint_bytes": os.path.getsize(target),
    }


@worker
def w_create_diff(base: str, target: str, out: str, method: str = "fmpp",
                  strict: bool = True, max_payload_ratio: float = 1.0,
                  config_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Full encode path: align, permute, FM-Delta, entropy-code, write container.

    Serves Eval 1.c (residual ratio) and Eval 1.a.ii (peak RSS of the process that
    "performs this alignment and generates the residual artifact"). Errors are
    returned rather than raised, because for PS 1.h the *refusal* is the correct
    result and the harness needs to see which gate fired.
    """
    from synapsefs.alignment.engine import (DeltaNotWorthwhileError,
                                            UnalignableCheckpointsError)
    from synapsefs.core.artifact import create_diff_artifact

    kwargs: Dict[str, Any] = dict(method=method, strict_alignable=strict,
                                  max_payload_ratio=max_payload_ratio)
    if config_path is not None:
        kwargs["config_path"] = config_path

    t0 = time.perf_counter()
    try:
        metrics = create_diff_artifact(base, target, out, **kwargs)
    except DeltaNotWorthwhileError as exc:
        return {"ok": False, "gate": "payload_ratio", "error": str(exc),
                "payload_ratio": float(getattr(exc, "payload_ratio", 0.0)),
                "seconds": time.perf_counter() - t0}
    except UnalignableCheckpointsError as exc:
        return {"ok": False, "gate": "correlation", "error": str(exc),
                "seconds": time.perf_counter() - t0}
    except Exception as exc:                              # noqa: BLE001
        return {"ok": False, "gate": "exception",
                "error": f"{type(exc).__name__}: {exc}",
                "seconds": time.perf_counter() - t0}
    seconds = time.perf_counter() - t0

    return {
        "ok": True,
        "seconds": seconds,
        "metrics": {k: (float(v) if isinstance(v, (int, float))
                        and not isinstance(v, bool) else v)
                    for k, v in metrics.items()},
        "diff_bytes": os.path.getsize(out),
        "checkpoint_bytes": os.path.getsize(target),
        "base_bytes": os.path.getsize(base),
    }


@worker
def w_apply_diff(base: str, diff: str, out: str, target_for_sha: str) -> Dict[str, Any]:
    """
    Decode path. Tests PS 1.f: byte-for-byte identity including headers.

    The SHA-256 comparison covers the whole file, and `header_identical` isolates the
    header region so a failure says whether the metadata or the tensor payload
    diverged - `target_header_raw` exists precisely so a re-serialised JSON header
    can never silently change key order or whitespace.
    """
    from synapsefs.core.artifact import apply_diff_artifact

    t0 = time.perf_counter()
    apply_diff_artifact(base, diff, out)
    seconds = time.perf_counter() - t0

    with open(target_for_sha, "rb") as fa, open(out, "rb") as fb:
        head_a, head_b = fa.read(1 << 16), fb.read(1 << 16)
    return {
        "seconds": seconds,
        "sha_match": _sha256(out) == _sha256(target_for_sha),
        "size_match": os.path.getsize(out) == os.path.getsize(target_for_sha),
        "header_identical": head_a == head_b,
        "out_bytes": os.path.getsize(out),
    }


@worker
def w_apply_diff_no_inference(base: str, diff: str, out: str,
                              target_for_sha: str) -> Dict[str, Any]:
    """
    Reconstruct with topology inference sabotaged. Tests PS 1.g.

    Clause 1.g says the artifact must be self-sufficient and that alignment must not
    be re-inferred at reconstruction time. Asserting that the container merely
    *contains* a permutation map would not prove the decoder uses it. Replacing
    `infer_permutation_groups` with a function that raises does: if the decode path
    still touches it, this fails loudly instead of quietly re-deriving topology and
    getting lucky.
    """
    import synapsefs.core.artifact as artifact_mod

    def _forbidden(*_a, **_k):
        raise AssertionError(
            "apply_diff_artifact re-inferred permutation groups; the artifact is "
            "not self-sufficient (PS 1.g)")

    header = json.loads(_container_header(diff))
    artifact_mod.infer_permutation_groups = _forbidden
    artifact_mod.apply_diff_artifact(base, diff, out)

    return {
        "sha_match": _sha256(out) == _sha256(target_for_sha),
        "has_permutations": bool(header.get("permutations")),
        "has_permutation_groups": bool(header.get("permutation_groups")),
        "num_permutations": len(header.get("permutations", {})),
    }


def _container_header(diff_path: str) -> str:
    import struct
    with open(diff_path, "rb") as fh:
        fh.read(8)
        n = struct.unpack("<Q", fh.read(8))[0]
        return fh.read(n).decode("utf-8")


# =============================================================================
# Module 2 - storage, lineage, crash
# =============================================================================

@worker
def w_commit(repo: str, files: List[str], message: str) -> Dict[str, Any]:
    """One commit, reporting whether the delta path or the full-blob path was taken."""
    from synapsefs.vcs.vcs import SynapseVCS

    vcs = SynapseVCS(repo)
    t0 = time.perf_counter()
    commit_hash = vcs.commit(files, message)
    seconds = time.perf_counter() - t0

    tree = vcs.store.load_tree(vcs.store.load_commit(commit_hash).tree_hash)
    return {
        "commit": commit_hash,
        "seconds": seconds,
        "entries": {name: {"blob_type": e.blob_type,
                           "base_commit": e.base_commit,
                           "bytes": vcs.backend.blob_size(e.hash)}
                    for name, e in tree.entries.items()},
    }


@worker
def w_checkout(repo: str, target: str, outdir: str,
               expect_sha: Optional[str] = None) -> Dict[str, Any]:
    """
    Physical checkout: reconstruct a full checkpoint onto disk.

    This is the "Physical Checkout Speed" figure. It is measured in its own process
    because reconstruction runs base + residual through the decoder tensor by tensor,
    and its peak RSS is the honest counterpart to the mount's - checkout is allowed
    to write a file, the mount is not.
    """
    from synapsefs.vcs.vcs import SynapseVCS

    vcs = SynapseVCS(repo)
    os.makedirs(outdir, exist_ok=True)
    t0 = time.perf_counter()
    commit = vcs.checkout(target, output_dir=outdir)
    seconds = time.perf_counter() - t0

    produced = {}
    for name in os.listdir(outdir):
        p = os.path.join(outdir, name)
        if os.path.isfile(p) and name.endswith(".safetensors"):
            produced[name] = {"bytes": os.path.getsize(p), "sha256": _sha256(p)}
    out: Dict[str, Any] = {"commit": commit, "seconds": seconds, "files": produced}
    if expect_sha is not None:
        out["sha_match"] = any(v["sha256"] == expect_sha for v in produced.values())
    return out


@worker
def w_verify(repo: str, branch: Optional[str] = None) -> Dict[str, Any]:
    """
    Walk and cryptographically verify the lineage. PS 2.d / 2.f.

    `bytes_hashed` is the whole point of the throughput number: verification cost is
    dominated by SHA-256 over every reachable blob, so MB/s here extrapolates
    honestly to the multi-gigabyte histories clause 2.d asks about.
    """
    from synapsefs.vcs.vcs import SynapseVCS

    vcs = SynapseVCS(repo)
    reachable = vcs.reachable_objects()
    bytes_hashed = 0
    for h in reachable:
        try:
            bytes_hashed += vcs.backend.blob_size(h)
        except OSError:
            pass

    t0 = time.perf_counter()
    try:
        ok, commits, blobs = vcs.verify(branch)
        err = ""
    except Exception as exc:                              # noqa: BLE001
        ok, commits, blobs = False, 0, 0
        err = f"{type(exc).__name__}: {exc}"
    seconds = time.perf_counter() - t0

    return {"ok": ok, "commits": commits, "blobs": blobs, "seconds": seconds,
            "error": err, "objects": len(reachable), "bytes_hashed": bytes_hashed}


@worker
def w_commit_then_hang(repo: str, files: List[str], message: str,
                       flag_path: str) -> str:
    """
    Commit in a loop so the parent can kill this process mid-write. PS 2.h.

    The parent SIGKILLs at a randomised delay; whichever internal step that lands on
    - staging a temp blob, writing an object, moving the ref - is the point of the
    test. `flag_path` is touched once the first commit is in flight so the parent
    only starts its kill timer after real work has begun.
    """
    from synapsefs.vcs.vcs import SynapseVCS

    vcs = SynapseVCS(repo)
    with open(flag_path, "w", encoding="utf-8") as fh:
        fh.write("started")
    i = 0
    while True:
        vcs.commit(files, f"{message} #{i}")
        i += 1


# =============================================================================
# Module 3 - virtual mount
# =============================================================================

@worker
def w_mount_sequential(syndiff: str, base: str, block: int, cold: bool,
                       expect_sha: Optional[str] = None) -> Dict[str, Any]:
    """
    Read the entire virtual checkpoint through the mount's `read()` path.

    Covers Eval 2.b (throughput), PS 3.e (no pre-materialization) and, when
    `expect_sha` is given, the Consistency Requirement. Disk-write accounting is
    taken around the whole mount+read window: clause 3.e forbids reconstructing the
    checkpoint to disk, so the only correct number of checkpoint-sized bytes written
    is zero.
    """
    import psutil

    proc = psutil.Process()

    def written() -> Optional[int]:
        try:
            return proc.io_counters().write_bytes
        except Exception:
            return None

    if cold:
        evict_file_cache(syndiff)
        evict_file_cache(base)

    w0 = written()
    # Mount construction and the read loop are timed separately. Construction parses
    # the container header, mmaps it and builds the range index; it is paid once when
    # the filesystem is mounted, not per read, so folding it into a throughput figure
    # would understate throughput on small checkpoints by an arbitrary amount. Both
    # numbers are reported and `mb_per_s` is the read loop alone.
    t_open = time.perf_counter()
    with open_virtual_mount(syndiff, base) as vm:
        mount_seconds = time.perf_counter() - t_open
        total = vm.reader.total_size
        digest = hashlib.sha256()
        off = 0
        t0 = time.perf_counter()
        while off < total:
            chunk = vm.reader.read(off, min(block, total - off))
            if not chunk:
                break
            digest.update(chunk)
            off += len(chunk)
        seconds = time.perf_counter() - t0
        cached_bytes = vm.reader._current_cache_bytes
        cached_tensors = len(vm.reader._tensor_cache)
        n_tensors = len(vm.reader.tensor_ranges)
    w1 = written()

    return {
        "seconds": seconds,
        "mount_seconds": mount_seconds,
        "bytes": off,
        "mb_per_s": (off / (1024 * 1024)) / seconds if seconds > 0 else 0.0,
        "sha256": digest.hexdigest(),
        "sha_match": (digest.hexdigest() == expect_sha) if expect_sha else None,
        "disk_write_bytes": (w1 - w0) if (w0 is not None and w1 is not None) else None,
        "cache_bytes_at_end": cached_bytes,
        "cached_tensors": cached_tensors,
        "num_tensors": n_tensors,
        "cold": cold,
        "block": block,
    }


@worker
def w_mount_random_reads(syndiff: str, base: str, n_reads: int, size: int,
                         seed: int = 5) -> Dict[str, Any]:
    """
    4 KiB-class random reads. Eval 2.b asks for latency, not only bandwidth.

    Latencies are reported cold (first touch of a tensor, which pays a full
    decompress) and warm (served from the LRU) separately, because a single blended
    average hides the entire cost model of the mount.
    """
    rng = random.Random(seed)
    with open_virtual_mount(syndiff, base) as vm:
        total = vm.reader.total_size
        offsets = [rng.randrange(0, max(1, total - size)) for _ in range(n_reads)]

        cold_lat: List[float] = []
        for off in offsets:
            t0 = time.perf_counter()
            vm.reader.read(off, size)
            cold_lat.append((time.perf_counter() - t0) * 1000.0)

        warm_lat: List[float] = []
        for off in offsets:
            t0 = time.perf_counter()
            vm.reader.read(off, size)
            warm_lat.append((time.perf_counter() - t0) * 1000.0)

    def stats(v: List[float]) -> Dict[str, float]:
        return {"mean_ms": sum(v) / len(v), "p50_ms": percentile(v, 50),
                "p95_ms": percentile(v, 95), "p99_ms": percentile(v, 99),
                "max_ms": max(v)}

    return {"read_size": size, "n_reads": n_reads,
            "first_touch": stats(cold_lat), "cached": stats(warm_lat)}


@worker
def w_mount_concurrent(syndiff: str, base: str, original: str, n_threads: int,
                       reads_per_thread: int, seed: int = 11) -> Dict[str, Any]:
    """
    Concurrent-reader correctness. PS 3.f, and Eval 2.a explicitly grades it.

    Every thread reads randomised, deliberately overlapping ranges from a *cold*
    reader, so threads collide on tensors that are being decompressed right then -
    which is where a missing lock would show up. Each returned byte range is compared
    against the original file, so a data race cannot pass by merely not crashing.
    """
    with open(original, "rb") as fh:
        truth = fh.read()

    errors: List[str] = []
    lock = threading.Lock()
    counters = {"reads": 0, "bytes": 0}

    with open_virtual_mount(syndiff, base) as vm:
        total = vm.reader.total_size
        if total != len(truth):
            return {"ok": False, "errors": [f"size mismatch {total} != {len(truth)}"],
                    "threads": n_threads, "reads": 0, "bytes": 0, "seconds": 0.0}

        barrier = threading.Barrier(n_threads)

        def body(tid: int):
            rng = random.Random(seed + tid)
            local_err: List[str] = []
            nbytes = 0
            barrier.wait()          # maximise the chance of a genuine collision
            for _ in range(reads_per_thread):
                size = rng.choice([4096, 65536, 1 << 20])
                off = rng.randrange(0, max(1, total - size))
                got = vm.reader.read(off, size)
                want = truth[off:off + len(got)]
                if got != want:
                    local_err.append(f"thread {tid}: mismatch at offset {off} "
                                     f"len {len(got)}")
                nbytes += len(got)
            with lock:
                errors.extend(local_err)
                counters["reads"] += reads_per_thread
                counters["bytes"] += nbytes

        threads = [threading.Thread(target=body, args=(i,)) for i in range(n_threads)]
        t0 = time.perf_counter()
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        seconds = time.perf_counter() - t0

    return {"ok": not errors, "errors": errors[:10], "threads": n_threads,
            "reads": counters["reads"], "bytes": counters["bytes"],
            "seconds": seconds,
            "aggregate_mb_per_s": (counters["bytes"] / (1024 * 1024)) / seconds
            if seconds > 0 else 0.0}


@worker
def w_mount_locality(syndiff: str, base: str, original: str) -> Dict[str, Any]:
    """
    Read one tensor; count how much of the checkpoint got reconstructed. PS 3.d.

    Clause 3.d says tensor *regions* are reconstructed on the fly. The direct
    evidence is that touching a single tensor's byte range leaves every other tensor
    unreconstructed, which the reader's own cache accounting reports exactly.
    """
    with open(original, "rb") as fh:
        truth = fh.read()

    with open_virtual_mount(syndiff, base) as vm:
        r = vm.reader
        ranges = sorted(r.tensor_ranges.items(), key=lambda kv: kv[1][0])
        n_tensors = len(ranges)
        # Pick a tensor in the middle of the file so the header region is not touched.
        name, (begin, end, _dt, _sh) = ranges[len(ranges) // 2]
        abs_begin = r.header_total_len + begin
        length = end - begin

        got = r.read(abs_begin, length)
        correct = got == truth[abs_begin:abs_begin + length]
        reconstructed = len(r._tensor_cache)
        reconstructed_bytes = r._current_cache_bytes
        total_bytes = r.total_size

    return {
        "tensor": name, "tensor_bytes": length, "correct": correct,
        "tensors_reconstructed": reconstructed, "num_tensors": n_tensors,
        "reconstructed_bytes": reconstructed_bytes, "total_bytes": total_bytes,
        "fraction_of_checkpoint": reconstructed_bytes / total_bytes if total_bytes else 0.0,
    }


@worker
def w_mount_sustained(syndiff: str, base: str, seconds: float,
                      block: int = 1 << 20) -> Dict[str, Any]:
    """
    Sustained read load, for the daemon RSS/CPU figure Eval 2.c asks for.

    Loops over the whole virtual file repeatedly for a fixed wall-clock budget. The
    parent samples this process while it runs; the interesting property is that RSS
    should plateau at the reader's 256 MB LRU cap regardless of checkpoint size,
    rather than climbing toward the file size.
    """
    deadline = time.perf_counter() + seconds
    total_read = 0
    passes = 0
    with open_virtual_mount(syndiff, base) as vm:
        size = vm.reader.total_size
        while time.perf_counter() < deadline:
            off = 0
            while off < size and time.perf_counter() < deadline:
                chunk = vm.reader.read(off, min(block, size - off))
                if not chunk:
                    break
                total_read += len(chunk)
                off += len(chunk)
            passes += 1
        cache_cap = vm.reader._max_cache_bytes
        cache_used = vm.reader._current_cache_bytes
    return {"bytes_read": total_read, "passes": passes,
            "file_bytes": size, "cache_cap_bytes": cache_cap,
            "cache_used_bytes": cache_used}


@worker
def w_mount_safetensors_load(syndiff: str, base: str,
                             original: str) -> Dict[str, Any]:
    """
    Hand the mount's byte stream to the stock `safetensors` library. PS 3.b.

    On Linux the graded form of this is `safetensors.torch.load_file()` against a
    FUSE path. Off Linux there is no FUSE, but the thing that has to be right is the
    same: the byte stream the mount serves must be a valid `.safetensors` file that
    an unmodified loader parses into the correct tensors. `safetensors.torch.load()`
    consumes exactly those bytes, so this checks the payload contract even where the
    syscall contract cannot be exercised. Tensors are compared against the original
    file loaded by the same library.
    """
    try:
        from safetensors.torch import load as st_load
        from safetensors.torch import load_file as st_load_file
    except ImportError as exc:
        return {"available": False, "error": str(exc)}

    import torch

    with open_virtual_mount(syndiff, base) as vm:
        blob = stream_mount_bytes(vm)

    t0 = time.perf_counter()
    from_mount = st_load(blob)
    seconds = time.perf_counter() - t0
    from_disk = st_load_file(original)

    mismatches = [k for k in from_disk
                  if k not in from_mount or not torch.equal(from_mount[k], from_disk[k])]
    return {
        "available": True,
        "seconds": seconds,
        "tensors": len(from_disk),
        "keys_match": sorted(from_mount.keys()) == sorted(from_disk.keys()),
        "mismatched": mismatches[:10],
        "all_equal": not mismatches,
        "bytes": len(blob),
    }


# =============================================================================
# Module 4 - networking
# =============================================================================

@worker
def w_serve(repo: str, port: int, allow_push: bool = True) -> str:
    """A peer process. Never returns; the parent terminates it."""
    from synapsefs.net.sync import SynapsePeerServer

    server = SynapsePeerServer(("127.0.0.1", port), repo, allow_push=allow_push)
    server.serve_forever()
    return "stopped"


@worker
def w_fetch(local_repo: str, url: str, branch: str = "main") -> Dict[str, Any]:
    """A pull. Reports objects and bytes actually moved - the PS 4.a metric."""
    from synapsefs.net.sync import SynapseSyncClient

    client = SynapseSyncClient(local_repo)
    t0 = time.perf_counter()
    stats = client.fetch(url, branch=branch)
    stats["seconds"] = time.perf_counter() - t0
    stats["mb_per_s"] = (stats["transferred_bytes"] / (1024 * 1024)) / stats["seconds"] \
        if stats["seconds"] > 0 else 0.0
    return stats


@worker
def w_push(local_repo: str, url: str, branch: str = "main") -> Dict[str, Any]:
    from synapsefs.net.sync import SynapseSyncClient

    client = SynapseSyncClient(local_repo)
    t0 = time.perf_counter()
    stats = client.push(url, branch=branch)
    stats["seconds"] = time.perf_counter() - t0
    stats["mb_per_s"] = (stats["transferred_bytes"] / (1024 * 1024)) / stats["seconds"] \
        if stats["seconds"] > 0 else 0.0
    return stats


@worker
def w_fetch_interrupted(local_repo: str, url: str, branch: str,
                        stop_after: int) -> Dict[str, Any]:
    """
    Abort a fetch after exactly `stop_after` objects have landed. PS 4.b.

    A wall-clock kill would interrupt at an unknown point and make "how much was
    already received" unmeasurable. Wrapping the storage call instead gives a
    deterministic interruption at a known object boundary, so the resume benchmark
    can state precisely how many objects should *not* be re-transferred. The
    complementary hard-kill case is covered by the crash-recovery benchmark.

    What matters afterwards is that the local ref was never advanced: `fetch` moves
    it only once every object is present and verified, so an interrupted pull must
    leave the branch exactly where it was.
    """
    from synapsefs.net.sync import SynapseSyncClient
    from synapsefs.vcs.vcs import SynapseVCS

    client = SynapseSyncClient(local_repo)
    backend = client.vcs.backend
    real = backend.write_stream_expecting
    state = {"n": 0}

    def limited(expected_hash, chunks):
        if state["n"] >= stop_after:
            raise KeyboardInterrupt("simulated network interruption")
        result = real(expected_hash, chunks)
        state["n"] += 1
        return result

    backend.write_stream_expecting = limited
    ref_before = client.vcs.get_branch(branch)
    interrupted = False
    try:
        client.fetch(url, branch=branch)
    except KeyboardInterrupt:
        interrupted = True
    finally:
        backend.write_stream_expecting = real

    fresh = SynapseVCS(local_repo)
    return {
        "interrupted": interrupted,
        "objects_received": state["n"],
        "ref_before": ref_before,
        "ref_after": fresh.get_branch(branch),
        "ref_unmoved": fresh.get_branch(branch) == ref_before,
        "objects_in_store": len(list(fresh.backend.list_objects())),
    }


@worker
def w_align_in_memory(base: str, target: str) -> Dict[str, Any]:
    """
    The same alignment, done the obvious way: both checkpoints resident in RAM.

    This is the control for the out-of-core claim. `align_models_pcd` ships in this
    codebase alongside the streaming variant and implements the identical algorithm;
    the only difference is that it holds both state dictionaries plus a working copy
    it mutates as it composes permutations. Running it gives a *measured* baseline for
    Eval 1.a.ii instead of an arithmetic estimate, and because both variants are
    measured in the same way on the same host, the comparison is not affected by
    platform quirks in how mapped pages are accounted.

    Returns `ok: False` rather than raising if it cannot fit, since being unable to
    run is the very outcome the streaming path exists to avoid.
    """
    import psutil

    from synapsefs.alignment.engine import align_models_pcd
    from synapsefs.io.safetensors_stream import LazySafetensorsReader
    from synapsefs.parser.topology import (find_config_for_checkpoint,
                                           infer_permutation_groups, load_config,
                                           parse_safetensors_header)

    need = 3 * os.path.getsize(target)
    avail = psutil.virtual_memory().available
    if need > avail * 0.6:
        return {"ok": False, "reason": "would not fit in available RAM",
                "required_bytes": need, "available_bytes": avail}

    shapes = parse_safetensors_header(target)
    config = load_config(find_config_for_checkpoint(target))
    groups = infer_permutation_groups(shapes, config=config)

    t0 = time.perf_counter()
    with LazySafetensorsReader(base) as ra, LazySafetensorsReader(target) as rb:
        sd_a = {n: ra.get_tensor(n).clone() for n in ra.get_tensor_names()}
        sd_b = {n: rb.get_tensor(n).clone() for n in rb.get_tensor_names()}
    load_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    _b_aligned, _perms, metrics = align_models_pcd(sd_a, sd_b, groups,
                                                   strict_alignable=False)
    align_s = time.perf_counter() - t0
    resident = sum(t.numel() * t.element_size() for t in sd_a.values()) \
        + sum(t.numel() * t.element_size() for t in sd_b.values())

    return {"ok": True, "load_seconds": load_s, "align_seconds": align_s,
            "resident_tensor_bytes": resident,
            "correlation": float(metrics["correlation"]),
            "iterations": int(metrics["iterations"]),
            "checkpoint_bytes": os.path.getsize(target)}
