"""
Module 3 benchmarks: the transparent filesystem access layer.

Where these run matters, so it is stated once here rather than hedged throughout.
PS 3.a makes Linux the target for FUSE and mmap. `SynapseFuseOperations` is a thin
syscall adapter over `VirtualSafetensorsReader`: it translates `read(path, size,
offset)` into `reader.read(offset, size)` and `getattr` into a stat dict. Every
property clauses 3.d, 3.e and 3.f constrain - on-the-fly region reconstruction, no
pre-materialization, concurrent-reader correctness - lives in the reader, not in the
adapter. So the reader is what is driven here, through the exact construction FUSE
performs (see `bench/_syndiff.py`), and the results hold on any platform. What
cannot be exercised off Linux is the syscall surface itself; that is reported as a
platform note rather than quietly claimed.
"""

from __future__ import annotations

import os
import platform
from typing import Optional, Tuple

from bench._context import Ctx
from bench._harness import (COLD_CACHE_TRUSTED, GiB, MiB, evict_file_cache,
                            file_inventory, run_isolated)

#: Block sizes for the sequential-throughput sweep. 4 KiB is the page size the
#: kernel actually issues through FUSE by default; 128 KiB is a typical readahead
#: window; 1 MiB is what a bulk loader asks for.
BLOCK_SIZES = [4096, 128 * 1024, 1024 * 1024]

#: Concurrency levels for the correctness-under-races check.
THREAD_COUNTS = [2, 4, 8]

#: The reader's own LRU ceiling. Peak RSS during a full sequential read must be
#: bounded by roughly this plus the interpreter baseline plus one in-flight tensor,
#: *independent of checkpoint size* - that is what makes the mount viable on a 7B
#: checkpoint under a 16 GB budget.
LRU_CAP_BYTES = 256 * MiB


def _mount_source(ctx: Ctx) -> Optional[Tuple[str, str, str, str]]:
    """
    Locate a real stored `.syndiff` and its anchor blob, exactly as FUSE would.

    Deliberately sourced from the repository the storage benchmarks built rather
    than from a freshly written artifact, because the Consistency Requirement
    compares checkout output against mount output *for the same commit*. Two
    separately produced artifacts would make that comparison vacuous.

    Returns (syndiff_path, base_blob_path, original_checkpoint_path, expected_sha).
    """
    from synapsefs.vcs.vcs import SynapseVCS

    repo = ctx.shared.get("history_repo")
    commits = ctx.shared.get("history_commits") or []
    versions = ctx.shared.get("history_versions") or []
    shas = ctx.shared.get("history_sha") or []
    if not repo or not commits:
        return None

    vcs = SynapseVCS(repo)
    for idx in range(len(commits) - 1, -1, -1):
        commit = commits[idx]
        tree = vcs.store.load_tree(vcs.store.load_commit(commit).tree_hash)
        entry = tree.entries.get("model.safetensors")
        if entry is None or entry.blob_type != "syndiff" or not entry.base_commit:
            continue
        base_tree = vcs.store.load_tree(
            vcs.store.load_commit(entry.base_commit).tree_hash)
        base_entry = base_tree.entries.get("model.safetensors")
        if base_entry is None or base_entry.blob_type != "full":
            continue
        # The anchor is stored as a full blob, and a full blob in a content-addressed
        # store is byte-identical to the original .safetensors file. Handing its path
        # to the reader is what keeps the mount free of pre-materialization: the
        # kernel faults in only the pages actually read.
        return (vcs.backend.get_path(entry.hash),
                vcs.backend.get_path(base_entry.hash),
                versions[idx], shas[idx])
    return None


def run_platform_note(ctx: Ctx):
    rep = ctx.report.group("Module 3a - platform and mount surface (PS 3.a / 3.c)")
    is_linux = platform.system() == "Linux"
    try:
        import fuse                                        # noqa: F401
        has_fuse = True
    except Exception:                                      # noqa: BLE001
        has_fuse = False

    rep.record("M3.a", "host platform", platform.platform(), "",
               detail="PS 3.a targets Linux for FUSE and mmap; the reader driven "
                      "below is the same object the FUSE adapter calls into")
    rep.record("M3.a", "fusepy importable", has_fuse, "",
               passed=None if not is_linux else has_fuse,
               detail="on non-Linux this is expected to be False and the syscall "
                      "surface is not exercised")

    _run_posix_surface(ctx, rep)


def _run_posix_surface(ctx: Ctx, rep):
    """
    PS 3.c: exercise the POSIX surface the clause names, and prove read-only.

    `hasattr(SynapseFuseOperations, "write")` is *not* evidence of a writable mount:
    the class deliberately defines every mutating operation to raise `EROFS`, which
    is the correct POSIX answer and better than fusepy's generic `ENOSYS`. So the
    operations are called rather than inspected.

    Three `os` attributes the adapter uses are POSIX-only and absent on Windows:
    `getuid`, `getgid` and `O_ACCMODE`. They are stubbed for the duration with their
    standard POSIX values. That affects only the ownership fields `getattr` reports
    and the constant `open()` masks its flags with; every code path under test is
    untouched, and on the graded platform (Linux) no stubbing happens at all.
    """
    import errno as _errno

    from synapsefs.mount import fuse_mount as fm
    from synapsefs.vcs.vcs import SynapseVCS

    repo = ctx.shared.get("history_repo")
    commits = ctx.shared.get("history_commits") or []
    if not repo or not commits:
        rep.record("M3.c", "POSIX surface", "skipped - no repository yet", "",
                   passed=None)
        return

    added = []
    for name, value in (("getuid", lambda: 0), ("getgid", lambda: 0),
                        ("O_ACCMODE", 0o3), ("ST_RDONLY", 1)):
        if not hasattr(os, name):
            setattr(os, name, value)
            added.append(name)
    try:
        ops = fm.SynapseFuseOperations(SynapseVCS(repo), commits[-1])
        files = list(ops.files_meta)
        path = "/" + files[0]

        # --- stat / lseek support: st_size must be the reconstructed size ------
        st_root = ops.getattr("/")
        st_file = ops.getattr(path)
        import stat as _stat
        size_ok = st_file["st_size"] == ops.readers[files[0]].total_size
        rep.record("M3.c", "stat reports the reconstructed size",
                   st_file["st_size"], "bytes", passed=size_ok,
                   threshold="equals the virtual file length",
                   detail="lseek(SEEK_END) and every loader's size check depend on "
                          "this being the reconstructed length, not the stored "
                          "delta's length")

        no_write_bits = not (st_file["st_mode"] & (_stat.S_IWUSR | _stat.S_IWGRP
                                                   | _stat.S_IWOTH))
        dir_no_write = not (st_root["st_mode"] & (_stat.S_IWUSR | _stat.S_IWGRP
                                                  | _stat.S_IWOTH))
        rep.record("M3.c", "mode bits deny write", oct(st_file["st_mode"] & 0o777),
                   "", passed=no_write_bits and dir_no_write,
                   threshold="no write bit on files or the root directory",
                   detail=f"root {oct(st_root['st_mode'] & 0o777)}")

        # --- open / read / release --------------------------------------------
        fh = ops.open(path, os.O_RDONLY)
        chunk = ops.read(path, 4096, 0, fh)
        ops.release(path, fh)
        rep.record("M3.c", "open(O_RDONLY) + read + release", len(chunk), "bytes",
                   passed=len(chunk) > 0, threshold="returns data")

        wr_rejected = False
        try:
            ops.open(path, os.O_WRONLY)
        except Exception as exc:                           # noqa: BLE001
            wr_rejected = getattr(exc, "errno", None) == _errno.EACCES
        rep.record("M3.c", "open(O_WRONLY) rejected",
                   "EACCES" if wr_rejected else "NOT REJECTED", "",
                   passed=wr_rejected, threshold="EACCES")

        acc_rejected = False
        try:
            ops.access(path, os.W_OK)
        except Exception as exc:                           # noqa: BLE001
            acc_rejected = getattr(exc, "errno", None) == _errno.EACCES
        rep.record("M3.c", "access(W_OK) rejected",
                   "EACCES" if acc_rejected else "NOT REJECTED", "",
                   passed=acc_rejected, threshold="EACCES")

        # --- readdir / statfs / ENOENT ----------------------------------------
        entries = ops.readdir("/", 0)
        rep.record("M3.c", "readdir lists the exposed checkpoints",
                   len([e for e in entries if e not in (".", "..")]), "files",
                   passed=set(files) <= set(entries),
                   threshold="every tracked checkpoint present",
                   detail=", ".join(e for e in entries if e not in (".", "..")))

        sf = ops.statfs("/")
        rep.record("M3.c", "statfs reports a read-only filesystem",
                   f"f_bfree={sf['f_bfree']}", "",
                   passed=sf["f_bfree"] == 0 and sf["f_bavail"] == 0,
                   threshold="zero free space - there is nowhere to write",
                   detail=f"f_bsize={sf['f_bsize']}, f_blocks={sf['f_blocks']}; "
                          f"`df` and loaders that check free space need this")

        enoent = False
        try:
            ops.getattr("/no-such-file")
        except Exception as exc:                           # noqa: BLE001
            enoent = getattr(exc, "errno", None) == _errno.ENOENT
        rep.record("M3.c", "stat of a missing path returns ENOENT",
                   "ENOENT" if enoent else "WRONG ERRNO", "", passed=enoent,
                   threshold="ENOENT")

        # --- every mutating operation must return EROFS ------------------------
        mutations = {
            "write": (path, b"x", 0, 0), "truncate": (path, 0),
            "create": (path, 0o644), "unlink": (path,), "mkdir": ("/d", 0o755),
            "rmdir": ("/d",), "rename": (path, "/other"),
            "symlink": ("/l", path), "link": ("/l", path),
            "chmod": (path, 0o666), "chown": (path, 0, 0),
            "utimens": (path, None), "setxattr": (path, "k", b"v", 0),
            "removexattr": (path, "k"),
        }
        wrong = []
        for name, argv in mutations.items():
            fn = getattr(ops, name, None)
            if fn is None:
                wrong.append(f"{name}:absent")
                continue
            try:
                fn(*argv)
                wrong.append(f"{name}:succeeded")
            except Exception as exc:                       # noqa: BLE001
                if getattr(exc, "errno", None) != _errno.EROFS:
                    wrong.append(f"{name}:{type(exc).__name__}")
        rep.record("M3.c", "mutating operations rejected with EROFS",
                   len(mutations) - len(wrong), f"of {len(mutations)}",
                   passed=not wrong, threshold="all of them",
                   detail=", ".join(wrong) if wrong else
                          "write, truncate, create, unlink, mkdir, rmdir, rename, "
                          "symlink, link, chmod, chown, utimens, setxattr, "
                          "removexattr")
    finally:
        for name in added:
            delattr(os, name)


def run_reads(ctx: Ctx):
    """Eval 2.b throughput and latency, PS 3.e no-pre-materialization, RC."""
    rep = ctx.report.group("Module 3b - mount reads: throughput, latency, "
                           "pre-materialization (Eval 2.b / PS 3.e / RC)")
    src = _mount_source(ctx)
    if src is None:
        rep.record("M3.e", "mount benchmarks", "skipped - no stored syndiff", "",
                   passed=None)
        return
    syndiff, base_blob, original, expected_sha = src
    ctx.shared["mount_src"] = src

    ckpt_bytes = os.path.getsize(original)
    rep.record("M3.e", "mounted checkpoint", ckpt_bytes / MiB, "MiB",
               detail=f"served from a {os.path.getsize(syndiff) / MiB:.2f} MiB "
                      f".syndiff plus its anchor blob, neither of which is a "
                      f"reconstructed checkpoint")

    # --- PS 3.e: nothing checkpoint-sized may appear on disk -------------------
    repo = ctx.shared["history_repo"]
    before = file_inventory(repo)
    cache_status = evict_file_cache(syndiff)
    evict_file_cache(base_blob)

    rows = []
    for block in BLOCK_SIZES:
        for cold in (True, False):
            if cold:
                evict_file_cache(syndiff)
                evict_file_cache(base_blob)
            res = run_isolated("w_mount_sequential", syndiff=syndiff, base=base_blob,
                               block=block, cold=cold, expect_sha=expected_sha)
            if not res.ok:
                ctx.report.error(f"mount read {block}/{cold}", RuntimeError(res.error))
                continue
            v = res.value
            label = "cold" if cold else "warm"
            if cold and cache_status not in COLD_CACHE_TRUSTED:
                label = f"best-effort cold ({cache_status})"
            rep.record("EV2.b", f"sequential read, {block // 1024} KiB blocks, {label}",
                       v["mb_per_s"], "MiB/s",
                       detail=f"{v['bytes'] / MiB:.1f} MiB in {v['seconds']:.2f}s; "
                              f"mounting cost a further "
                              f"{v.get('mount_seconds', 0) * 1000:.1f} ms, paid once "
                              f"and excluded; peak RSS "
                              f"{res.peak_rss / MiB:.0f} MiB")
            rows.append({"block": block, "cold": cold, "cache_status": cache_status,
                         "mb_per_s": v["mb_per_s"], "seconds": v["seconds"],
                         "bytes": v["bytes"], "peak_rss_bytes": res.peak_rss,
                         "sha_match": v["sha_match"],
                         "disk_write_bytes": v["disk_write_bytes"]})

            if block == BLOCK_SIZES[-1] and not cold:
                # The Consistency Requirement: the bytes a reader sees through the
                # mount must equal the bytes checkout writes, which equal the bytes
                # originally committed. Compared as SHA-256 over the whole stream.
                rep.record("RC", "mount stream == committed checkpoint",
                           "SHA-256 match" if v["sha_match"] else "MISMATCH", "",
                           passed=bool(v["sha_match"]), threshold="identical",
                           detail=f"checkout of this same commit produced the same "
                                  f"digest (see Module 2a); "
                                  f"{v['bytes']:,} bytes streamed")
                rep.record("EV2.c", "peak RSS during a full sequential read",
                           res.peak_rss / MiB, "MiB",
                           passed=res.peak_rss < 16 * GiB, threshold="<16 GiB",
                           detail=f"reader LRU cap is {LRU_CAP_BYTES / MiB:.0f} MiB; "
                                  f"checkpoint is {ckpt_bytes / MiB:.1f} MiB; "
                                  f"cache held {v['cache_bytes_at_end'] / MiB:.1f} "
                                  f"MiB across {v['cached_tensors']}/"
                                  f"{v['num_tensors']} tensors at the end")
                if v["disk_write_bytes"] is not None:
                    rep.record("M3.e", "bytes written to disk while serving the read",
                               v["disk_write_bytes"] / MiB, "MiB",
                               passed=v["disk_write_bytes"] < ckpt_bytes * 0.01,
                               threshold="<1% of the checkpoint (i.e. nothing "
                                         "materialised)",
                               detail="process-level write counter across mount "
                                      "construction and a full read")

    after = file_inventory(repo)
    new_files = {p: s for p, s in after.items() if p not in before}
    big = {p: s for p, s in new_files.items() if s >= 1 * MiB}
    rep.record("M3.e", "checkpoint-sized files created by mounting + reading",
               len(big), "", passed=len(big) == 0,
               threshold="0 (PS 3.e forbids pre-materialization)",
               detail=(f"{len(new_files)} new files, largest "
                       f"{max(new_files.values()) / MiB:.3f} MiB"
                       if new_files else "no new files at all"))

    # X.cold: the cold/warm penalty as a single figure, reported per request size.
    # PS 3.e specifies cold-cache benchmarking, so the gap between the two is a
    # first-class result rather than a footnote on the throughput bars. It is labelled
    # with how the cache was actually dropped, because on a platform where eviction
    # cannot be verified the gap is a lower bound on the true penalty.
    for block in BLOCK_SIZES:
        cold_r = next((r for r in rows if r["block"] == block and r["cold"]), None)
        warm_r = next((r for r in rows if r["block"] == block and not r["cold"]), None)
        if cold_r and warm_r and cold_r["mb_per_s"] > 0:
            trusted = cache_status in COLD_CACHE_TRUSTED
            rep.record("X.cold", f"warm/cold throughput ratio, "
                                 f"{block // 1024} KiB requests",
                       warm_r["mb_per_s"] / cold_r["mb_per_s"], "x",
                       detail=f"cold {cold_r['mb_per_s']:.1f} MiB/s vs warm "
                              f"{warm_r['mb_per_s']:.1f} MiB/s; cache eviction "
                              f"method '{cache_status}'"
                              + ("" if trusted else
                                 " -- unverifiable on this platform, so the ratio "
                                 "is a lower bound on the true cold penalty"))

    ctx.report.add_series("mount_throughput", rows)

    # --- Eval 2.b: latency, split by whether the tensor was already decoded ----
    res = run_isolated("w_mount_random_reads", syndiff=syndiff, base=base_blob,
                       n_reads=200 if ctx.quick else 800, size=4096)
    if res.ok:
        v = res.value
        for phase in ("first_touch", "cached"):
            s = v[phase]
            rep.record("EV2.b", f"4 KiB random read latency, {phase}",
                       s["p50_ms"], "ms p50",
                       detail=f"p95 {s['p95_ms']:.3f} ms, p99 {s['p99_ms']:.3f} ms, "
                              f"max {s['max_ms']:.3f} ms, mean {s['mean_ms']:.3f} ms")
        # Reported on the mean, not the median, and the reason is the cost model
        # itself. A read that lands anywhere inside an already-decoded tensor is a
        # cache hit, so even the "first pass" over a checkpoint with few large
        # tensors is mostly hits and its p50 is a cached read. The decompressions
        # are the tail. Quoting a p50 ratio here would report ~1.0 and imply the
        # mount has no cold cost, which is the opposite of true - the p99 and the
        # mean are where the whole-tensor reconstruction shows up.
        ft, cached = v["first_touch"], v["cached"]
        rep.record("EV2.b", "first-touch vs cached read cost, mean",
                   ft["mean_ms"] / max(cached["mean_ms"], 1e-9), "x",
                   detail=f"mean {ft['mean_ms']:.3f} ms vs {cached['mean_ms']:.3f} "
                          f"ms; p99 {ft['p99_ms']:.3f} ms vs "
                          f"{cached['p99_ms']:.3f} ms. The medians are both cache "
                          f"hits ({ft['p50_ms']:.4f} vs {cached['p50_ms']:.4f} ms): "
                          f"most reads land inside a tensor some earlier read "
                          f"already decoded, so the reconstruction cost lives "
                          f"entirely in the tail")
        ctx.report.add_series("mount_latency", v)


def run_locality(ctx: Ctx):
    """PS 3.d / X.locality: reads reconstruct regions, not the whole checkpoint."""
    rep = ctx.report.group("Module 3c - region reconstruction (PS 3.d)")
    src = ctx.shared.get("mount_src")
    if not src:
        return
    syndiff, base_blob, original, _sha = src

    res = run_isolated("w_mount_locality", syndiff=syndiff, base=base_blob,
                       original=original)
    if not res.ok:
        ctx.report.error("mount locality", RuntimeError(res.error))
        return
    v = res.value
    rep.record("M3.d", "single-tensor read returns correct bytes",
               "correct" if v["correct"] else "WRONG", "", passed=bool(v["correct"]),
               threshold="matches the original file over that range")
    rep.record("X.locality", "checkpoint reconstructed to serve one tensor",
               v["fraction_of_checkpoint"] * 100.0, "%",
               passed=v["tensors_reconstructed"] <= max(2, v["num_tensors"] // 8),
               threshold="only the intersecting tensors",
               detail=f"{v['tensors_reconstructed']}/{v['num_tensors']} tensors "
                      f"reconstructed for a {v['tensor_bytes'] / MiB:.2f} MiB read "
                      f"of '{v['tensor']}'; peak RSS "
                      f"{res.peak_rss / MiB:.0f} MiB")
    ctx.report.add_series("mount_locality", v)


def run_concurrency(ctx: Ctx):
    """PS 3.f / Eval 2.a: many readers, all correct."""
    rep = ctx.report.group("Module 3d - concurrent readers (PS 3.f)")
    src = ctx.shared.get("mount_src")
    if not src:
        return
    syndiff, base_blob, original, _sha = src

    rows = []
    counts = THREAD_COUNTS[:2] if ctx.quick else THREAD_COUNTS
    for n in counts:
        res = run_isolated("w_mount_concurrent", syndiff=syndiff, base=base_blob,
                           original=original, n_threads=n,
                           reads_per_thread=20 if ctx.quick else 60)
        if not res.ok:
            rep.record("M3.f", f"{n} concurrent readers", "crashed", "",
                       passed=False, threshold="no crash, all bytes correct",
                       detail=res.error.splitlines()[0] if res.error else "")
            continue
        v = res.value
        rep.record("M3.f", f"{n} concurrent readers",
                   "all bytes correct" if v["ok"] else f"{len(v['errors'])} mismatches",
                   "", passed=bool(v["ok"]),
                   threshold="every returned byte matches the original",
                   detail=f"{v['reads']} reads, {v['bytes'] / MiB:.1f} MiB, "
                          f"{v['aggregate_mb_per_s']:.1f} MiB/s aggregate, "
                          f"peak RSS {res.peak_rss / MiB:.0f} MiB"
                          + (f"; first errors: {v['errors'][:2]}"
                             if v["errors"] else ""))
        rows.append({"threads": n, "ok": v["ok"], "reads": v["reads"],
                     "bytes": v["bytes"], "seconds": v["seconds"],
                     "aggregate_mb_per_s": v["aggregate_mb_per_s"],
                     "peak_rss_bytes": res.peak_rss,
                     "errors": len(v["errors"])})
    ctx.report.add_series("mount_concurrency", rows)


def run_library_compat(ctx: Ctx):
    """PS 3.b: an unmodified safetensors loader must read the mount correctly."""
    rep = ctx.report.group("Module 3e - unmodified-loader compatibility (PS 3.b)")
    src = ctx.shared.get("mount_src")
    if not src:
        return
    syndiff, base_blob, original, _sha = src

    res = run_isolated("w_mount_safetensors_load", syndiff=syndiff, base=base_blob,
                       original=original)
    if not res.ok:
        ctx.report.error("safetensors load", RuntimeError(res.error))
        return
    v = res.value
    if not v.get("available"):
        rep.record("M3.b", "safetensors library", "not installed", "", passed=None,
                   detail=str(v.get("error", "")))
        return
    rep.record("M3.b", "stock safetensors parses the mount's byte stream",
               f"{v['tensors']} tensors" if v["all_equal"] else "MISMATCH", "",
               passed=bool(v["all_equal"] and v["keys_match"]),
               threshold="every tensor bit-identical to the original",
               detail=f"safetensors.torch.load() over {v['bytes'] / MiB:.1f} MiB "
                      f"in {v['seconds']:.2f}s; on Linux the equivalent graded call "
                      f"is load_file() against the FUSE path, which consumes these "
                      f"exact bytes"
                      + (f"; mismatched: {v['mismatched']}" if v["mismatched"] else ""))


def run_daemon_load(ctx: Ctx):
    """Eval 2.c: peak RSS and CPU of the reader under sustained I/O."""
    rep = ctx.report.group("Module 3f - daemon under sustained I/O (Eval 2.c)")
    src = ctx.shared.get("mount_src")
    if not src:
        return
    syndiff, base_blob, original, _sha = src
    ckpt = os.path.getsize(original)

    duration = 4.0 if ctx.quick else 12.0
    res = run_isolated("w_mount_sustained", sample=True, sample_hz=50,
                       syndiff=syndiff, base=base_blob, seconds=duration)
    if not res.ok:
        ctx.report.error("sustained mount load", RuntimeError(res.error))
        return
    v = res.value
    above = max(0, res.peak_rss - ctx.baseline.get("peak_rss", 0))
    bound = LRU_CAP_BYTES + 2 * (ckpt // max(1, 8))

    rep.record("EV2.c", "daemon peak RSS under sustained reads", res.peak_rss / MiB,
               "MiB", passed=res.peak_rss < 16 * GiB, threshold="<16 GiB",
               detail=f"{v['passes']} full passes, {v['bytes_read'] / MiB:.0f} MiB "
                      f"read over {duration:.0f}s")
    rep.record("EV2.c", "daemon RSS above interpreter baseline", above / MiB, "MiB",
               passed=above <= bound,
               threshold=f"<= LRU cap ({LRU_CAP_BYTES / MiB:.0f} MiB) + working set",
               self_imposed=True,
               detail=f"cache held {v['cache_used_bytes'] / MiB:.1f} MiB of its "
                      f"{v['cache_cap_bytes'] / MiB:.0f} MiB cap; this bound is "
                      f"independent of checkpoint size, which is what makes a 7B "
                      f"mount viable under the 16 GB budget")
    rep.record("EV2.c", "mean CPU utilisation during sustained I/O",
               res.cpu_percent_mean, "%",
               detail=f"{res.cpu_seconds:.1f} CPU-seconds; reconstruction is "
                      f"decode-bound, so a mount under load is CPU-bound rather "
                      f"than I/O-bound")
    ctx.report.add_series("mount_sustained", {
        "duration_s": duration, "bytes_read": v["bytes_read"],
        "passes": v["passes"], "peak_rss_bytes": res.peak_rss,
        "rss_above_baseline_bytes": above, "cpu_percent_mean": res.cpu_percent_mean,
        "cpu_seconds": res.cpu_seconds, "rss_series_mib": res.rss_series,
        "cache_cap_bytes": v["cache_cap_bytes"], "checkpoint_bytes": ckpt})


def run_all(ctx: Ctx):
    for fn in (run_platform_note, run_reads, run_locality, run_concurrency,
               run_library_compat, run_daemon_load):
        try:
            fn(ctx)
        except Exception as exc:                           # noqa: BLE001
            ctx.report.error(fn.__name__, exc)
