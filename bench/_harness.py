"""
SynapseFS benchmark harness — measurement infrastructure.

Nothing in this module benchmarks SynapseFS. It provides the four things every
benchmark block in `run_benchmarks.py` needs, kept separate so the benchmark code
itself reads as a list of Problem-Statement clauses rather than as plumbing:

  1. `REQUIREMENTS`  — the machine-readable form of docs/benchmark_requirements.md.
  2. `Report`        — records a measurement, binds it to a requirement ID, and
                       decides pass/fail against that requirement's threshold.
  3. `run_isolated`  — runs one operation in a fresh subprocess and returns its
                       *OS-reported* peak memory high-water mark, not a sampled
                       approximation. Peak RSS is a graded metric (Eval 1.a.ii,
                       Eval 2.c); sampling can miss a spike between polls, so the
                       authoritative number is read by the child from itself.
  4. `evict_file_cache` — best-effort page-cache eviction, because PS clause 3.e
                       says mount benchmarking is done from a cold cache and a
                       warm-cache number would overstate the result.
"""

from __future__ import annotations

import ctypes
import json
import multiprocessing as mp
import os
import platform
import socket
import sys
import threading
import time
import traceback
from dataclasses import dataclass, field, asdict
from typing import Any, Callable, Dict, List, Optional

import psutil

MiB = 1024 * 1024
GiB = 1024 * 1024 * 1024


# =============================================================================
# 1. REQUIREMENT REGISTRY
# =============================================================================
# One entry per measurable clause of SynapseFS.md. `docs/benchmark_requirements.md`
# is the prose version of this table; the two are meant to be read together. Every
# `Report.record()` call names an `req` from here, which is what lets the final
# JSON be audited clause-by-clause against the PS rather than just eyeballed.
#
#   kind : "hard"       -> violating it is a failure, full stop.
#          "measure"    -> graded quantity with no PS-stated threshold. Where a
#                          threshold appears below it is *self-imposed* and marked
#                          `self_imposed: True`, so nobody mistakes our target for
#                          the PS's.
#          "structural" -> a capability that exists or does not.

REQUIREMENTS: Dict[str, Dict[str, Any]] = {
    # ---- Module 1: Isomorphic Alignment Engine ------------------------------
    "M1.a": dict(kind="hard", clause="1.a",
                 text="Recover the correspondence between hidden neurons of two "
                      "checkpoints of the same architecture."),
    "M1.b": dict(kind="structural", clause="1.b",
                 text="Parse graph topology from an accompanying config.json; fall "
                      "back sanely when none is present."),
    "M1.c": dict(kind="hard", clause="1.c",
                 text="Correspondence covers weight rows and columns, conv channel "
                      "indices, and the matching permutation of bias and "
                      "batch-norm/layer-norm affine + running statistics."),
    "M1.d": dict(kind="hard", clause="1.d",
                 text="Where the permutation is non-unique, any functionally valid "
                      "permutation that reconstructs the target is acceptable."),
    "M1.e": dict(kind="hard", clause="1.e",
                 text="The artifact captures only the genuine functional difference "
                      "and stays small when models are semantically close, "
                      "regardless of how their neurons are indexed on disk."),
    "M1.f": dict(kind="hard", clause="1.f",
                 text="Reconstruction is byte-for-byte identical to the target "
                      ".safetensors, including all headers and metadata."),
    "M1.g": dict(kind="hard", clause="1.g",
                 text="The diff artifact is self-sufficient: it stores the "
                      "permutation mapping, so alignment is never re-inferred at "
                      "reconstruction time."),
    "M1.h": dict(kind="hard", clause="1.h",
                 text="Recognise checkpoints that are not meaningfully alignable and "
                      "report that explicitly instead of forcing a low-confidence "
                      "match."),
    "M1.i": dict(kind="hard", clause="1.i",
                 text="All Module 1 guarantees hold across meaningfully different "
                      "scales; alignment is performed out-of-core when the "
                      "checkpoint exceeds the RAM budget."),
    "EV1.a.ii": dict(kind="hard", clause="Eval 1.a.ii",
                     text="Alignment and residual generation complete within 16 GB "
                          "system RAM and 8 GB VRAM. OOM at fixture size is a fail."),
    "EV1.a.iii": dict(kind="hard", clause="Eval 1.a.iii",
                      text="fp16/bf16 checkpoints; layer pairs streamed from disk "
                           "rather than whole checkpoints loaded into memory."),
    "EV1.b": dict(kind="measure", clause="Eval 1.b",
                  text="Alignment wall-clock time on standard evaluation hardware."),
    "EV1.c": dict(kind="measure", clause="Eval 1.c",
                  text="Residual ratio: size of generated residual blocks relative "
                       "to the original checkpoint."),

    # ---- Module 2: Verifiable Storage and Lineage ---------------------------
    "M2.a": dict(kind="hard", clause="2.a",
                 text="Any tampering with any part of the stored history is reliably "
                      "detected."),
    "M2.b": dict(kind="hard", clause="2.b",
                 text="Content-addressable storage detects and rejects both accidental "
                      "bit-rot and malicious block injection from a compromised peer."),
    "M2.c": dict(kind="hard", clause="2.c",
                 text="Content addressing detects any mismatch between stored bytes "
                      "and their expected hash under the accepted lineage."),
    "M2.d": dict(kind="measure", clause="2.d",
                 text="Verifying a checkpoint's full lineage is fast even at "
                      "multi-gigabyte scale."),
    "M2.e": dict(kind="hard", clause="2.e",
                 text="Enough lineage is retained to reconstruct any previously "
                      "stored checkpoint version exactly."),
    "M2.f": dict(kind="hard", clause="2.f",
                 text="Branching is supported and any branch can be walked and "
                      "verified, not only a single linear chain."),
    "M2.g": dict(kind="structural", clause="2.g",
                 text="Two branches can be merged by reconciling their commit DAGs "
                      "(three-way or fast-forward)."),
    "M2.h": dict(kind="hard", clause="2.h",
                 text="A crash or forced kill mid-write never leaves the on-disk "
                      "history corrupted or unverifiable; on restart the system "
                      "recovers cleanly or safely refuses to proceed."),

    # ---- Module 3: Transparent Filesystem Access Layer ----------------------
    "M3.a": dict(kind="structural", clause="3.a",
                 text="Linux is the target OS for FUSE and mmap behaviour."),
    "M3.b": dict(kind="hard", clause="3.b",
                 text="The virtual mount is POSIX-compliant enough that an unmodified "
                      "safetensors loader reads it correctly."),
    "M3.c": dict(kind="structural", clause="3.c",
                 text="The mount is strictly read-only; open/read/mmap/lseek/stat/"
                      "close behave correctly."),
    "M3.d": dict(kind="hard", clause="3.d",
                 text="Requested tensor regions are reconstructed on the fly from "
                      "base + residual blocks."),
    "M3.e": dict(kind="hard", clause="3.e",
                 text="Strictly no pre-materialization: the checkpoint is never "
                      "reconstructed to disk on mount; tensors are built in RAM as "
                      "reads occur. Benchmarked from a cold page cache."),
    "M3.f": dict(kind="hard", clause="3.f",
                 text="Multiple concurrent readers all get correct data, with no "
                      "crashes and no corruption from data races."),
    "EV2.b": dict(kind="measure", clause="Eval 2.b",
                  text="mmap/read throughput and latency while dynamically "
                       "reconstructing checkpoints under load."),
    "EV2.c": dict(kind="measure", clause="Eval 2.c",
                  text="Daemon peak RSS and CPU utilisation during sustained I/O."),
    "RC": dict(kind="hard", clause="Consistency Requirement",
               text="A checkpoint restored through checkout and the same checkpoint "
                    "read through the virtual mount are byte-identical."),

    # ---- Module 4: Distributed Networking -----------------------------------
    "M4.a": dict(kind="hard", clause="4.a",
                 text="Two peers synchronise history transferring only the data "
                      "blocks the other peer does not already have."),
    "M4.b": dict(kind="hard", clause="4.b",
                 text="An interrupted sync leaves both peers recoverable; resuming "
                      "re-transfers nothing already received and corrupts nothing."),
    "M4.c": dict(kind="structural", clause="4.c",
                 text="Content-addressed block diffing is implemented in-team, not "
                      "delegated to rsync/rclone."),
    "EV4.b": dict(kind="measure", clause="Eval 4.b",
                  text="Efficiency of differential transfer during partial updates."),

    # ---- Deliverables: CLI --------------------------------------------------
    "CLI": dict(kind="structural", clause="Deliverables / CLI Binary",
                text="A binary implementing init, commit, checkout, branch, log, "
                     "verify, push, pull, serve, merge, mount and unmount."),
    "EV4.a": dict(kind="hard", clause="Eval 4.a",
                  text="CLI operations execute consistently across repository states, "
                       "including recovery after a simulated crash mid-write."),

    # ---- Beyond the PS: mechanism metrics we chose to measure ---------------
    "X.fmdelta": dict(kind="measure", clause="(introduction, problem 1)",
                      text="Ablation quantifying the IEEE-754 byte-flip problem: "
                           "FM-Delta ordered-integer mapping vs a plain byte diff."),
    "X.perm": dict(kind="measure", clause="(introduction, problem 2)",
                   text="Ablation quantifying permutation invariance: residual size "
                        "with alignment vs with alignment disabled."),
    "X.codec": dict(kind="measure", clause="Eval 5.a.ii",
                    text="Codec matrix justifying the FM++ range coder over "
                         "off-the-shelf compressors."),
    "X.hungarian": dict(kind="measure", clause="(supports Eval 1.b)",
                        text="Hungarian/Jonker-Volgenant solve time vs group size, "
                             "separated from similarity accumulation."),
    "X.chain": dict(kind="measure", clause="(supports 2.e)",
                    text="Physical checkout wall-clock vs history depth."),
    "X.amplify": dict(kind="measure", clause="(introduction)",
                      text="Repository size for an N-version history vs N full "
                           "copies, the Git-LFS/S3 baseline."),
    "X.locality": dict(kind="measure", clause="(supports 3.d)",
                       text="Fraction of the checkpoint reconstructed to serve a "
                            "single-tensor read."),
    "X.cold": dict(kind="measure", clause="(supports 3.e)",
                   text="Cold- vs warm-page-cache read throughput through the mount."),
    "X.decode": dict(kind="measure", clause="(supports 2.e / Eval 2.b)",
                     text="Reconstruction (decode) throughput, measured separately "
                          "from encode: checkout and mount latency are decode-bound "
                          "while encode is paid once per commit."),
    "X.verify": dict(kind="measure", clause="(supports 2.d)",
                     text="SHA-256 verification throughput and its scaling with "
                          "object count, backing the multi-GB extrapolation."),
}


# =============================================================================
# 2. REPORTING
# =============================================================================

@dataclass
class Check:
    """One recorded measurement, bound to the PS clause it exercises."""
    req: str
    name: str
    value: Any
    unit: str = ""
    passed: Optional[bool] = None      # None => informational, no verdict
    threshold: str = ""
    self_imposed: bool = False
    detail: str = ""
    group: str = ""

    def verdict(self) -> str:
        if self.passed is None:
            return "INFO"
        return "PASS" if self.passed else "FAIL"


class Report:
    """
    Accumulates checks and raw series, and writes a single JSON document.

    `record()` is the only way a benchmark reports anything. Forcing every number
    through a call that requires a requirement ID is deliberate: it makes it
    impossible to add a benchmark that measures something nobody asked for without
    saying which clause it serves.
    """

    def __init__(self, outdir: str):
        self.outdir = outdir
        os.makedirs(outdir, exist_ok=True)
        self.checks: List[Check] = []
        self.series: Dict[str, Any] = {}
        self.meta: Dict[str, Any] = {}
        self.errors: List[Dict[str, str]] = []
        self._group = ""

    # -- context ----------------------------------------------------------
    def group(self, name: str):
        self._group = name
        bar = "=" * 78
        print(f"\n{bar}\n== {name}\n{bar}")
        return self

    # -- recording --------------------------------------------------------
    def record(self, req: str, name: str, value: Any, unit: str = "",
               passed: Optional[bool] = None, threshold: str = "",
               self_imposed: bool = False, detail: str = "") -> Check:
        if req not in REQUIREMENTS:
            raise KeyError(f"Unknown requirement id '{req}'. Add it to REQUIREMENTS.")
        c = Check(req=req, name=name, value=value, unit=unit, passed=passed,
                  threshold=threshold, self_imposed=self_imposed, detail=detail,
                  group=self._group)
        self.checks.append(c)
        shown = f"{value:,.4g}" if isinstance(value, float) else f"{value}"
        tag = {"PASS": "[PASS]", "FAIL": "[FAIL]", "INFO": "[ .. ]"}[c.verdict()]
        line = f"  {tag} {req:<10} {name:<46} {shown} {unit}".rstrip()
        if threshold:
            line += f"   (target {threshold}{'*' if self_imposed else ''})"
        print(line)
        if detail:
            print(f"         {detail}")
        return c

    def add_series(self, key: str, data: Any):
        """Raw data for the plotting script. Never used for pass/fail."""
        self.series[key] = data

    def error(self, group: str, exc: BaseException):
        self.errors.append({"group": group, "error": f"{type(exc).__name__}: {exc}",
                            "traceback": traceback.format_exc()})
        print(f"  [ERR ] {group}: {type(exc).__name__}: {exc}")

    # -- output -----------------------------------------------------------
    def summary(self) -> Dict[str, int]:
        p = sum(1 for c in self.checks if c.passed is True)
        f = sum(1 for c in self.checks if c.passed is False)
        i = sum(1 for c in self.checks if c.passed is None)
        return {"passed": p, "failed": f, "informational": i,
                "total": len(self.checks), "errors": len(self.errors)}

    def write(self, filename: str = "results.json") -> str:
        path = os.path.join(self.outdir, filename)
        doc = {
            "meta": self.meta,
            "requirements": REQUIREMENTS,
            "checks": [asdict(c) for c in self.checks],
            "series": self.series,
            "errors": self.errors,
            "summary": self.summary(),
        }
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(doc, fh, indent=2, default=_json_default)
        return path

    def print_summary(self):
        s = self.summary()
        print("\n" + "=" * 78)
        print("SUMMARY")
        print("=" * 78)
        failures = [c for c in self.checks if c.passed is False]
        if failures:
            print("Failed checks:")
            for c in failures:
                print(f"  - {c.req:<10} {c.name}: {c.value} {c.unit} "
                      f"(target {c.threshold})")
        for e in self.errors:
            print(f"  - ERROR in {e['group']}: {e['error']}")
        print(f"\n  passed={s['passed']}  failed={s['failed']}  "
              f"informational={s['informational']}  errors={s['errors']}")
        print("  * marks a self-imposed target; the PS states no threshold there.")


def _json_default(o):
    try:
        import numpy as np
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
    except Exception:
        pass
    return str(o)


# =============================================================================
# 3. MEMORY-ACCURATE SUBPROCESS ISOLATION
# =============================================================================
# Why a subprocess at all: peak RSS is graded (Eval 1.a.ii, Eval 2.c). Measured
# in-process it would include every fixture, cache and prior benchmark the harness
# is holding, which flatters nothing and clarifies nothing. Each measured operation
# therefore runs in a freshly spawned interpreter whose only job is that operation.
#
# Why the child reports its own peak: a parent polling `memory_info().rss` every
# few milliseconds can miss a transient allocation entirely. Both Windows and Linux
# maintain an exact high-water mark for us (`PeakWorkingSetSize` / `VmHWM`), so the
# child reads that immediately before exiting. The parent's sampling loop is kept
# only for the CPU-utilisation and RSS-over-time series, never for the peak.

WORKERS: Dict[str, Callable[..., Any]] = {}


def worker(fn):
    """Register a function as runnable inside an isolated measurement subprocess."""
    WORKERS[fn.__name__] = fn
    return fn


def self_peak_memory() -> Dict[str, Optional[int]]:
    """
    This process's memory high-water marks, straight from the OS.

    `peak_rss`     - largest resident set the process ever held. On Windows this is
                     PeakWorkingSetSize; on Linux, VmHWM from /proc/self/status.
    `peak_private` - largest *private* (non-file-backed) commitment. This is the
                     number that actually answers "did the aligner load the whole
                     checkpoint into memory?", because a memory-mapped checkpoint's
                     clean file pages inflate RSS while being instantly reclaimable
                     and costing the system nothing under pressure.

    `peak_private_is_highwater` says whether `peak_private` is a true high-water mark
    or merely the value at exit. Windows maintains PeakPagefileUsage for us; Linux
    exposes no kernel high-water mark for private/USS, so there the field degrades to
    an instantaneous reading and **must not** be quoted as a peak. On Linux the
    authoritative budget figure is `peak_rss` (VmHWM), which is a genuine high-water
    mark, and the harness reports it as such.
    """
    p = psutil.Process()
    mi = p.memory_info()
    out: Dict[str, Optional[Any]] = {
        "rss_end": mi.rss,
        "peak_rss": getattr(mi, "peak_wset", None),
        "peak_private": getattr(mi, "peak_pagefile", None),
        "private_end": getattr(mi, "private", None),
        "peak_private_is_highwater": hasattr(mi, "peak_pagefile"),
    }
    if out["peak_rss"] is None:  # POSIX
        try:
            with open("/proc/self/status", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("VmHWM:"):
                        out["peak_rss"] = int(line.split()[1]) * 1024
                        break
        except OSError:
            pass
        if out["peak_rss"] is None:
            import resource
            ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            # Linux reports KiB, macOS reports bytes.
            out["peak_rss"] = ru * 1024 if sys.platform.startswith("linux") else ru
    if out["peak_private"] is None:
        try:
            out["peak_private"] = p.memory_full_info().uss
        except Exception:
            out["peak_private"] = None
    try:
        io = p.io_counters()
        out["read_bytes"] = getattr(io, "read_bytes", None)
        out["write_bytes"] = getattr(io, "write_bytes", None)
    except Exception:
        out["read_bytes"] = out["write_bytes"] = None
    ct = p.cpu_times()
    out["cpu_seconds"] = ct.user + ct.system
    return out


#: Modules the child must import before it can resolve a worker name. `spawn` gives
#: the child a fresh interpreter that imports only the module holding `_child_main`,
#: so the `@worker` registrations living elsewhere would otherwise be missing. Listed
#: rather than imported at module scope because those modules import from this one.
WORKER_MODULES = ("bench._workers", "bench._workers_ablation",
                  "bench._workers_topology")


def _child_main(conn, fn_name: str, kwargs: Dict[str, Any]):
    """Entry point of every measurement subprocess."""
    status, payload, tb = "ok", None, ""
    t0 = time.perf_counter()
    try:
        import importlib
        for mod in WORKER_MODULES:
            importlib.import_module(mod)
        payload = WORKERS[fn_name](**kwargs)
    except BaseException as exc:               # noqa: BLE001 - report, never swallow
        status, payload, tb = "err", f"{type(exc).__name__}: {exc}", traceback.format_exc()
    wall = time.perf_counter() - t0
    try:
        conn.send({"status": status, "value": payload, "traceback": tb,
                   "inner_wall_s": wall, "mem": self_peak_memory()})
    finally:
        conn.close()


@dataclass
class Isolated:
    """Result of one isolated measurement."""
    value: Any = None
    ok: bool = True
    error: str = ""
    traceback: str = ""
    wall_s: float = 0.0            # total including interpreter startup
    inner_wall_s: float = 0.0      # the operation alone
    peak_rss: int = 0
    peak_private: int = 0
    cpu_seconds: float = 0.0
    write_bytes: Optional[int] = None
    read_bytes: Optional[int] = None
    rss_series: List[float] = field(default_factory=list)
    cpu_percent_mean: float = 0.0
    peak_private_is_highwater: bool = False

    def raise_for_error(self):
        if not self.ok:
            raise RuntimeError(f"isolated worker failed: {self.error}\n{self.traceback}")


_BASELINE: Dict[str, int] = {}


def run_isolated(fn_name: str, sample: bool = False, sample_hz: float = 100.0,
                 **kwargs) -> Isolated:
    """
    Run `WORKERS[fn_name](**kwargs)` in a fresh spawned interpreter.

    `sample=True` additionally polls the child for an RSS-over-time series and mean
    CPU utilisation, which Eval 2.c asks for during sustained I/O. Sampling costs a
    little wall-clock, so it is off by default and never used for timing metrics.
    """
    ctx = mp.get_context("spawn")
    parent_conn, child_conn = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=_child_main, args=(child_conn, fn_name, kwargs),
                       daemon=False)
    t0 = time.perf_counter()
    proc.start()
    child_conn.close()

    # The receive must run on its own thread. A pipe holds only a few KiB before it
    # blocks, so a child that finishes while the parent is still inside a sampling
    # loop would wedge in `conn.send()` while the parent waits for it to exit --
    # a deadlock that only appears once sampling is switched on. Draining the pipe
    # concurrently removes the ordering dependency entirely, and is used on the
    # non-sampling path too so both paths exercise the same code.
    received: List[Any] = []

    def _drain():
        try:
            received.append(parent_conn.recv())
        except EOFError:
            pass
        except Exception:                                  # noqa: BLE001
            pass

    reader = threading.Thread(target=_drain, daemon=True)
    reader.start()

    rss_series: List[float] = []
    cpu_samples: List[float] = []
    if sample:
        try:
            ps = psutil.Process(proc.pid)
            ps.cpu_percent(None)
            interval = 1.0 / sample_hz
            while proc.is_alive():
                try:
                    rss_series.append(ps.memory_info().rss / MiB)
                    cpu_samples.append(ps.cpu_percent(None))
                except psutil.Error:
                    break
                time.sleep(interval)
        except psutil.Error:
            pass

    reader.join(3600)
    proc.join(60)
    if proc.is_alive():
        proc.terminate()
        proc.join(10)
    payload = received[0] if received else None
    wall = time.perf_counter() - t0

    if payload is None:
        return Isolated(ok=False, error="child produced no result (killed or hung)",
                        wall_s=wall)

    mem = payload["mem"]
    cpu_mean = (sum(cpu_samples) / len(cpu_samples)) if cpu_samples else 0.0
    return Isolated(
        value=payload["value"] if payload["status"] == "ok" else None,
        ok=payload["status"] == "ok",
        error="" if payload["status"] == "ok" else str(payload["value"]),
        traceback=payload["traceback"],
        wall_s=wall,
        inner_wall_s=payload["inner_wall_s"],
        peak_rss=mem.get("peak_rss") or 0,
        peak_private=mem.get("peak_private") or 0,
        cpu_seconds=mem.get("cpu_seconds") or 0.0,
        write_bytes=mem.get("write_bytes"),
        read_bytes=mem.get("read_bytes"),
        rss_series=rss_series,
        cpu_percent_mean=cpu_mean,
        peak_private_is_highwater=bool(mem.get("peak_private_is_highwater")),
    )


class BackgroundProcess:
    """
    A worker the parent intends to outlive or to kill, not to wait for.

    `run_isolated` is synchronous and would block for its full timeout on a worker
    that never returns. Two benchmarks need exactly such a worker: the peer daemon
    (PS 4.a, and the Eval 2.c "daemon peak RSS" figure needs it sampled while alive)
    and the crash-recovery victim (PS 2.h, whose whole point is being SIGKILLed
    mid-write). Both launch through here instead.

    `kill()` uses `Process.kill()`, which is `SIGKILL` on POSIX and
    `TerminateProcess` on Windows -- an unhandleable, no-cleanup termination in both
    cases. That is the correct primitive for clause 2.h, which specifies "a crash or
    forced kill", not a graceful shutdown.
    """

    def __init__(self, fn_name: str, **kwargs):
        ctx = mp.get_context("spawn")
        self._parent_conn, child_conn = ctx.Pipe(duplex=False)
        self.proc = ctx.Process(target=_child_main,
                                args=(child_conn, fn_name, kwargs), daemon=False)
        self.proc.start()
        child_conn.close()
        self.peak_rss = 0
        self._samples: List[float] = []
        self._cpu: List[float] = []

    @property
    def pid(self) -> int:
        return self.proc.pid

    def is_alive(self) -> bool:
        return self.proc.is_alive()

    def sample(self):
        """Take one RSS/CPU reading. Cheap enough to call in a polling loop."""
        try:
            ps = psutil.Process(self.proc.pid)
            rss = ps.memory_info().rss
            self.peak_rss = max(self.peak_rss, rss)
            self._samples.append(rss / MiB)
            self._cpu.append(ps.cpu_percent(None))
        except psutil.Error:
            pass

    def stats(self) -> Dict[str, Any]:
        return {"peak_rss_sampled": self.peak_rss,
                "rss_series_mib": self._samples,
                "cpu_percent_mean": (sum(self._cpu) / len(self._cpu)) if self._cpu else 0.0}

    def kill(self, grace: float = 5.0):
        if self.proc.is_alive():
            self.proc.kill()
        self.proc.join(grace)

    def terminate(self, grace: float = 5.0):
        if self.proc.is_alive():
            self.proc.terminate()
        self.proc.join(grace)
        if self.proc.is_alive():
            self.kill()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.terminate()


@worker
def w_noop() -> str:
    """Measures what a bare interpreter with SynapseFS imported already costs."""
    import synapsefs.core.artifact          # noqa: F401  (import cost is the point)
    import synapsefs.mount.virtual_reader   # noqa: F401
    import synapsefs.vcs.vcs                # noqa: F401
    return "ok"


def measure_baseline() -> Dict[str, int]:
    """
    Interpreter + torch + SynapseFS import cost.

    Every peak-RSS figure is reported twice: absolute (what the PS's 16 GB budget
    applies to) and above-baseline (what the *operation* cost, which is what tells
    you whether it streams or slurps). Without this subtraction a 4 MB fixture
    would appear to need 300 MB of RAM, which is a statement about PyTorch, not
    about SynapseFS.
    """
    global _BASELINE
    if not _BASELINE:
        runs = [run_isolated("w_noop") for _ in range(3)]
        _BASELINE = {
            "peak_rss": min(r.peak_rss for r in runs),
            "peak_private": min(r.peak_private for r in runs),
            "startup_s": min(r.wall_s for r in runs),
        }
    return _BASELINE


# =============================================================================
# 4. PAGE-CACHE EVICTION
# =============================================================================

def evict_file_cache(path: str) -> str:
    """
    Best-effort eviction of `path` from the OS page cache.

    PS clause 3.e: "Benchmarking will be tested from a cold OS page cache." A warm
    cache turns a mount read benchmark into a memcpy benchmark, so cold numbers are
    the honest ones.

    Returns a *status string*, not a boolean, and the harness prints it next to every
    number labelled "cold":

      ``"fadvise"``     - Linux, `POSIX_FADV_DONTNEED`. Drops this file's clean pages
                          without root and without disturbing anything else. Reliable.
      ``"nt-unverified"`` - Windows. Reopening with `FILE_FLAG_NO_BUFFERING` asks the
                          cache manager to purge the file's cached section, but the
                          API reports nothing about whether the purge happened, and it
                          will not happen while another handle holds the section
                          mapped. Claiming "cold" off a successful `CreateFileW` would
                          be asserting something unmeasured, so the status says so and
                          the corresponding throughput figure is labelled
                          best-effort-cold rather than cold.
      ``"missing"`` / ``"failed"`` / ``"unsupported"`` - no eviction happened.
    """
    if not os.path.exists(path):
        return "missing"
    if hasattr(os, "posix_fadvise"):
        try:
            fd = os.open(path, os.O_RDONLY)
            try:
                os.fsync(fd)
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
            return "fadvise"
        except OSError:
            return "failed"
    if os.name == "nt":
        try:
            GENERIC_READ = 0x80000000
            FILE_SHARE_READ = 0x00000001
            FILE_SHARE_WRITE = 0x00000002
            OPEN_EXISTING = 3
            FILE_FLAG_NO_BUFFERING = 0x20000000
            FILE_FLAG_WRITE_THROUGH = 0x80000000
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.CreateFileW.restype = ctypes.c_void_p
            handle = k32.CreateFileW(
                ctypes.c_wchar_p(os.path.abspath(path)), GENERIC_READ,
                FILE_SHARE_READ | FILE_SHARE_WRITE, None, OPEN_EXISTING,
                FILE_FLAG_NO_BUFFERING | FILE_FLAG_WRITE_THROUGH, None)
            if handle in (None, 0) or handle == ctypes.c_void_p(-1).value:
                return "failed"
            k32.CloseHandle(ctypes.c_void_p(handle))
            return "nt-unverified"
        except Exception:                                  # noqa: BLE001
            return "failed"
    return "unsupported"


#: Statuses under which a measurement may honestly be labelled "cold".
COLD_CACHE_TRUSTED = ("fadvise",)


# =============================================================================
# 5. SMALL UTILITIES
# =============================================================================

def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def dir_size(path: str) -> int:
    total = 0
    for root, _dirs, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total


def file_inventory(path: str) -> Dict[str, int]:
    """path -> size, for detecting files a benchmark was not supposed to create."""
    inv: Dict[str, int] = {}
    for root, _dirs, files in os.walk(path):
        for f in files:
            fp = os.path.join(root, f)
            try:
                inv[fp] = os.path.getsize(fp)
            except OSError:
                pass
    return inv


def percentile(values: List[float], q: float) -> float:
    if not values:
        return float("nan")
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(round((q / 100.0) * (len(s) - 1)))))
    return s[idx]


def environment_meta() -> Dict[str, Any]:
    import torch
    vm = psutil.virtual_memory()
    meta = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cpu_logical": psutil.cpu_count(),
        "cpu_physical": psutil.cpu_count(logical=False),
        "ram_total_bytes": vm.total,
        "ram_available_bytes": vm.available,
        "cuda_available": torch.cuda.is_available(),
        "ps_ram_budget_bytes": 16 * GiB,
        "ps_vram_budget_bytes": 8 * GiB,
    }
    if torch.cuda.is_available():
        meta["cuda_device"] = torch.cuda.get_device_name(0)
        meta["vram_total_bytes"] = torch.cuda.get_device_properties(0).total_memory
    try:
        from synapsefs.core import range_coder_ext  # noqa: F401
        meta["range_coder_ext"] = "built (AOT)"
    except Exception as exc:
        meta["range_coder_ext"] = f"unavailable: {exc}"
    for mod in ("safetensors", "zstandard", "fuse"):
        try:
            __import__(mod)
            meta[f"has_{mod}"] = True
        except Exception:
            meta[f"has_{mod}"] = False
    return meta
