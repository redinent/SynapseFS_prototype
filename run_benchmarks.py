#!/usr/bin/env python3
"""
SynapseFS benchmark suite.

Measures every metric and constraint the Problem Statement (`SynapseFS.md`) states
or implies. `docs/benchmark_requirements.md` is the clause-by-clause extraction this
suite is built against; `bench/_harness.py::REQUIREMENTS` is the same table in code,
and every measurement below is bound to one of its IDs. The output is a single
`results.json` that can be audited line by line against the PS, plus a console
summary that says PASS / FAIL / INFO per check.

    python run_benchmarks.py                       # default sweep
    python run_benchmarks.py --quick               # smoke run, ~minutes
    python run_benchmarks.py --scales tiny,small,50M,100M
    python run_benchmarks.py --groups alignment,mount
    python run_benchmarks.py --clean               # delete scratch fixtures first

Reading the results:

  PASS/FAIL   a threshold was applied. Thresholds marked with `*` are self-imposed:
              the PS grades that quantity but states no number, so the suite picks
              one (usually the system's own internal decision boundary) and says so.
  INFO        a measured quantity with no meaningful pass/fail line.

Two honesty notes that matter when reading any run:

  * Peak memory is the OS high-water mark read by the measured process itself, not a
    sampled maximum, so it cannot miss a transient spike. It is reported both
    absolutely (against the PS's 16 GB budget) and above an interpreter baseline
    measured in the same way (against the "does it stream?" question).
  * Cold-cache figures are labelled with how the cache was actually dropped. On
    Linux that is `posix_fadvise` and the label is "cold". Elsewhere eviction is
    best-effort and unverifiable, and the label says so rather than claiming a cold
    read that may not have been one.
"""

from __future__ import annotations

import os
os.environ["MALLOC_ARENA_MAX"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import argparse
import shutil
import sys
import time

_REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from bench import bench_alignment, bench_mount, bench_network, bench_storage
from bench._context import Ctx
from bench._fixtures import SCALES, build_fixture_set
from bench._harness import (GiB, MiB, Report, environment_meta, measure_baseline)
import bench._workers            # noqa: F401  (registers the isolated workers)
import bench._workers_ablation   # noqa: F401
import bench._workers_topology   # noqa: F401

GROUPS = {
    "alignment": bench_alignment.run_all,
    "storage": bench_storage.run_all,
    "mount": bench_mount.run_all,
    "network": bench_network.run_all,
}

#: Default sweep. `tiny` proves correctness cheaply on both architectures, `small`
#: and `50M` carry the scaling claim within a runtime someone will actually wait
#: for. The PS evaluates 50M-7B; `--scales` opens up 100M and 500M, and the
#: extrapolation to 7B is reported explicitly from measured throughput rather than
#: silently assumed.
DEFAULT_SCALES = ["tiny", "small", "50M"]
#: `mlp` and `cnn` are the Problem Statement's mandatory architectures. `cnn_seq`
#: and `resnet` are in the default sweep too, but their thresholds are reported rather
#: than enforced (see MANDATORY_ARCHS in bench/bench_alignment.py): `resnet` carries
#: the skip connections the PS clarification declares optional, and `cnn_seq` carries
#: the nn.Sequential naming convention. Running them is the point -- their numbers are
#: how the report says where the topology parser's coverage actually ends.
DEFAULT_ARCHS = ["mlp", "cnn", "cnn_seq", "resnet"]


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Benchmark SynapseFS against every requirement in SynapseFS.md",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--outdir", default="benchmark_results",
                   help="where results.json is written (default: benchmark_results)")
    p.add_argument("--workdir", default="bench_work",
                   help="scratch space for fixtures, repositories and "
                        "reconstructions (default: bench_work)")
    p.add_argument("--scales", default=",".join(DEFAULT_SCALES),
                   help=f"comma-separated, from {list(SCALES)}")
    p.add_argument("--archs", default=",".join(DEFAULT_ARCHS),
                   help="comma-separated, from mlp,cnn,cnn_seq,resnet")
    p.add_argument("--groups", default="all",
                   help=f"comma-separated, from {list(GROUPS)} or 'all'")
    p.add_argument("--quick", action="store_true",
                   help="fewer scales, shorter loops; for smoke-testing the harness")
    p.add_argument("--clean", action="store_true",
                   help="delete the scratch directory before running")
    p.add_argument("--regenerate-fixtures", action="store_true",
                   help="rebuild fixtures even if they already exist")
    p.add_argument("--python", default=sys.executable,
                   help="interpreter used to drive the CLI subprocess benchmarks")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)

    scales = [s for s in args.scales.split(",") if s.strip()]
    archs = [a for a in args.archs.split(",") if a.strip()]
    if args.quick:
        scales = scales[:1] or ["tiny"]
    unknown = [s for s in scales if s not in SCALES]
    if unknown:
        print(f"error: unknown scale(s) {unknown}; choose from {list(SCALES)}")
        return 2

    groups = list(GROUPS) if args.groups == "all" else \
        [g.strip() for g in args.groups.split(",") if g.strip()]
    unknown = [g for g in groups if g not in GROUPS]
    if unknown:
        print(f"error: unknown group(s) {unknown}; choose from {list(GROUPS)}")
        return 2

    workdir = os.path.abspath(args.workdir)
    if args.clean and os.path.exists(workdir):
        shutil.rmtree(workdir, ignore_errors=True)
    os.makedirs(workdir, exist_ok=True)

    report = Report(os.path.abspath(args.outdir))
    started = time.time()

    print("=" * 78)
    print("SynapseFS benchmark suite")
    print("=" * 78)
    meta = environment_meta()
    meta.update({"scales": scales, "archs": archs, "groups": groups,
                 "quick": args.quick, "workdir": workdir})
    for k in ("platform", "python", "torch", "cpu_logical", "cpu_physical",
              "cuda_available", "range_coder_ext"):
        print(f"  {k:<20} {meta[k]}")
    print(f"  {'ram_total':<20} {meta['ram_total_bytes'] / GiB:.1f} GiB "
          f"(PS budget 16 GiB)")

    # The C++ range coder is not optional for a meaningful compression benchmark.
    # Without it `get_range_coder()` fails and the codebase silently falls back to
    # lzma inside SynapseVCS.commit's broad except, producing a green run that never
    # exercised the shipped codec. Say so loudly rather than quietly measuring the
    # wrong thing.
    if not str(meta["range_coder_ext"]).startswith("built"):
        print("\n  !! WARNING: the FM++ C++ range coder is NOT built.")
        print("     `pip install -e .` first. Without it the default 'fmpp' codec")
        print("     is unavailable, SynapseVCS.commit falls back to storing full")
        print("     blobs, and the compression numbers below will not reflect the")
        print("     shipped system.\n")

    print("\n  measuring interpreter baseline (3 runs) ...", flush=True)
    baseline = measure_baseline()
    print(f"  baseline peak RSS {baseline['peak_rss'] / MiB:.1f} MiB, "
          f"startup {baseline['startup_s']:.1f}s per isolated measurement")
    meta["baseline"] = baseline

    print("\n  preparing fixtures ...", flush=True)
    fixtures = {}
    for arch in archs:
        for scale in scales:
            fx = build_fixture_set(workdir, arch, scale,
                                   force=args.regenerate_fixtures)
            fixtures[(arch, scale)] = fx
            print(f"    {fx.label():<16} {fx.total_params:>13,} params  "
                  f"{fx.size_bytes / MiB:>8.1f} MiB  "
                  f"config={'yes' if fx.config else 'no'}")
    meta["fixtures"] = {f"{a}/{s}": {"params": f.total_params,
                                     "bytes": f.size_bytes}
                        for (a, s), f in fixtures.items()}
    report.meta = meta

    ctx = Ctx(report=report, workdir=workdir, outdir=report.outdir, archs=archs,
              scales=scales, fixtures=fixtures, baseline=baseline,
              quick=args.quick, python=args.python)

    # Order is load-bearing. `storage` builds the repository and history that
    # `mount` and `network` then measure against, so that the Consistency
    # Requirement compares checkout and mount output for the *same* commit rather
    # than for two independently produced artifacts.
    order = [g for g in ("alignment", "storage", "mount", "network") if g in groups]
    for name in order:
        try:
            GROUPS[name](ctx)
        except Exception as exc:                           # noqa: BLE001
            report.error(name, exc)

    meta["elapsed_seconds"] = time.time() - started
    report.meta = meta
    path = report.write()
    report.print_summary()
    print(f"\n  elapsed {meta['elapsed_seconds'] / 60:.1f} min")
    print(f"  results -> {path}")
    print(f"  next    -> python generate_latex_graphs.py --results {path}")

    s = report.summary()
    return 1 if (s["failed"] or s["errors"]) else 0


if __name__ == "__main__":
    sys.exit(main())
