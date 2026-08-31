#!/usr/bin/env python3
"""
Before/after measurement for the conv -> flatten -> linear alignment fix (audit H1).

Builds the architecture described by `References/cnn_sample_config.json`, produces a
function-preserving permutation of the 16-channel conv group (the one whose output crosses
the flatten), and measures alignment quality and artifact size in two modes:

  legacy  -- the pre-fix topology: axes behind a flatten are simply not linked, which is
             reproduced by stripping every blocked axis from the inferred groups.
  fixed   -- current behaviour: the classifier's input axis is linked as a block axis.

Usage:  python3 benchmark_flatten_fix.py
"""

import contextlib
import os
import tempfile

import torch

import synapsefs.core.artifact as artifact_mod
from synapsefs.alignment.engine import align_models_pcd
from synapsefs.parser.topology import infer_permutation_groups

from tests.test_flatten_alignment import (
    CONV2_CHANNELS,
    SPATIAL,
    cnn_state_dict,
    permute_conv2_function_preserving,
    residual_ratio,
    write_safetensors,
)

SEED = 15


def strip_blocked_axes(groups):
    """Reproduces the pre-fix topology: a flattened axis was never part of any group."""
    for g in groups:
        g.axes = [ax for ax in g.axes if ax.block_size == 1]
    return groups


def legacy_infer(tensor_shapes, config=None):
    return strip_blocked_axes(infer_permutation_groups(tensor_shapes, config))


@contextlib.contextmanager
def legacy_topology():
    """Patches both the encode and decode paths so the legacy pipeline stays self-consistent."""
    original = artifact_mod.infer_permutation_groups
    artifact_mod.infer_permutation_groups = legacy_infer
    try:
        yield
    finally:
        artifact_mod.infer_permutation_groups = original


def measure(mode, method="fmpp"):
    _, base = cnn_state_dict(seed=SEED, dtype=torch.float16)
    perm = torch.randperm(CONV2_CHANNELS, generator=torch.Generator().manual_seed(99))
    target = permute_conv2_function_preserving(base, perm)

    shapes = {k: tuple(v.shape) for k, v in base.items()}
    groups = infer_permutation_groups(shapes)
    if mode == "legacy":
        groups = strip_blocked_axes(groups)

    aligned, _, metrics = align_models_pcd(base, target, groups, max_iters=10)

    row = {
        "mode": mode,
        "method": method,
        "correlation": metrics["correlation"],
        "l2_reduction_pct": metrics["l2_reduction_pct"],
        "residual_before": residual_ratio(base, target),
        "residual_after": residual_ratio(base, aligned),
    }

    with tempfile.TemporaryDirectory() as tmp:
        base_path = write_safetensors(base, os.path.join(tmp, "base.safetensors"))
        target_path = write_safetensors(target, os.path.join(tmp, "target.safetensors"))
        diff_path = os.path.join(tmp, "d.syndiff")
        out_path = os.path.join(tmp, "out.safetensors")

        ctx = legacy_topology() if mode == "legacy" else contextlib.nullcontext()
        with ctx:
            # strict_alignable=False so the legacy row can be *measured* rather than
            # rejected: the artifact-size gate (audit H2) now refuses to emit the
            # 108.9%-of-target artifact the legacy topology produces.
            art = artifact_mod.create_diff_artifact(
                base_path, target_path, diff_path, method=method,
                config_path=False, strict_alignable=False
            )
            artifact_mod.apply_diff_artifact(base_path, diff_path, out_path)

        raw = os.path.getsize(target_path)
        row["payload_ratio_pct"] = art["compression_ratio_pct"]
        row["artifact_ratio"] = art["artifact_ratio"]
        row["syndiff_bytes"] = os.path.getsize(diff_path)
        row["target_bytes"] = raw
        row["syndiff_vs_target_pct"] = 100.0 * row["syndiff_bytes"] / raw
        with open(target_path, "rb") as f_t, open(out_path, "rb") as f_o:
            row["byte_exact"] = f_t.read() == f_o.read()

    return row


def main():
    print(f"architecture: cnn_sample_config.json  (conv 3->8, bn, conv 8->16, bn, "
          f"flatten, linear {CONV2_CHANNELS * SPATIAL}->10), fp16")
    print(f"permuted group: conv-2, {CONV2_CHANNELS} channels, crosses the flatten "
          f"({SPATIAL} spatial slots per channel)\n")

    widths = (6, 7, 8, 8, 12, 11, 9, 16, 10)
    hdr = ("mode", "codec", "corr", "L2 red %", "resid before", "resid after",
           "payload %", "syndiff/target %", "byte-exact")
    print("| {:6} | {:7} | {:8} | {:8} | {:12} | {:11} | {:9} | {:16} | {:10} |".format(*hdr))
    print("|" + "|".join("-" * (w + 2) for w in widths) + "|")

    by_method = {}
    for method in ("fmpp", "lzma"):
        rows = [measure("legacy", method), measure("fixed", method)]
        by_method[method] = rows
        for r in rows:
            print("| {:6} | {:7} | {:8.4f} | {:8.2f} | {:12.4f} | {:11.4f} | {:9.2f} | {:16.2f} | {:10} |".format(
                r["mode"], r["method"], r["correlation"], r["l2_reduction_pct"],
                r["residual_before"], r["residual_after"], r["payload_ratio_pct"],
                r["syndiff_vs_target_pct"], str(r["byte_exact"]),
            ))

    print(f"\ntarget checkpoint: {by_method['fmpp'][1]['target_bytes']} B")
    print("gate (audit H2): create_diff_artifact rejects an artifact above 100% of the "
          "target;\n  rows above are measured with strict_alignable=False. Verdicts:")
    for method, rows in by_method.items():
        for r in rows:
            verdict = "REJECTED" if r["artifact_ratio"] > 1.0 else "accepted"
            print(f"  {r['mode']:6} {method:5} artifact {r['artifact_ratio'] * 100:6.2f}% "
                  f"of target -> {verdict}")
    for method, (legacy, fixed) in by_method.items():
        print(f"{method:6} syndiff: legacy {legacy['syndiff_bytes']} B -> fixed "
              f"{fixed['syndiff_bytes']} B  "
              f"({legacy['syndiff_bytes'] / fixed['syndiff_bytes']:.2f}x smaller)")


if __name__ == "__main__":
    main()
