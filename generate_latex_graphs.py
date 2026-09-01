#!/usr/bin/env python3
"""
Turn `benchmark_results/results.json` into publication-quality figures.

    python generate_latex_graphs.py                          # PDF + PNG + CSV
    python generate_latex_graphs.py --format pdf,pgf         # add PGF for \\input
    python generate_latex_graphs.py --results path/to.json --outdir figures

Every figure is emitted three ways, because a figure in a paper has three jobs:

  `.pdf`  vector, for `\\includegraphics`. The default.
  `.pgf`  optional; typeset by LaTeX itself so the figure's fonts match the body
          text exactly. Use it when the document is already in Computer Modern.
  `.csv`  the underlying numbers. Several slots in the validated palette sit below
          3:1 contrast on white, and the accessibility rule for that is "ship
          visible labels or a table view" - so bars carry direct value labels *and*
          every figure ships its table.

Design decisions that are deliberate rather than defaults:

  * **Serif type, matching a paper body.** `mathtext` is set to Computer Modern so
    inline maths in axis labels does not clash with the surrounding document.
  * **No dual-axis charts anywhere.** Where two quantities of different scale
    belong together they become two stacked panels sharing an x-axis, never two
    y-scales on one frame - a dual axis lets the author imply any correlation they
    like by rescaling.
  * **Hatch textures on every bar.** Systems papers get printed and photocopied in
    greyscale, and reviewers have colour-vision deficiencies. Texture carries the
    series identity when hue cannot.
  * **A fixed categorical order.** Colours are assigned per entity, once, from a
    palette validated for colour-blind separation (worst all-pairs CVD dE 9.2,
    normal-vision 16.3) - not cycled per chart, so "aligned" is the same colour in
    every figure it appears in.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from typing import Any, Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                                    # noqa: E402
from matplotlib.ticker import FuncFormatter                       # noqa: E402

MiB = 1024 * 1024
GiB = 1024 * 1024 * 1024

# --------------------------------------------------------------------------
# Palette. Fixed order, validated - do not cycle, do not reorder per chart.
# --------------------------------------------------------------------------
BLUE = "#2a78d6"      # slot 1 - the shipped SynapseFS path
ORANGE = "#eb6834"    # slot 2 - the baseline being beaten
AQUA = "#1baf7a"      # slot 3
VIOLET = "#4a3aa7"    # slot 4
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#8a8a85"
GRID = "#dcdcd8"

#: Hatches, in the same fixed order as the hues, so texture and colour agree.
HATCH = ["", "///", "...", "xxx", "\\\\\\"]

#: Single- and double-column widths for a typical two-column paper, in inches.
COL_W = 3.45
WIDE_W = 7.0


def setup_style():
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "Nimbus Roman",
                       "CMU Serif"],
        "mathtext.fontset": "cm",
        "font.size": 8.5,
        "axes.titlesize": 9,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5,
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "lines.linewidth": 1.4,
        "lines.markersize": 4.0,
        "patch.linewidth": 0.5,
        "hatch.linewidth": 0.5,
        "legend.frameon": False,
        "legend.handlelength": 1.4,
        "legend.columnspacing": 1.1,
        "legend.borderaxespad": 0.3,
        "axes.grid": False,
        "figure.autolayout": False,
        "pdf.fonttype": 42,          # embed TrueType, not Type-3: many venues require it
        "ps.fonttype": 42,
    })


def finish(ax, ylabel: str = "", xlabel: str = "", ygrid: bool = True,
           title: str = ""):
    """Recessive frame: grid behind the marks, only the axes that carry meaning."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if ygrid:
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=GRID, linewidth=0.5)
    if ylabel:
        ax.set_ylabel(ylabel)
    if xlabel:
        ax.set_xlabel(xlabel)
    if title:
        ax.set_title(title, color=INK, pad=6)


class Figures:
    """Emits each figure in every requested format plus its data table."""

    def __init__(self, outdir: str, formats: Sequence[str]):
        self.outdir = outdir
        self.formats = list(formats)
        self.written: List[Dict[str, Any]] = []
        os.makedirs(outdir, exist_ok=True)

    def save(self, fig, name: str, caption: str, rows: Optional[List[Dict]] = None,
             columns: Optional[List[str]] = None):
        paths = []
        for fmt in self.formats:
            p = os.path.join(self.outdir, f"{name}.{fmt}")
            try:
                fig.savefig(p, format=fmt)
                paths.append(p)
            except Exception as exc:                       # noqa: BLE001
                print(f"    ! {name}.{fmt}: {type(exc).__name__}: {exc}")
        # Always a PNG too: something has to be openable without a TeX toolchain.
        if "png" not in self.formats:
            p = os.path.join(self.outdir, f"{name}.png")
            fig.savefig(p, format="png")
            paths.append(p)
        plt.close(fig)

        if rows:
            cols = columns or sorted({k for r in rows for k in r})
            csv_path = os.path.join(self.outdir, f"{name}.csv")
            with open(csv_path, "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
                w.writeheader()
                w.writerows(rows)
            paths.append(csv_path)

        self.written.append({"name": name, "caption": caption, "paths": paths})
        print(f"    + {name}  ({len(paths)} files)")

    def skip(self, name: str, why: str):
        print(f"    - {name}: skipped ({why})")


def bar_labels(ax, bars, fmt="{:.1f}", rotate: bool = False, pad: float = 2.0):
    """
    Direct value labels on every bar.

    Not decoration: the palette validator flags one slot as below 3:1 contrast on a
    white surface, and the accessibility rule for that case is visible labels or a
    table view. These are the visible labels.
    """
    for b in bars:
        h = b.get_height()
        if h is None or (isinstance(h, float) and math.isnan(h)):
            continue
        ax.annotate(fmt.format(h), (b.get_x() + b.get_width() / 2, h),
                    textcoords="offset points", xytext=(0, pad), ha="center",
                    va="bottom", fontsize=6.5, color=INK2,
                    rotation=90 if rotate else 0)


def mib(x) -> float:
    return (x or 0) / MiB


# ==========================================================================
# FIGURE 1 - Alignment quality: before vs after Hungarian matching
# ==========================================================================

def fig_alignment_quality(fx: Figures, series: Dict[str, Any]):
    data = series.get("alignment_quality") or []
    if not data:
        return fx.skip("fig_alignment_quality", "no alignment_quality series")

    labels = [d["label"] for d in data]
    before = [d["correlation_before"] for d in data]
    after = [d["correlation_after"] for d in data]
    acc = [d["permutation_accuracy"] * 100 for d in data]
    n = len(labels)
    x = list(range(n))
    w = 0.38

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(WIDE_W, 3.9), sharex=True,
        gridspec_kw={"height_ratios": [1.5, 1.0], "hspace": 0.18})

    b1 = ax1.bar([i - w / 2 for i in x], before, w, label="Before alignment",
                 color=ORANGE, hatch=HATCH[1], edgecolor="white")
    b2 = ax1.bar([i + w / 2 for i in x], after, w, label="After alignment",
                 color=BLUE, hatch=HATCH[0], edgecolor="white")
    bar_labels(ax1, b1, "{:.3f}")
    bar_labels(ax1, b2, "{:.3f}")
    ax1.axhline(0.40, color=MUTED, linewidth=0.8, linestyle=(0, (4, 3)))
    ax1.annotate("confidence gate (0.40)", (n - 0.45, 0.40),
                 textcoords="offset points", xytext=(0, 4), ha="right",
                 fontsize=6.5, color=MUTED)
    ax1.set_ylim(0, 1.18)
    finish(ax1, ylabel="Normalised correlation")
    ax1.legend(ncol=2, loc="upper left", bbox_to_anchor=(0, 1.02))

    b3 = ax2.bar(x, acc, 0.55, color=AQUA, hatch=HATCH[2], edgecolor="white")
    bar_labels(ax2, b3, "{:.1f}")
    ax2.set_ylim(0, 118)
    finish(ax2, ylabel="Permutation\nrecovery (%)", xlabel="")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=0 if n <= 5 else 25,
                        ha="center" if n <= 5 else "right")

    rows = [{"fixture": d["label"], "correlation_before": d["correlation_before"],
             "correlation_after": d["correlation_after"],
             "permutation_accuracy_pct": d["permutation_accuracy"] * 100,
             "l2_before": d["l2_before"], "l2_after": d["l2_after"],
             "l2_reduction_pct": d["l2_reduction_pct"],
             "pcd_iterations": d["iterations"]} for d in data]
    fx.save(fig, "fig_alignment_quality",
            "Alignment quality before and after permutation coordinate descent.",
            rows)


# ==========================================================================
# FIGURE 2 - Residual ratio by variant
# ==========================================================================

VARIANT_STYLE = {
    "finetuned": ("Drift only", BLUE, HATCH[0]),
    "permuted": ("Relabelling only", AQUA, HATCH[2]),
    "finetuned_permuted": ("Drift + relabelling", VIOLET, HATCH[3]),
}


def fig_compression_ratio(fx: Figures, series: Dict[str, Any], meta: Dict):
    data = series.get("artifact_ratios") or []
    if not data:
        return fx.skip("fig_compression_ratio", "no artifact_ratios series")

    fixtures, order = {}, []
    for d in data:
        key = f"{d['arch']}/{d['scale']}"
        if key not in fixtures:
            fixtures[key] = {}
            order.append(key)
        fixtures[key][d["variant"]] = d

    variants = [v for v in VARIANT_STYLE if any(v in f for f in fixtures.values())]
    n, m = len(order), len(variants)
    w = 0.8 / max(1, m)
    fig, ax = plt.subplots(figsize=(WIDE_W, 2.9))

    for j, var in enumerate(variants):
        label, color, hatch = VARIANT_STYLE[var]
        vals = [fixtures[k].get(var, {}).get("artifact_ratio", float("nan")) * 100
                for k in order]
        xs = [i - 0.4 + w / 2 + j * w for i in range(n)]
        bars = ax.bar(xs, vals, w * 0.9, label=label, color=color, hatch=hatch,
                      edgecolor="white")
        bar_labels(ax, bars, "{:.1f}")

    ax.axhline(100, color=MUTED, linewidth=0.8)
    ax.annotate("storing a full copy", (n - 0.55, 100), textcoords="offset points",
                xytext=(0, 3), ha="right", fontsize=6.5, color=MUTED)
    ax.axhline(70, color=ORANGE, linewidth=0.8, linestyle=(0, (4, 3)))
    ax.annotate("re-anchor threshold (70%)", (-0.45, 70),
                textcoords="offset points", xytext=(0, 3), ha="left",
                fontsize=6.5, color=ORANGE)
    ax.set_xticks(range(n))
    ax.set_xticklabels(order)
    ax.set_ylim(0, 118)
    finish(ax, ylabel="Artifact size (% of checkpoint)")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.16))

    rows = [{"fixture": f"{d['arch']}/{d['scale']}", "variant": d["variant"],
             "checkpoint_MiB": mib(d["checkpoint_bytes"]),
             "artifact_MiB": mib(d["artifact_bytes"]),
             "artifact_ratio_pct": d["artifact_ratio"] * 100,
             "payload_ratio_pct": d["payload_ratio"] * 100,
             "encode_MiB_s": d["encode_mb_s"], "decode_MiB_s": d["decode_mb_s"],
             "byte_exact": d["sha_match"]} for d in data]
    fx.save(fig, "fig_compression_ratio",
            "Residual ratio by kind of difference between the two checkpoints.",
            rows)


# ==========================================================================
# FIGURE 3 - Peak RSS: naive baseline vs SynapseFS
# ==========================================================================

def fig_peak_rss(fx: Figures, series: Dict[str, Any], meta: Dict):
    """
    Two panels, because "what the OS reported" and "what the algorithm requires" are
    different claims and only one of them is portable.

    Upper: measured peak resident set. Authoritative for the 16 GiB budget, but on a
    host without `mmap.madvise` it is inflated for both variants by mapped pages the
    kernel was asked to drop and could not be.

    Lower: the same comparison as arithmetic over the algorithm. The in-memory variant
    must hold both checkpoints plus the working copy it mutates; the streaming variant
    holds one float32 tensor pair plus one group's similarity matrix. Neither number
    depends on an operating system, which is why the verdict rests here.
    """
    data = series.get("alignment_scaling") or []
    if not data:
        return fx.skip("fig_peak_rss", "no alignment_scaling series")

    data = sorted(data, key=lambda d: d["checkpoint_bytes"])
    labels = [d["label"] for d in data]
    # Measured, wherever the in-memory variant actually ran; otherwise the arithmetic
    # three-copy figure, and the CSV records which of the two each point is.
    naive, measured_flags = [], []
    for d in data:
        m = d.get("in_memory_peak_rss_bytes")
        naive.append((m if m else 3 * d["checkpoint_bytes"]) / MiB)
        measured_flags.append(bool(m))
    got = [d["peak_rss_bytes"] / MiB for d in data]
    above = [d["peak_rss_above_baseline_bytes"] / MiB for d in data]
    n = len(labels)
    x = list(range(n))

    has_struct = any(d.get("working_set_bound_bytes") for d in data)
    nrows = 2 if has_struct else 1
    fig, axes = plt.subplots(nrows, 1, figsize=(WIDE_W, 4.6 if has_struct else 3.0),
                             sharex=True, squeeze=False,
                             gridspec_kw={"hspace": 0.16})
    ax = axes[0][0]

    w = 0.27
    all_measured = all(measured_flags)
    naive_label = ("In-memory alignment (measured)" if all_measured
                   else "In-memory alignment (measured, or $3\\times$ checkpoint)")
    b1 = ax.bar([i - w for i in x], naive, w, label=naive_label, color=ORANGE,
                hatch=HATCH[1], edgecolor="white")
    b2 = ax.bar(x, got, w, label="SynapseFS streaming, measured peak RSS", color=BLUE,
                hatch=HATCH[0], edgecolor="white")
    b3 = ax.bar([i + w for i in x], above, w,
                label="SynapseFS streaming, above interpreter baseline", color=AQUA,
                hatch=HATCH[2], edgecolor="white")
    for bars in (b1, b2, b3):
        bar_labels(ax, bars, "{:.0f}", rotate=True, pad=3)

    budget = 16 * GiB / MiB
    ax.axhline(budget, color=VIOLET, linewidth=1.0, linestyle=(0, (5, 3)))
    ax.annotate("16 GiB evaluation budget (PS Eval 1.a.ii)", (n - 0.5, budget),
                textcoords="offset points", xytext=(0, -11), ha="right", va="top",
                fontsize=6.5, color=VIOLET)
    ax.set_yscale("log")
    ax.set_ylim(top=budget * 2.6)
    finish(ax, ylabel="Measured peak RSS\n(MiB, log)")
    ax.legend(ncol=1, loc="upper left", fontsize=6.8)

    if has_struct:
        ax2 = axes[1][0]
        pair = [(d.get("resident_pair_bytes") or 0) / MiB for d in data]
        bound = [(d.get("working_set_bound_bytes") or 0) / MiB for d in data]
        w2 = 0.36
        c1 = ax2.bar([i - w2 / 2 for i in x], pair, w2,
                     label="In-memory: both checkpoints + working copy", color=ORANGE,
                     hatch=HATCH[1], edgecolor="white")
        c2 = ax2.bar([i + w2 / 2 for i in x], bound, w2,
                     label="Streaming: one tensor pair + one similarity matrix",
                     color=BLUE, hatch=HATCH[0], edgecolor="white")
        bar_labels(ax2, c1, "{:.0f}", rotate=True, pad=3)
        bar_labels(ax2, c2, "{:.1f}", rotate=True, pad=3)
        ax2.set_yscale("log")
        ax2.set_ylim(top=max(pair) * 12 if pair else 1)
        finish(ax2, ylabel="Required working set\n(MiB, log)")
        ax2.legend(ncol=1, loc="upper left", fontsize=6.8)
        ax2.set_xticks(x)
        ax2.set_xticklabels(labels)
    else:
        ax.set_xticks(x)
        ax.set_xticklabels(labels)

    rows = [{"fixture": d["label"], "params": d["params"],
             "checkpoint_MiB": mib(d["checkpoint_bytes"]),
             "peak_rss_MiB": mib(d["peak_rss_bytes"]),
             "peak_rss_above_baseline_MiB": mib(d["peak_rss_above_baseline_bytes"]),
             "baseline_MiB": mib(d["baseline_rss_bytes"]),
             "in_memory_peak_rss_MiB": mib(d.get("in_memory_peak_rss_bytes")),
             "in_memory_measured": bool(d.get("in_memory_peak_rss_bytes")),
             "in_memory_estimate_MiB": 3 * mib(d["checkpoint_bytes"]),
             "resident_pair_MiB": mib(d.get("resident_pair_bytes")),
             "working_set_bound_MiB": mib(d.get("working_set_bound_bytes")),
             "largest_group_size": d.get("largest_group_size"),
             "align_seconds": d["align_seconds"],
             "in_memory_align_seconds": d.get("in_memory_align_seconds")}
            for d in data]
    fx.save(fig, "fig_peak_rss",
            "Memory cost of out-of-core alignment: measured peak resident set "
            "against the in-memory variant and the evaluation budget (upper), and "
            "the working set each variant structurally requires (lower).", rows)


# ==========================================================================
# FIGURE 4 - Mechanism ablation
# ==========================================================================

ABLATION_STYLE = [
    ("store_only", "Store the version\n(lzma, no delta)", ORANGE, HATCH[1]),
    ("naive_bytes", "Byte-XOR delta\n(binary differ)", VIOLET, HATCH[3]),
    ("unaligned", "FM-Delta,\nno alignment", AQUA, HATCH[2]),
    ("fm_delta", "FM-Delta +\nalignment", BLUE, HATCH[0]),
]


def fig_ablation(fx: Figures, series: Dict[str, Any]):
    data = series.get("ablations") or []
    if not data:
        return fx.skip("fig_ablation", "no ablations series")

    fig, axes = plt.subplots(1, len(data), figsize=(WIDE_W, 2.8), sharey=True,
                             squeeze=False)
    rows = []
    for ax, d in zip(axes[0], data):
        vals = [d["ratios"].get(k, float("nan")) * 100 for k, _l, _c, _h in
                ABLATION_STYLE]
        for i, (key, _label, color, hatch) in enumerate(ABLATION_STYLE):
            b = ax.bar([i], [vals[i]], 0.68, color=color, hatch=hatch,
                       edgecolor="white")
            bar_labels(ax, b, "{:.1f}")
            rows.append({"fixture": d["label"], "encoding": key,
                         "ratio_pct": vals[i],
                         "bytes": d["totals"].get(key), "raw_bytes":
                             d["totals"].get("raw")})
        ax.set_xticks(range(len(ABLATION_STYLE)))
        ax.set_xticklabels([l for _k, l, _c, _h in ABLATION_STYLE], fontsize=6.5)
        ax.set_ylim(0, 118)
        finish(ax, ylabel="Stored size (% of raw tensors)" if ax is axes[0][0]
               else "", title=d["label"])
    fx.save(fig, "fig_ablation",
            "Contribution of each mechanism, measured by removing it.", rows,
            ["fixture", "encoding", "ratio_pct", "bytes", "raw_bytes"])


# ==========================================================================
# FIGURE 5 - Codec comparison
# ==========================================================================

def fig_codec(fx: Figures, series: Dict[str, Any]):
    m = series.get("codec_matrix") or {}
    codecs = {k: v for k, v in (m.get("codecs") or {}).items()
              if v.get("available")}
    if not codecs:
        return fx.skip("fig_codec", "no available codecs in codec_matrix")

    order = sorted(codecs, key=lambda k: codecs[k]["ratio"])
    ratios = [codecs[k]["ratio"] * 100 for k in order]
    dec = [codecs[k]["decode_mb_s"] for k in order]
    enc = [codecs[k]["encode_mb_s"] for k in order]
    colors = [BLUE if k == "fmpp" else MUTED for k in order]
    hatches = [HATCH[0] if k == "fmpp" else HATCH[1] for k in order]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(COL_W * 1.55, 3.6), sharex=True,
                                   gridspec_kw={"hspace": 0.15})
    b = ax1.bar(range(len(order)), ratios, 0.62, color=colors, hatch=hatches,
                edgecolor="white")
    bar_labels(ax1, b, "{:.1f}")
    finish(ax1, ylabel="Residual ratio (%)")
    ax1.set_ylim(0, max(ratios) * 1.22)

    x = list(range(len(order)))
    w = 0.3
    b1 = ax2.bar([i - w / 2 for i in x], enc, w, label="encode", color=AQUA,
                 hatch=HATCH[2], edgecolor="white")
    b2 = ax2.bar([i + w / 2 for i in x], dec, w, label="decode", color=VIOLET,
                 hatch=HATCH[3], edgecolor="white")
    bar_labels(ax2, b1, "{:.0f}", rotate=True, pad=3)
    bar_labels(ax2, b2, "{:.0f}", rotate=True, pad=3)
    ax2.set_xticks(x)
    ax2.set_xticklabels(order, rotation=20, ha="right")
    ax2.set_yscale("log")
    finish(ax2, ylabel="Throughput (MiB/s, log)")
    ax2.legend(ncol=2, loc="upper left")

    rows = [{"codec": k, "ratio_pct": codecs[k]["ratio"] * 100,
             "encode_MiB_s": codecs[k]["encode_mb_s"],
             "decode_MiB_s": codecs[k]["decode_mb_s"],
             "lossless": codecs[k]["lossless"], "bytes": codecs[k]["bytes"]}
            for k in order]
    fx.save(fig, "fig_codec",
            "Residual ratio and throughput for every codec the system can use.",
            rows, ["codec", "ratio_pct", "encode_MiB_s", "decode_MiB_s",
                   "lossless", "bytes"])


# ==========================================================================
# FIGURE 6 - Scaling: time and memory against checkpoint size
# ==========================================================================

def fig_scaling(fx: Figures, series: Dict[str, Any]):
    data = series.get("alignment_scaling") or []
    if len(data) < 2:
        return fx.skip("fig_scaling", "need >=2 scales")

    data = sorted(data, key=lambda d: d["checkpoint_bytes"])
    xs = [d["checkpoint_bytes"] / MiB for d in data]
    ts = [d["align_seconds"] for d in data]
    ms = [d["peak_rss_above_baseline_bytes"] / MiB for d in data]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(COL_W * 1.55, 3.8), sharex=True,
                                   gridspec_kw={"hspace": 0.14})
    ax1.plot(xs, ts, marker="o", color=BLUE, label="Alignment wall-clock")
    for xv, tv, d in zip(xs, ts, data):
        ax1.annotate(d["label"], (xv, tv), textcoords="offset points",
                     xytext=(4, -8), fontsize=6.5, color=INK2)
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    finish(ax1, ylabel="Seconds (log)")
    ax1.legend(loc="upper left")

    ax2.plot(xs, ms, marker="s", color=AQUA, label="Peak RSS above baseline")
    ax2.plot(xs, xs, color=ORANGE, linestyle=(0, (4, 3)),
             label="$y=x$: whole-checkpoint loading")
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    finish(ax2, ylabel="MiB (log)", xlabel="Checkpoint size (MiB, log)")
    ax2.legend(loc="upper left")

    rows = [{"fixture": d["label"], "checkpoint_MiB": mib(d["checkpoint_bytes"]),
             "params": d["params"], "align_seconds": d["align_seconds"],
             "seconds_per_GB": d["seconds_per_gb"],
             "rss_above_baseline_MiB": mib(d["peak_rss_above_baseline_bytes"]),
             "pcd_iterations": d["iterations"]} for d in data]
    fx.save(fig, "fig_scaling",
            "Alignment time and memory growth against checkpoint size.", rows)


# ==========================================================================
# FIGURE 7 - Mount throughput and latency
# ==========================================================================

def fig_mount(fx: Figures, series: Dict[str, Any]):
    tp = series.get("mount_throughput") or []
    lat = series.get("mount_latency") or {}
    if not tp:
        return fx.skip("fig_mount", "no mount_throughput series")

    blocks = sorted({r["block"] for r in tp})
    cold = [next((r["mb_per_s"] for r in tp if r["block"] == b and r["cold"]), 0)
            for b in blocks]
    warm = [next((r["mb_per_s"] for r in tp if r["block"] == b and not r["cold"]), 0)
            for b in blocks]
    status = tp[0].get("cache_status", "")
    cold_label = ("Cold page cache" if status == "fadvise"
                  else f"Cold, best effort ({status})")

    ncols = 2 if lat else 1
    fig, axes = plt.subplots(1, ncols, figsize=(WIDE_W if lat else COL_W * 1.6, 2.7),
                             squeeze=False)
    ax = axes[0][0]
    x = list(range(len(blocks)))
    w = 0.36
    b1 = ax.bar([i - w / 2 for i in x], cold, w, label=cold_label, color=ORANGE,
                hatch=HATCH[1], edgecolor="white")
    b2 = ax.bar([i + w / 2 for i in x], warm, w, label="Warm page cache",
                color=BLUE, hatch=HATCH[0], edgecolor="white")
    bar_labels(ax, b1, "{:.1f}")
    bar_labels(ax, b2, "{:.1f}")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{b // 1024} KiB" for b in blocks])
    finish(ax, ylabel="Read throughput (MiB/s)", xlabel="Request size")
    ax.legend(ncol=1, loc="upper left", fontsize=7)

    rows = [{"block_bytes": r["block"], "cold": r["cold"],
             "cache_status": r.get("cache_status"), "MiB_s": r["mb_per_s"],
             "seconds": r["seconds"], "bytes": r["bytes"],
             "peak_rss_MiB": mib(r["peak_rss_bytes"])} for r in tp]

    if lat:
        ax2 = axes[0][1]
        phases = ["first_touch", "cached"]
        pct = ["p50_ms", "p95_ms", "p99_ms"]
        w2 = 0.36
        for j, ph in enumerate(phases):
            vals = [lat[ph][p] for p in pct]
            xs = [i - w2 / 2 + j * w2 for i in range(len(pct))]
            color = ORANGE if ph == "first_touch" else BLUE
            hatch = HATCH[1] if ph == "first_touch" else HATCH[0]
            bb = ax2.bar(xs, vals, w2 * 0.92,
                         label="First touch (decompresses)" if j == 0
                         else "Cached (LRU hit)", color=color, hatch=hatch,
                         edgecolor="white")
            bar_labels(ax2, bb, "{:.3f}", rotate=True, pad=3)
            for p in pct:
                rows.append({"phase": ph, "percentile": p, "ms": lat[ph][p]})
        ax2.set_xticks(range(len(pct)))
        ax2.set_xticklabels([p.replace("_ms", "") for p in pct])
        ax2.set_yscale("log")
        finish(ax2, ylabel=f"{lat['read_size'] // 1024} KiB random read (ms, log)",
               xlabel="Percentile")
        ax2.legend(ncol=1, loc="upper left", fontsize=7)

    fx.save(fig, "fig_mount",
            "Virtual-mount read throughput and random-read latency.", rows,
            ["block_bytes", "cold", "cache_status", "MiB_s", "seconds", "bytes",
             "peak_rss_MiB", "phase", "percentile", "ms"])


# ==========================================================================
# FIGURE 8 - Storage amplification and checkout cost against history depth
# ==========================================================================

def fig_storage(fx: Figures, series: Dict[str, Any]):
    commits = series.get("history_commits") or []
    checkouts = series.get("history_checkouts") or []
    if not commits:
        return fx.skip("fig_storage", "no history_commits series")

    revs = [c["revision"] for c in commits]
    cum_full, cum_repo, acc_f, acc_r = [], [], 0, 0
    for c in commits:
        acc_f += c["checkpoint_bytes"] / MiB
        acc_r += c["stored_bytes"] / MiB
        cum_full.append(acc_f)
        cum_repo.append(acc_r)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(COL_W * 1.6, 3.8), sharex=True,
                                   gridspec_kw={"hspace": 0.14})
    ax1.plot(revs, cum_full, marker="o", color=ORANGE, linestyle=(0, (4, 3)),
             label="One full copy per version (Git LFS / S3)")
    ax1.plot(revs, cum_repo, marker="s", color=BLUE, label="SynapseFS objects")
    ax1.annotate(f"${cum_full[-1] / max(cum_repo[-1], 1e-9):.1f}\\times$ smaller",
                 (revs[-1], cum_repo[-1]), textcoords="offset points",
                 xytext=(-6, 10), ha="right", fontsize=7, color=BLUE)
    finish(ax1, ylabel="Cumulative stored (MiB)")
    ax1.legend(loc="upper left", fontsize=7)

    if checkouts:
        cr = [c["revision"] for c in checkouts]
        cs = [c["seconds"] for c in checkouts]
        deltas = [c["blob_type"] == "syndiff" for c in checkouts]
        ax2.plot(cr, cs, marker="o", color=AQUA, label="Physical checkout")
        for r, s, is_delta in zip(cr, cs, deltas):
            if not is_delta:
                ax2.plot([r], [s], marker="D", color=ORANGE, markersize=5,
                         linestyle="none")
        ax2.plot([], [], marker="D", color=ORANGE, linestyle="none",
                 label="stored as a full blob (anchor)")
        ax2.set_ylim(0, max(cs) * 1.35 if cs else 1)
        finish(ax2, ylabel="Seconds", xlabel="Revision")
        ax2.legend(loc="upper left", fontsize=7)
    ax2.set_xticks(revs)

    rows = [{"revision": c["revision"], "blob_type": c["blob_type"],
             "checkpoint_MiB": mib(c["checkpoint_bytes"]),
             "stored_MiB": mib(c["stored_bytes"]),
             "commit_seconds": c["seconds"],
             "checkout_seconds": next((k["seconds"] for k in checkouts
                                       if k["revision"] == c["revision"]), None),
             "checkout_MiB_s": next((k["mb_per_s"] for k in checkouts
                                     if k["revision"] == c["revision"]), None)}
            for c in commits]
    fx.save(fig, "fig_storage",
            "Cumulative repository size and physical checkout cost against "
            "history depth.", rows)


# ==========================================================================
# FIGURE 9 - Differential transfer
# ==========================================================================

PHASE_LABEL = {"cold_clone": "Cold clone", "repeat": "Repeat sync",
               "incremental": "After one\nnew revision", "resume": "Resume after\ninterrupt",
               "push": "Push"}


def fig_sync(fx: Figures, series: Dict[str, Any]):
    data = series.get("sync") or []
    if not data:
        return fx.skip("fig_sync", "no sync series")

    phases = [d for d in data if d.get("transferred_bytes") is not None]
    labels = [PHASE_LABEL.get(d["phase"], d["phase"]) for d in phases]
    byts = [max(d["transferred_bytes"] / MiB, 0.0) for d in phases]
    objs = [d.get("transferred_objects") or 0 for d in phases]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(COL_W * 1.6, 3.5), sharex=True,
                                   gridspec_kw={"hspace": 0.14})
    colors = [ORANGE if d["phase"] == "cold_clone" else BLUE for d in phases]
    hatches = [HATCH[1] if d["phase"] == "cold_clone" else HATCH[0] for d in phases]
    b = ax1.bar(range(len(phases)), byts, 0.6, color=colors, hatch=hatches,
                edgecolor="white")
    bar_labels(ax1, b, "{:.2f}")
    finish(ax1, ylabel="Transferred (MiB)")
    ax1.set_ylim(0, max(byts) * 1.25 if max(byts) else 1)

    b2 = ax2.bar(range(len(phases)), objs, 0.6, color=colors, hatch=hatches,
                 edgecolor="white")
    bar_labels(ax2, b2, "{:.0f}")
    ax2.set_xticks(range(len(phases)))
    ax2.set_xticklabels(labels, fontsize=6.8)
    ax2.set_ylim(0, max(objs) * 1.3 if max(objs) else 1)
    finish(ax2, ylabel="Objects moved")

    rows = [{"phase": d["phase"], "transferred_objects": d.get("transferred_objects"),
             "total_objects": d.get("total_objects"),
             "transferred_MiB": mib(d.get("transferred_bytes")),
             "seconds": d.get("seconds"), "MiB_s": d.get("mb_per_s")}
            for d in phases]
    fx.save(fig, "fig_sync",
            "Bytes and objects crossing the wire at each stage of peer "
            "synchronisation.", rows)


# ==========================================================================
# FIGURE 10 - Assignment-solver scaling
# ==========================================================================

def fig_hungarian(fx: Figures, series: Dict[str, Any]):
    pts = series.get("hungarian_scaling") or []
    if len(pts) < 2:
        return fx.skip("fig_hungarian", "need >=2 points")
    ns = [p["n"] for p in pts]
    ts = [p["seconds"] * 1000 for p in pts]

    fig, ax = plt.subplots(figsize=(COL_W * 1.4, 2.4))
    ax.plot(ns, ts, marker="o", color=BLUE, label="Jonker-Volgenant solve")
    ref = [ts[0] * (n / ns[0]) ** 3 for n in ns]
    ax.plot(ns, ref, color=ORANGE, linestyle=(0, (4, 3)),
            label="$O(n^{3})$ reference")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{int(v)}"))
    ax.set_xticks(ns)
    finish(ax, ylabel="Solve time (ms, log)", xlabel="Permutation group size $n$")
    ax.legend(loc="upper left", fontsize=7)
    fx.save(fig, "fig_hungarian",
            "Cost of the linear assignment solve against permutation group size.",
            [{"n": p["n"], "milliseconds": p["seconds"] * 1000} for p in pts])


# ==========================================================================
# FIGURE 11 - Concurrent readers
# ==========================================================================

def fig_concurrency(fx: Figures, series: Dict[str, Any]):
    data = series.get("mount_concurrency") or []
    if not data:
        return fx.skip("fig_concurrency", "no mount_concurrency series")
    data = sorted(data, key=lambda d: d["threads"])
    th = [d["threads"] for d in data]
    mbs = [d["aggregate_mb_per_s"] for d in data]

    fig, ax = plt.subplots(figsize=(COL_W * 1.4, 2.3))
    b = ax.bar(range(len(th)), mbs, 0.55,
               color=[BLUE if d["ok"] else ORANGE for d in data],
               hatch=[HATCH[0] if d["ok"] else HATCH[1] for d in data],
               edgecolor="white")
    bar_labels(ax, b, "{:.0f}")
    for i, d in enumerate(data):
        ax.annotate("all bytes\ncorrect" if d["ok"] else f"{d['errors']} errors",
                    (i, 0), textcoords="offset points", xytext=(0, 6),
                    ha="center", fontsize=6.2,
                    color="white" if d["ok"] else INK)
    ax.set_xticks(range(len(th)))
    ax.set_xticklabels([str(t) for t in th])
    ax.set_ylim(0, max(mbs) * 1.25 if mbs else 1)
    finish(ax, ylabel="Aggregate read (MiB/s)", xlabel="Concurrent reader threads")
    fx.save(fig, "fig_concurrency",
            "Aggregate throughput and correctness under concurrent readers.",
            [{"threads": d["threads"], "aggregate_MiB_s": d["aggregate_mb_per_s"],
              "reads": d["reads"], "byte_errors": d["errors"], "ok": d["ok"]}
             for d in data])


# ==========================================================================
# Requirement-verdict table (LaTeX)
# ==========================================================================

# ==========================================================================
# FIGURE 12 - Topology source vs alignment quality
# ==========================================================================

SOURCE_STYLE = {
    "config": ("Complete config.json", BLUE, HATCH[0]),
    "shapes": ("Name/shape heuristic", AQUA, HATCH[2]),
    "config_no_flatten": ("config.json without the flatten node", ORANGE, HATCH[1]),
}


def fig_topology(fx: Figures, series):
    data = series.get("topology_matrix") or []
    if not data:
        return fx.skip("fig_topology", "no topology_matrix series")

    archs, byarch = [], {}
    for d in data:
        if d["arch"] not in byarch:
            byarch[d["arch"]] = {}
            archs.append(d["arch"])
        byarch[d["arch"]][d["source"]] = d

    sources = [k for k in SOURCE_STYLE
               if any(k in v for v in byarch.values())]
    n, m = len(archs), len(sources)
    w = 0.8 / max(1, m)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(WIDE_W, 3.9), sharex=True,
                                   gridspec_kw={"height_ratios": [1.4, 1.0],
                                                "hspace": 0.16})
    for j, src in enumerate(sources):
        label, color, hatch = SOURCE_STYLE[src]
        corr = [byarch[a].get(src, {}).get("correlation", float("nan"))
                for a in archs]
        blocked = [byarch[a].get(src, {}).get("blocked_axes", float("nan"))
                   for a in archs]
        xs = [i - 0.4 + w / 2 + j * w for i in range(n)]
        b = ax1.bar(xs, corr, w * 0.9, label=label, color=color, hatch=hatch,
                    edgecolor="white")
        bar_labels(ax1, b, "{:.3f}", rotate=True, pad=3)
        b2 = ax2.bar(xs, blocked, w * 0.9, color=color, hatch=hatch,
                     edgecolor="white")
        bar_labels(ax2, b2, "{:.0f}")

    # The gate is identified in the legend rather than by an in-plot annotation.
    # Every bar is either well above 0.4 or well below it, which leaves no reliably
    # empty band for a text label: above the line it collides with the tall bars,
    # below it the label disappears behind them. A legend entry cannot collide.
    ax1.axhline(0.40, color=MUTED, linewidth=0.9, linestyle=(0, (4, 3)),
                label="Confidence gate (0.40): below this, refused")
    ax1.set_ylim(0, 1.30)
    finish(ax1, ylabel="Post-alignment\ncorrelation")
    ax1.legend(ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.01), fontsize=7)

    ax2.set_xticks(range(n))
    ax2.set_xticklabels(archs)
    top = max([v for a in archs for src in sources
               for v in [byarch[a].get(src, {}).get("blocked_axes", 0)]] + [1])
    ax2.set_ylim(0, top * 1.6)
    finish(ax2, ylabel="Blocked axes\n(flatten links)")

    rows = [{"arch": d["arch"], "scale": d["scale"], "source": d["source"],
             "correlation": d["correlation"], "groups": d["groups"],
             "total_axes": d["total_axes"], "blocked_axes": d["blocked_axes"],
             "norm_covered": d["norm_covered"], "norm_params": d["norm_params"],
             "would_pass_gate": d["would_pass_gate"],
             "l2_residual_ratio": d["l2_residual_ratio"]} for d in data]
    fx.save(fig, "fig_topology",
            "Alignment quality by the source the permutation grouping was derived "
            "from, and the number of blocked (flatten) axis links each source "
            "recovers.", rows)


# Requirement-verdict table (LaTeX)
# ==========================================================================


def _tex_escape(s: str) -> str:
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"),
                 ("$", r"\$"), ("#", r"\#"), ("_", r"\_"), ("{", r"\{"),
                 ("}", r"\}"), ("~", r"\textasciitilde{}"),
                 ("^", r"\textasciicircum{}")):
        s = s.replace(a, b)
    return s


def write_requirement_table(outdir: str, doc: Dict[str, Any]):
    """
    One row per requirement: how many checks, how many passed, the verdict.

    This is the table that lets a reader confirm the figures are not a curated
    subset - every clause in the extraction appears, including the ones that only
    produced informational measurements.
    """
    reqs = doc.get("requirements", {})
    by_req: Dict[str, Dict[str, int]] = {}
    for c in doc.get("checks", []):
        d = by_req.setdefault(c["req"], {"pass": 0, "fail": 0, "info": 0})
        if c["passed"] is True:
            d["pass"] += 1
        elif c["passed"] is False:
            d["fail"] += 1
        else:
            d["info"] += 1

    lines = [
        "% Auto-generated by generate_latex_graphs.py -- do not edit by hand.",
        r"\begin{table}[t]", r"  \centering", r"  \small",
        r"  \caption{Requirement coverage. Every measurable clause of the problem",
        r"           statement, the number of checks taken against it, and the",
        r"           verdict. \emph{info} marks measured quantities for which the",
        r"           problem statement states no threshold.}",
        r"  \label{tab:requirements}",
        r"  \begin{tabular}{@{}llrrrl@{}}", r"    \toprule",
        r"    ID & Clause & Pass & Fail & Info & Verdict \\", r"    \midrule",
    ]
    for rid, meta in reqs.items():
        d = by_req.get(rid)
        if not d:
            continue
        verdict = (r"\textbf{FAIL}" if d["fail"] else
                   ("pass" if d["pass"] else "measured"))
        lines.append(f"    {_tex_escape(rid)} & {_tex_escape(meta['clause'])} & "
                     f"{d['pass']} & {d['fail']} & {d['info']} & {verdict} \\\\")
    s = doc.get("summary", {})
    lines += [
        r"    \midrule",
        f"    \\textbf{{Total}} & & {s.get('passed', 0)} & {s.get('failed', 0)} & "
        f"{s.get('informational', 0)} & \\\\",
        r"    \bottomrule", r"  \end{tabular}", r"\end{table}", "",
    ]
    path = os.path.join(outdir, "tab_requirements.tex")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    print(f"    + tab_requirements.tex ({len(by_req)} requirements)")


def write_figure_includes(outdir: str, figs: Figures):
    """A ready-to-\\input file of figure environments, in reading order."""
    lines = ["% Auto-generated by generate_latex_graphs.py.",
             "% \\input{figures/figures.tex}, or copy individual blocks.", ""]
    for f in figs.written:
        lines += [
            r"\begin{figure}[t]", r"  \centering",
            f"  \\includegraphics[width=\\linewidth]{{figures/{f['name']}.pdf}}",
            f"  \\caption{{{_tex_escape(f['caption'])}}}",
            f"  \\label{{fig:{f['name'].replace('fig_', '')}}}",
            r"\end{figure}", "",
        ]
    path = os.path.join(outdir, "figures.tex")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    print(f"    + figures.tex ({len(figs.written)} figure environments)")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Generate LaTeX-ready figures from benchmark results")
    ap.add_argument("--results", default="benchmark_results/results.json")
    ap.add_argument("--outdir", default="benchmark_results/figures")
    ap.add_argument("--format", default="pdf",
                    help="comma-separated: pdf, pgf, png, svg (default: pdf)")
    args = ap.parse_args(argv)

    if not os.path.exists(args.results):
        print(f"error: {args.results} not found. Run run_benchmarks.py first.")
        return 2
    with open(args.results, encoding="utf-8") as fh:
        doc = json.load(fh)

    formats = [f.strip() for f in args.format.split(",") if f.strip()]
    if "pgf" in formats:
        # PGF asks LaTeX to typeset the figure, so its text matches the document's
        # fonts exactly. It needs a working TeX installation at *compile* time.
        matplotlib.rcParams.update({"pgf.texsystem": "pdflatex",
                                    "pgf.rcfonts": False})

    setup_style()
    # Axis labels contain LaTeX-style escapes (%, \\times) which mathtext handles
    # without a TeX installation; usetex would need one and is not assumed.
    series = doc.get("series", {})
    meta = doc.get("meta", {})

    print("=" * 78)
    print("Generating figures")
    print("=" * 78)
    print(f"  results  {args.results}")
    print(f"  outdir   {args.outdir}")
    print(f"  formats  {', '.join(formats)}")
    print(f"  measured {meta.get('platform', '?')}")
    print()

    fx = Figures(args.outdir, formats)
    for fn, kwargs in (
        (fig_alignment_quality, {}),
        (fig_compression_ratio, {"meta": meta}),
        (fig_peak_rss, {"meta": meta}),
        (fig_ablation, {}),
        (fig_codec, {}),
        (fig_scaling, {}),
        (fig_mount, {}),
        (fig_storage, {}),
        (fig_sync, {}),
        (fig_hungarian, {}),
        (fig_concurrency, {}),
        (fig_topology, {}),
    ):
        try:
            fn(fx, series, **kwargs)
        except Exception as exc:                           # noqa: BLE001
            import traceback
            print(f"    ! {fn.__name__}: {type(exc).__name__}: {exc}")
            traceback.print_exc(limit=3)

    write_requirement_table(args.outdir, doc)
    write_figure_includes(args.outdir, fx)

    print(f"\n  {len(fx.written)} figures -> {args.outdir}")
    print("  explanations for each figure: docs/benchmark_figures.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
