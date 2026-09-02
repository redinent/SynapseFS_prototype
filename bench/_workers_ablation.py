"""
Ablation and codec-comparison workers.

These answer "why is the system built this way?" rather than "does it meet the
clause?", which is what Eval 5.a.ii grades and what a reviewer asks in Q&A. Kept
apart from `_workers.py` because they are the only workers that deliberately run
*worse* configurations of SynapseFS in order to measure what each mechanism buys.
"""

from __future__ import annotations

import os
import sys
import time
from typing import Any, Dict, List

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from bench._harness import worker              # noqa: E402


def _xor_bytes(a: bytes, b: bytes) -> bytes:
    import numpy as np
    n = min(len(a), len(b))
    return (np.frombuffer(a[:n], dtype=np.uint8)
            ^ np.frombuffer(b[:n], dtype=np.uint8)).tobytes()


def _prepare_aligned_pairs(base: str, target: str, max_tensors: int = 0):
    """
    Align `target` onto `base` and return the aligned tensor pairs.

    Shared by both ablations so they operate on byte-identical inputs: any
    difference in the numbers below is then attributable to the encoding under test
    and to nothing else.
    """
    from synapsefs.alignment.engine import (align_models_pcd_streaming,
                                            apply_permutation_to_tensor,
                                            build_axis_group_index)
    from synapsefs.io.safetensors_stream import LazySafetensorsReader
    from synapsefs.parser.topology import (find_config_for_checkpoint,
                                           infer_permutation_groups, load_config,
                                           parse_safetensors_header)

    shapes = parse_safetensors_header(target)
    config = load_config(find_config_for_checkpoint(target))
    groups = infer_permutation_groups(shapes, config=config)
    perms, metrics = align_models_pcd_streaming(base, target, groups,
                                                strict_alignable=False)
    axis_index = build_axis_group_index(groups)

    pairs = []
    with LazySafetensorsReader(base, drop_pages_after_read=True) as rb, \
         LazySafetensorsReader(target, drop_pages_after_read=True) as rt:
        shapes_map = rt.get_shapes()
        names = rt.get_tensor_names()
        if max_tensors:
            # Largest tensors first. On any of these architectures the weight
            # matrices carry essentially all the bytes, while lzma over a few
            # hundred bias values would dominate runtime and move no ratio.
            def numel(n: str) -> int:
                total = 1
                for d in shapes_map[n]:
                    total *= d
                return total
            names = sorted(names, key=numel, reverse=True)[:max_tensors]

        for name in names:
            t_base = rb.get_tensor(name).clone()
            t_target = rt.get_tensor(name).clone()
            t_aligned = t_target.clone()
            for axis in (0, 1):
                key = (name, axis)
                if key in axis_index:
                    gid, block = axis_index[key]
                    t_aligned = apply_permutation_to_tensor(t_aligned, perms[gid],
                                                            axis, block)
            pairs.append((name, t_base, t_target, t_aligned.contiguous()))
    return pairs, metrics


def _raw_bytes(t) -> bytes:
    import torch
    t = t.contiguous()
    if t.dtype == torch.bfloat16:
        return t.view(torch.int16).numpy().tobytes()
    return t.numpy().tobytes()


@worker
def w_ablation(base: str, target: str, method: str = "fmpp",
               max_tensors: int = 8) -> Dict[str, Any]:
    """
    Remove one mechanism at a time, holding everything else constant.

    The PS introduction names two reasons naive diffing of checkpoints fails. Both
    are measured here on the same tensors in the same process, so neither comparison
    is confounded by a fixture or codec difference.

    Problem 1 -- IEEE-754 byte churn (`X.fmdelta`). Three encodings of the *aligned*
    pair, so the permutation variable is held fixed:

      ``store_only``   lzma over the target's raw bytes: no delta at all. This is the
                       Git-LFS / S3 baseline the PS opens with, given the benefit of
                       generic compression, and it is the number every other column
                       has to beat to justify existing.
      ``naive_bytes``  lzma over the byte-wise XOR of target and base -- what a plain
                       binary differ sees. A numerically tiny weight update flips
                       exponent and sign bits, so the "difference" is high-entropy
                       and compresses badly. That is the claim; this measures it.
      ``fm_delta``     the shipped path: map both operands to monotonically-ordered
                       integers, subtract, entropy-code. Small weight changes become
                       small integers clustered at zero.

    Problem 2 -- permutation invariance (`X.perm`). ``unaligned`` applies the same
    FM-Delta and the same entropy coder with the recovered permutation *not* applied.
    It is exactly what this system would produce with Module 1 deleted, so it is the
    honest cost of skipping alignment rather than a strawman baseline.
    """
    import lzma

    from synapsefs.core.compression import (RAW_PASSTHROUGH_METHOD, compress_residual,
                                            is_delta_codeable)

    t0 = time.perf_counter()
    pairs, metrics = _prepare_aligned_pairs(base, target, max_tensors)
    align_s = time.perf_counter() - t0

    totals = {"raw": 0, "store_only": 0, "naive_bytes": 0,
              "fm_delta": 0, "unaligned": 0}
    per_tensor: List[Dict[str, Any]] = []

    for name, t_base, t_target, t_aligned in pairs:
        codec = method if is_delta_codeable(t_target.dtype) else RAW_PASSTHROUGH_METHOD
        a_raw, b_raw = _raw_bytes(t_aligned), _raw_bytes(t_base)
        entry = {
            "name": name,
            "raw": t_target.numel() * t_target.element_size(),
            "store_only": len(lzma.compress(a_raw, preset=6)),
            "naive_bytes": len(lzma.compress(_xor_bytes(a_raw, b_raw), preset=6)),
            "fm_delta": len(compress_residual(t_aligned, t_base, method=codec)),
            "unaligned": len(compress_residual(t_target, t_base, method=codec)),
        }
        for k in totals:
            totals[k] += entry[k]
        per_tensor.append(entry)

    raw_total = totals["raw"] or 1
    return {
        "method": method,
        "align_seconds": align_s,
        "correlation_after": float(metrics.get("correlation", 0.0)),
        "tensors": len(per_tensor),
        "totals": totals,
        "ratios": {k: totals[k] / raw_total
                   for k in ("store_only", "naive_bytes", "fm_delta", "unaligned")},
        "per_tensor": per_tensor,
    }


@worker
def w_codec_matrix(base: str, target: str, methods: List[str],
                   max_tensors: int = 6) -> Dict[str, Any]:
    """
    Encode and decode the same aligned residuals under every candidate codec.

    Eval 5.a.ii asks teams to justify "the specific alignment approximation or
    compression scheme used over alternative approaches". This is the table that
    justification rests on: ratio, encode MB/s and decode MB/s for the C++ FM++ range
    coder against its byte-grouped variants and against stock lzma / zlib / zstd.

    Round-trip exactness is checked per codec and reported as `lossless`. A codec
    that loses a single bit is disqualified by PS 1.f no matter how good its ratio
    is, so a ratio without that flag beside it would be meaningless.
    """
    import torch

    from synapsefs.core.compression import (compress_residual, decompress_residual,
                                            is_delta_codeable)

    pairs, _metrics = _prepare_aligned_pairs(base, target, max_tensors)
    pairs = [p for p in pairs if is_delta_codeable(p[2].dtype)]
    raw_total = sum(t.numel() * t.element_size() for _n, _b, t, _a in pairs)

    results: Dict[str, Any] = {}
    for m in methods:
        try:
            enc_bytes, enc_s, dec_s, exact = 0, 0.0, 0.0, True
            for _name, t_base, _t_target, t_aligned in pairs:
                t0 = time.perf_counter()
                blob = compress_residual(t_aligned, t_base, method=m)
                enc_s += time.perf_counter() - t0
                t0 = time.perf_counter()
                back = decompress_residual(blob, t_base, method=m)
                dec_s += time.perf_counter() - t0
                enc_bytes += len(blob)
                exact = exact and bool(torch.equal(back, t_aligned))
            mb = raw_total / (1024 * 1024)
            results[m] = {
                "available": True,
                "bytes": enc_bytes,
                "ratio": enc_bytes / raw_total if raw_total else 0.0,
                "encode_s": enc_s,
                "decode_s": dec_s,
                "encode_mb_s": mb / enc_s if enc_s > 0 else 0.0,
                "decode_mb_s": mb / dec_s if dec_s > 0 else 0.0,
                "lossless": exact,
            }
        except Exception as exc:                           # noqa: BLE001
            # A missing optional dependency (zstandard) or an unbuilt C++ extension
            # is a legitimate outcome to record, not a reason to abort the sweep.
            results[m] = {"available": False,
                          "error": f"{type(exc).__name__}: {exc}"}
    return {"raw_bytes": raw_total, "tensors": len(pairs), "codecs": results}


@worker
def w_hungarian_scaling(sizes: List[int], repeats: int = 3) -> Dict[str, Any]:
    """
    Cost of the linear assignment solve alone, as a function of group size.

    Alignment wall-clock (Eval 1.b) is the sum of two terms with different scaling:
    accumulating the similarity matrix is O(n^2 d) in the layer width and the feature
    dimension, while the Jonker-Volgenant solve is O(n^3) in the width alone.
    Reporting only the total leaves it unknowable which one will dominate at 7B.
    This isolates the solve on synthetic matrices of known size so the exponent can
    be fitted directly.
    """
    import torch

    from synapsefs.alignment.hungarian.align import align_hungarian

    out = []
    for n in sizes:
        g = torch.Generator().manual_seed(n)
        best = float("inf")
        for _ in range(repeats):
            m = torch.randn(n, n, generator=g)
            t0 = time.perf_counter()
            align_hungarian(-m, maximize=False)
            best = min(best, time.perf_counter() - t0)
        out.append({"n": n, "seconds": best})
    return {"points": out}
