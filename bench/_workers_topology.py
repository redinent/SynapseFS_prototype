"""
Topology-parser workers.

`parser/topology.py` is where all architecture knowledge lives, and it is the layer
most likely to be silently wrong: it is regex on tensor names plus shape matching,
with an optional `config.json` overriding both. Every permutation the engine recovers
is only as good as the grouping it was given, and a dropped axis does not raise --
it produces a plausible-looking permutation that reconstructs the wrong tensor.

So the grouping is measured directly, across the cross product of the things that can
vary: which architecture, and which source the topology came from.
"""

from __future__ import annotations

import os
import sys
import time
from typing import Any, Dict, Optional

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from bench._harness import worker              # noqa: E402


@worker
def w_topology_matrix(base: str, target: str,
                      sources: Dict[str, Optional[str]]) -> Dict[str, Any]:
    """
    Align the same checkpoint pair once per topology source and report what changed.

    `sources` maps a label to a `config.json` path, or to None for the shape-only
    heuristic. Each entry produces the resulting group structure *and* the alignment
    quality it leads to, because the two together are what make a grouping defect
    legible: a dropped axis shows up as one fewer blocked axis in the structure and as
    collapsed correlation in the outcome, and neither alone would be conclusive.

    Also reported per source is whether the confidence gate would have refused the
    diff. That is the property that decides whether a topology defect is a safety
    problem or merely a missed optimisation: a grouping that produces a bad alignment
    and is *rejected* costs the user a full blob, while one that is accepted costs
    them a corrupt checkpoint.
    """
    from synapsefs.alignment.engine import align_models_pcd_streaming
    from synapsefs.parser.topology import (infer_permutation_groups, load_config,
                                           parse_safetensors_header)

    GATE = 0.40                     # create_diff_artifact's default confidence_threshold
    shapes = parse_safetensors_header(target)
    out: Dict[str, Any] = {}

    for label, config_path in sources.items():
        config = load_config(config_path) if config_path else None
        groups = infer_permutation_groups(shapes, config=config)

        t0 = time.perf_counter()
        _perms, metrics = align_models_pcd_streaming(base, target, groups,
                                                     strict_alignable=False)
        seconds = time.perf_counter() - t0

        grouped = {a.tensor_name for g in groups for a in g.axes}
        norm_params = [n for n in shapes
                       if n.endswith((".running_mean", ".running_var"))]
        norm_covered = [n for n in norm_params if n in grouped]
        corr = float(metrics["correlation"])

        out[label] = {
            "config_path": config_path,
            "groups": len(groups),
            "total_axes": sum(len(g.axes) for g in groups),
            "blocked_axes": sum(1 for g in groups for a in g.axes
                                if a.block_size > 1),
            "block_sizes": sorted({a.block_size for g in groups for a in g.axes
                                   if a.block_size > 1}),
            "tensors_covered": len(grouped),
            "tensors_total": len(shapes),
            "norm_params": len(norm_params),
            "norm_covered": len(norm_covered),
            "correlation": corr,
            "l2_residual_ratio": float(metrics["l2_residual_ratio"]),
            "iterations": int(metrics["iterations"]),
            "seconds": seconds,
            "would_pass_gate": corr >= GATE,
            "group_axes": {g.group_id: [[a.tensor_name, a.axis, a.block_size]
                                        for a in g.axes] for g in groups},
        }
    return {"gate": GATE, "sources": out, "tensor_count": len(shapes)}
