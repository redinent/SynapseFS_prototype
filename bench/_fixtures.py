"""
Fixture construction for the SynapseFS benchmark suite.

The PS asks for fixtures to be *scripted*, not committed ("Keep large synthetic test
fixtures out of the commit history where you can"), so everything here is generated
on demand from a seed and deleted with `--clean`.

Fixture generation deliberately reuses `tests/generate_fixtures.py` rather than
reimplementing it. Two independent notions of "a function-preserving permutation"
would eventually drift, and the moment they drift the benchmark starts measuring the
disagreement between two fixture generators instead of measuring SynapseFS. The one
thing added there is an optional `return_perms`, which captures the ground-truth
relabelling actually applied and is what makes permutation-recovery accuracy (PS 1.a)
a scoreable number rather than a vibe.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from tests.generate_fixtures import (          # noqa: E402
    SIZE_PRESETS,
    _random_tensor,
    _write_safetensors,
    add_fine_tuning_noise,
    generate_mlp,
    generate_resnet,
    permute_checkpoint,
)


def generate_cnn(channels: List[int], spatial: int = 4, num_classes: int = 1000,
                 dtype: str = "float16", seed: int = 42, naming: str = "named"):
    """
    A plain convolutional stack: conv -> batch-norm -> ... -> flatten -> linear.

    This is the CNN the graded fixtures will actually look like. The problem
    statement's later clarification is explicit: "mandatory fixtures will not contain
    ResNet-style skip connections, multi-branch graphs, add, or concatenation nodes.
    Supporting these remains optional." `generate_resnet` produces exactly those
    skip connections, so benchmarking only on it would measure the optional case and
    report nothing about the required one.

    The head deliberately sits behind a flatten, so the last conv layer's C output
    channels occupy C * spatial^2 columns of the classifier weight in channel-major
    order. Permuting a channel therefore has to move a whole contiguous block of
    columns, which exercises the `block_size` path in the permutation groups - the
    part of the topology parser most likely to be silently wrong, and the reason a
    conv -> flatten -> linear boundary is worth having in a fixture at all.

    `naming` selects between the two conventions real CNN checkpoints use, and
    the choice is not cosmetic: `parser/topology.py` identifies normalisation
    layers by regex on tensor names, so the convention decides whether batch-norm
    parameters get grouped with the convolution whose channels they normalise.

      ``"named"``       `conv1.weight` / `bn1.*` / `fc.weight` - sibling modules
                        sharing an index, as in torchvision's ResNet. The parser
                        recognises this.
      ``"sequential"``  `features.0.weight` / `features.1.*` /
                        `classifier.weight` - `nn.Sequential` positional naming,
                        as in torchvision's VGG and AlexNet. The `features.1`
                        batch-norm carries no `bn` or `norm` substring, so the
                        parser's name heuristic does not match it.

    Both are generated so the benchmark can report which conventions the topology
    parser actually covers, rather than quietly picking one that passes.
    """
    if naming not in ("named", "sequential"):
        raise ValueError(f"unknown naming convention {naming!r}")

    tensors: Dict[str, Tuple[np.ndarray, str]] = {}
    s = seed
    in_ch = 3
    for i, out_ch in enumerate(channels):
        if naming == "named":
            conv, norm = f"conv{i + 1}", f"bn{i + 1}"
        else:
            conv, norm = f"features.{i * 2}", f"features.{i * 2 + 1}"
        tensors[f"{conv}.weight"] = (
            _random_tensor((out_ch, in_ch, 3, 3), dtype, s), dtype); s += 1
        for suffix, positive in (("weight", False), ("bias", False),
                                 ("running_mean", False), ("running_var", True)):
            arr = _random_tensor((out_ch,), dtype, s); s += 1
            tensors[f"{norm}.{suffix}"] = (
                (np.abs(arr) if positive else arr), dtype)
        in_ch = out_ch

    head = "fc" if naming == "named" else "classifier"
    flat = channels[-1] * spatial * spatial
    tensors[f"{head}.weight"] = (
        _random_tensor((num_classes, flat), dtype, s), dtype); s += 1
    tensors[f"{head}.bias"] = (_random_tensor((num_classes,), dtype, s), dtype)
    return tensors

# Scales the harness knows about. The PS evaluates in the 50M-7B band; the smaller
# presets exist so a full correctness sweep (byte-exactness, tamper detection,
# concurrency) can run in seconds on every architecture, and the large presets carry
# the scaling claim. `params` is approximate and only used for labelling.
#: Channel widths per scale for the plain-CNN architecture, chosen so the resulting
#: parameter count is comparable to the MLP and ResNet presets at the same label.
CNN_CHANNELS: Dict[str, List[int]] = {
    "tiny":  [16, 32, 64],
    "small": [32, 64, 128, 256],
    "50M":   [64, 128, 256, 512],
    "100M":  [96, 192, 384, 768],
    "500M":  [128, 256, 512, 1024, 1024],
}

SCALES: Dict[str, Dict[str, object]] = {
    "tiny":  {"preset": "tiny",  "note": "smoke"},
    "small": {"preset": "small", "note": "fast correctness sweep"},
    "50M":   {"preset": "50M",   "note": "lower bound of the PS evaluation band"},
    "100M":  {"preset": "100M",  "note": "PS 1.i: 'a small and a large model'"},
    "500M":  {"preset": "500M",  "note": "scaling headroom; opt-in, slow"},
}


@dataclass
class FixtureSet:
    """One architecture at one scale, plus every derived variant a benchmark needs."""
    arch: str
    scale: str
    directory: str
    base: str                    # the anchor checkpoint
    finetuned: str               # base + small Gaussian drift, same neuron order
    permuted: str                # base with neurons relabelled, weights untouched
    finetuned_permuted: str      # both at once - the hard case
    unrelated: str               # same shapes, independent weights - must NOT align
    heavy_drift: str             # same shapes, drift far past the anchor threshold
    #: {weight_name: perm} for `permuted`, where target_row[i] == base_row[perm[i]].
    #: Only the relabelling is in here; scalar bookkeeping lives in its own fields,
    #: so callers can iterate this map without filtering out non-permutation keys.
    ground_truth: Dict[str, List[int]]
    config: Optional[str]
    #: Same model, but the config omits the flatten node. Used only by the
    #: safe-degradation benchmark; never discovered automatically.
    config_no_flatten: Optional[str]
    total_params: int
    size_bytes: int

    def label(self) -> str:
        return f"{self.arch}/{self.scale}"


def _opt(path: str) -> Optional[str]:
    return path if os.path.exists(path) else None


def _params_of(tensors) -> int:
    return int(sum(arr.size for arr, _ in tensors.values()))


def _emit_config(path: str, arch: str, tensors,
                 include_flatten: bool = True) -> Optional[str]:
    """
    Write a `config.json` in the shape `parser/topology.py` understands.

    PS 1.b says evaluated checkpoints arrive with "standard config.json files
    defining the graph topology", and that teams should design their parser against
    that general shape. The fixture generator's own config.json carries only
    bookkeeping (`architecture`, `size`, `dtype`), which the parser correctly
    ignores in favour of the shape heuristic. To exercise the *config* code path as
    well, this writes a real layer list derived from the emitted tensor shapes, in
    graph order.

    A `flatten` node is emitted wherever a linear layer's `in_features` exceeds the
    preceding convolution's `out_channels` and divides evenly by it. This is not
    optional detail: `_config_link_plan` blocks the consumer's input axis only when the
    config says a flatten sits between the two layers, so a config that omits the node
    leaves the widths irreconcilable and the link is dropped. Measured on the CNN
    fixture, that single missing node takes post-alignment correlation from 1.0000 to
    0.1181 -- which the 0.40 confidence gate then correctly refuses, rather than
    emitting a corrupt artifact. `include_flatten=False` produces exactly that
    deliberately incomplete config, so the safe-degradation path can be benchmarked
    instead of assumed.

    Returns the path, or None if a layer list could not be produced (in which case
    the benchmark exercises the shape-only path and says so).
    """
    from tests.generate_fixtures import _fixture_depth_key

    # Shortcut/downsample convolutions are branch weights, not links in the main
    # chain. `_match_config_layers_to_tensors` matches config layers against the
    # main-chain candidates in graph order, so including them makes the config list
    # longer than the candidate list, the match fails, and the whole config is
    # silently discarded in favour of the shape heuristic -- while the artifact still
    # records `topology_source: "config"`. Emitting only the main chain is both what
    # a real config.json describes and what keeps that label truthful.
    weights = sorted([k for k in tensors
                      if tensors[k][0].ndim >= 2
                      and "downsample" not in k and "shortcut" not in k],
                     key=_fixture_depth_key)
    if not weights:
        return None
    layers = []
    prev_out = None
    for name in weights:
        arr = tensors[name][0]
        if arr.ndim == 4:
            layers.append({"name": name, "type": "conv2d",
                           "in_channels": int(arr.shape[1]),
                           "out_channels": int(arr.shape[0]),
                           "kernel_size": int(arr.shape[2])})
        else:
            in_features = int(arr.shape[1])
            if (include_flatten and prev_out and in_features > prev_out
                    and in_features % prev_out == 0):
                layers.append({"type": "flatten"})
            layers.append({"name": name, "type": "linear",
                           "in_features": in_features,
                           "out_features": int(arr.shape[0])})
        prev_out = int(arr.shape[0])
    doc = {"architecture": arch, "layers": layers}
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=2)
    return path


def build_fixture_set(root: str, arch: str, scale: str, dtype: str = "float16",
                      force: bool = False) -> FixtureSet:
    """
    Materialise (or reuse) every checkpoint variant for one arch/scale.

    Regeneration is skipped when the files already exist, because a 500M fixture
    costs minutes to write and the benchmark is expected to be re-run while
    iterating on the plots.
    """
    preset_name = SCALES[scale]["preset"]
    preset = SIZE_PRESETS[preset_name]
    outdir = os.path.join(root, f"{arch}_{scale}")
    os.makedirs(outdir, exist_ok=True)

    def p(suffix: str) -> str:
        return os.path.join(outdir, f"{arch}_{scale}_{suffix}.safetensors")

    paths = {k: p(k) for k in ("base", "finetuned", "permuted",
                               "finetuned_permuted", "unrelated", "heavy_drift")}
    gt_path = os.path.join(outdir, "ground_truth_perms.json")
    cfg_path = os.path.join(outdir, "config.json")

    have_all = all(os.path.exists(v) for v in paths.values()) and os.path.exists(gt_path)
    if have_all and not force:
        with open(gt_path, encoding="utf-8") as fh:
            doc = json.load(fh)
        return FixtureSet(
            arch=arch, scale=scale, directory=outdir,
            base=paths["base"], finetuned=paths["finetuned"],
            permuted=paths["permuted"],
            finetuned_permuted=paths["finetuned_permuted"],
            unrelated=paths["unrelated"], heavy_drift=paths["heavy_drift"],
            ground_truth=doc["perms"],
            config=cfg_path if os.path.exists(cfg_path) else None,
            config_no_flatten=_opt(os.path.join(outdir,
                                                "config_no_flatten.json")),
            total_params=doc["total_params"],
            size_bytes=os.path.getsize(paths["base"]))

    print(f"  generating fixtures: {arch}/{scale} ...", flush=True)
    if arch == "mlp":
        hidden, layers = preset["mlp"]
        base_t = generate_mlp(hidden, layers, dtype, seed=42)
        other_t = generate_mlp(hidden, layers, dtype, seed=90210)
    elif arch in ("cnn", "cnn_seq"):
        chans = CNN_CHANNELS[scale]
        naming = "named" if arch == "cnn" else "sequential"
        base_t = generate_cnn(chans, dtype=dtype, seed=42, naming=naming)
        other_t = generate_cnn(chans, dtype=dtype, seed=90210, naming=naming)
    elif arch == "resnet":
        channels, blocks = preset["resnet"]
        base_t = generate_resnet(channels, blocks, dtype, seed=42)
        other_t = generate_resnet(channels, blocks, dtype, seed=90210)
    else:
        raise ValueError(f"unknown architecture {arch!r}")

    ft_t = add_fine_tuning_noise(base_t, noise_scale=0.005, seed=77)
    # Drift far past anything a fine-tuning run produces. Measured on the shipped
    # MLP fixture this lands at an artifact ratio of ~0.92: the pair still aligns and
    # still round-trips exactly, but the delta costs almost as much as the file, so
    # `SynapseVCS` should re-anchor it as a full blob rather than store it
    # (ANCHOR_RATIO_THRESHOLD = 0.70). That re-anchoring decision is what this
    # fixture exists to exercise. The `DeltaNotWorthwhileError` gate is tested
    # separately by lowering `max_payload_ratio` below the measured ratio, which is
    # deterministic instead of depending on a noise level happening to land past 1.0.
    heavy_t = add_fine_tuning_noise(base_t, noise_scale=2.0, seed=31337)
    # One permuted fixture, generated once, with its ground truth captured. There is
    # no second copy under a different seed: two files that differ while documented
    # as identical is exactly the sort of thing that makes a benchmark lie.
    perm_t, gt_perms = permute_checkpoint(base_t, seed=123, return_perms=True)
    ftperm_t = permute_checkpoint(ft_t, seed=456)

    _write_safetensors(base_t, paths["base"])
    _write_safetensors(ft_t, paths["finetuned"])
    _write_safetensors(perm_t, paths["permuted"])
    _write_safetensors(ftperm_t, paths["finetuned_permuted"])
    _write_safetensors(other_t, paths["unrelated"])
    _write_safetensors(heavy_t, paths["heavy_drift"])

    with open(gt_path, "w", encoding="utf-8") as fh:
        json.dump({"perms": {k: [int(x) for x in v] for k, v in gt_perms.items()},
                   "total_params": _params_of(base_t),
                   "convention": "target_row[i] == base_row[perm[i]]"}, fh)

    cfg = _emit_config(cfg_path, arch, base_t)
    # A second config describing the same model but omitting the flatten
    # node. Not discovered automatically (only `config.json` beside the
    # checkpoint is), so it is inert unless a benchmark passes it in.
    _emit_config(os.path.join(outdir, "config_no_flatten.json"), arch,
                 base_t, include_flatten=False)

    return FixtureSet(
        arch=arch, scale=scale, directory=outdir,
        base=paths["base"], finetuned=paths["finetuned"],
        permuted=paths["permuted"],
        finetuned_permuted=paths["finetuned_permuted"],
        unrelated=paths["unrelated"], heavy_drift=paths["heavy_drift"],
        ground_truth={k: [int(x) for x in v] for k, v in gt_perms.items()},
        config=cfg,
        config_no_flatten=_opt(os.path.join(outdir, "config_no_flatten.json")),
        total_params=_params_of(base_t),
        size_bytes=os.path.getsize(paths["base"]))


def build_tied_weight_checkpoints(root: str) -> Tuple[str, str]:
    """
    A checkpoint whose permutation is genuinely non-unique, plus a permuted copy.

    PS 1.d explicitly allows any mathematically valid permutation when the answer is
    ambiguous - "e.g. identically initialized weights". Every other fixture has a
    unique optimum, so nothing else in the suite tests that clause. Here whole blocks
    of hidden units are byte-identical, so the assignment problem has many optima and
    index-wise accuracy is meaningless; the only thing that can be graded is whether
    reconstruction is still exact.
    """
    outdir = os.path.join(root, "tied")
    os.makedirs(outdir, exist_ok=True)
    a = os.path.join(outdir, "tied_base.safetensors")
    b = os.path.join(outdir, "tied_permuted.safetensors")
    if os.path.exists(a) and os.path.exists(b):
        return a, b

    rng = np.random.RandomState(7)
    hidden, tie = 128, 4          # 128 units made of 32 distinct rows repeated 4x
    tensors: Dict[str, Tuple[np.ndarray, str]] = {}
    prev = hidden
    for i in range(3):
        distinct = rng.randn(hidden // tie, prev).astype(np.float32)
        w = np.repeat(distinct, tie, axis=0).astype(np.float16)
        bias = np.repeat(rng.randn(hidden // tie).astype(np.float32), tie).astype(np.float16)
        tensors[f"layers.{i}.weight"] = (w, "float16")
        tensors[f"layers.{i}.bias"] = (bias, "float16")
        prev = hidden
    tensors["head.weight"] = (rng.randn(10, hidden).astype(np.float16), "float16")
    tensors["head.bias"] = (rng.randn(10).astype(np.float16), "float16")

    _write_safetensors(tensors, a)
    _write_safetensors(permute_checkpoint(tensors, seed=99), b)
    return a, b


def build_versioned_series(root: str, arch: str, scale: str, n: int,
                           dtype: str = "float16") -> List[str]:
    """
    `n` successive fine-tuned revisions of one checkpoint, as a realistic history.

    Each revision drifts a little further from the anchor, which is what a repeated
    fine-tuning run actually looks like and what the storage-amplification and
    checkout-chain benchmarks need. Written under a single filename per revision so
    they can be committed one after another as the *same* tracked file.
    """
    preset = SIZE_PRESETS[SCALES[scale]["preset"]]
    outdir = os.path.join(root, f"series_{arch}_{scale}")
    os.makedirs(outdir, exist_ok=True)
    paths = [os.path.join(outdir, f"v{i:03d}.safetensors") for i in range(n)]
    if all(os.path.exists(x) for x in paths):
        return paths

    if arch == "mlp":
        hidden, layers = preset["mlp"]
        cur = generate_mlp(hidden, layers, dtype, seed=42)
    elif arch in ("cnn", "cnn_seq"):
        cur = generate_cnn(CNN_CHANNELS[scale], dtype=dtype, seed=42,
                           naming="named" if arch == "cnn"
                           else "sequential")
    else:
        channels, blocks = preset["resnet"]
        cur = generate_resnet(channels, blocks, dtype, seed=42)

    _write_safetensors(cur, paths[0])
    for i in range(1, n):
        # Cumulative drift: revision i is a fine-tune of revision i-1, not of v0.
        cur = add_fine_tuning_noise(cur, noise_scale=0.002, seed=1000 + i)
        _write_safetensors(cur, paths[i])
    return paths
