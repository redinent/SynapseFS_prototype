#!/usr/bin/env python3
"""
SynapseFS Test Fixture Generator
=================================
Generates synthetic .safetensors checkpoints for testing the SynapseFS pipeline.
Supports MLP, CNN (ResNet-style), and permutation-shuffled variants at configurable scales.

Usage:
    python tests/generate_fixtures.py --arch mlp --size 50M --output fixtures/
    python tests/generate_fixtures.py --arch resnet --size 100M --output fixtures/
    python tests/generate_fixtures.py --all --output fixtures/
"""

import os
import sys
import json
import struct
import argparse
import re
import hashlib
import numpy as np
from typing import Dict, List, Tuple, Optional

# ---------------------------------------------------------------------------
# SAFETENSORS WRITER (zero external deps — uses raw struct + json)
# ---------------------------------------------------------------------------

DTYPE_TO_ST = {
    "float16": ("F16", 2),
    "bfloat16": ("BF16", 2),
    "float32": ("F32", 4),
}

def _write_safetensors(tensors: Dict[str, Tuple[np.ndarray, str]], path: str):
    """
    Writes a dict of {name: (numpy_array, dtype_str)} to a .safetensors file.
    dtype_str is one of 'float16', 'bfloat16', 'float32'.
    """
    header = {}
    data_chunks = []
    offset = 0

    for name, (arr, dtype_str) in tensors.items():
        st_dtype, elem_size = DTYPE_TO_ST[dtype_str]
        raw = arr.tobytes()
        data_chunks.append(raw)
        header[name] = {
            "dtype": st_dtype,
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)]
        }
        offset += len(raw)

    header_json = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(header_json)))
        f.write(header_json)
        for chunk in data_chunks:
            f.write(chunk)


def _random_tensor(shape: Tuple[int, ...], dtype: str = "float16", seed: int = 0) -> np.ndarray:
    rng = np.random.RandomState(seed)
    arr = rng.randn(*shape).astype(np.float32)
    if dtype == "float16":
        return arr.astype(np.float16)
    elif dtype == "float32":
        return arr
    else:
        # bfloat16 stored as float16 for simplicity in fixtures
        return arr.astype(np.float16)

# ---------------------------------------------------------------------------
# ARCHITECTURE GENERATORS
# ---------------------------------------------------------------------------

def generate_mlp(hidden_dim: int, num_layers: int, dtype: str = "float16", seed: int = 42) -> Dict[str, Tuple[np.ndarray, str]]:
    """Generates a simple MLP: layers.{i}.weight (hxh) + layers.{i}.bias (h) + final head."""
    tensors = {}
    for i in range(num_layers):
        tensors[f"layers.{i}.weight"] = (_random_tensor((hidden_dim, hidden_dim), dtype, seed + i * 2), dtype)
        tensors[f"layers.{i}.bias"] = (_random_tensor((hidden_dim,), dtype, seed + i * 2 + 1), dtype)
    # Final head (non-permutable)
    tensors["head.weight"] = (_random_tensor((1000, hidden_dim), dtype, seed + 9999), dtype)
    tensors["head.bias"] = (_random_tensor((1000,), dtype, seed + 10000), dtype)
    return tensors


def generate_resnet(channels: List[int], blocks_per_stage: int = 2, dtype: str = "float16", seed: int = 42) -> Dict[str, Tuple[np.ndarray, str]]:
    """Generates a ResNet-style CNN with conv layers, batch norm, and downsampling shortcuts."""
    tensors = {}
    s = seed
    in_ch = channels[0]

    # Initial conv + bn
    tensors["conv1.weight"] = (_random_tensor((channels[0], 3, 7, 7), dtype, s), dtype); s += 1
    tensors["bn1.weight"] = (_random_tensor((channels[0],), dtype, s), dtype); s += 1
    tensors["bn1.bias"] = (_random_tensor((channels[0],), dtype, s), dtype); s += 1
    tensors["bn1.running_mean"] = (_random_tensor((channels[0],), dtype, s), dtype); s += 1
    tensors["bn1.running_var"] = (np.abs(_random_tensor((channels[0],), dtype, s)), dtype); s += 1

    for stage_idx, out_ch in enumerate(channels[1:], start=1):
        for block_idx in range(blocks_per_stage):
            prefix = f"layer{stage_idx}.{block_idx}"
            cur_in = in_ch if block_idx == 0 else out_ch

            tensors[f"{prefix}.conv1.weight"] = (_random_tensor((out_ch, cur_in, 3, 3), dtype, s), dtype); s += 1
            tensors[f"{prefix}.bn1.weight"] = (_random_tensor((out_ch,), dtype, s), dtype); s += 1
            tensors[f"{prefix}.bn1.bias"] = (_random_tensor((out_ch,), dtype, s), dtype); s += 1
            tensors[f"{prefix}.bn1.running_mean"] = (_random_tensor((out_ch,), dtype, s), dtype); s += 1
            tensors[f"{prefix}.bn1.running_var"] = (np.abs(_random_tensor((out_ch,), dtype, s)), dtype); s += 1

            tensors[f"{prefix}.conv2.weight"] = (_random_tensor((out_ch, out_ch, 3, 3), dtype, s), dtype); s += 1
            tensors[f"{prefix}.bn2.weight"] = (_random_tensor((out_ch,), dtype, s), dtype); s += 1
            tensors[f"{prefix}.bn2.bias"] = (_random_tensor((out_ch,), dtype, s), dtype); s += 1
            tensors[f"{prefix}.bn2.running_mean"] = (_random_tensor((out_ch,), dtype, s), dtype); s += 1
            tensors[f"{prefix}.bn2.running_var"] = (np.abs(_random_tensor((out_ch,), dtype, s)), dtype); s += 1

            # Downsample shortcut on first block of each stage
            if block_idx == 0 and cur_in != out_ch:
                tensors[f"{prefix}.downsample.0.weight"] = (_random_tensor((out_ch, cur_in, 1, 1), dtype, s), dtype); s += 1
                tensors[f"{prefix}.downsample.1.weight"] = (_random_tensor((out_ch,), dtype, s), dtype); s += 1
                tensors[f"{prefix}.downsample.1.bias"] = (_random_tensor((out_ch,), dtype, s), dtype); s += 1
                tensors[f"{prefix}.downsample.1.running_mean"] = (_random_tensor((out_ch,), dtype, s), dtype); s += 1
                tensors[f"{prefix}.downsample.1.running_var"] = (np.abs(_random_tensor((out_ch,), dtype, s)), dtype); s += 1

        in_ch = out_ch

    # Final FC head
    tensors["fc.weight"] = (_random_tensor((1000, channels[-1]), dtype, s), dtype); s += 1
    tensors["fc.bias"] = (_random_tensor((1000,), dtype, s), dtype)
    return tensors


def _fixture_depth_key(name: str):
    """
    Orders weights by inferred network depth for fixture generation.

    Mirrors the convention the topology parser uses (digit-less names sort *last*,
    since heads are conventionally digit-less) but is implemented independently here:
    fixtures must not be generated by the code under test, or a parser bug would
    produce fixtures that agree with it and the test would pass regardless.
    """
    nums = [int(n) for n in re.findall(r"\d+", name)]
    return (1, [], name) if not nums else (0, nums, name)


def permute_checkpoint(tensors: Dict[str, Tuple[np.ndarray, str]], seed: int = 123, return_perms: bool = False):
    """
    Applies random, **function-preserving** neuron permutations to a checkpoint.

    A relabelling of layer N's output units is only function-preserving if the *same*
    relabelling is applied to every tensor that reads those units: layer N's bias and
    normalisation statistics, and layer N+1's input axis. Permuting one without the
    other changes what the network computes, and no aligner can undo it -- there is no
    permutation that maps the two checkpoints onto each other.

    Two bugs made the previous version emit exactly such non-recoverable fixtures:

    * weights were ordered with `sorted()`, i.e. alphabetically, so `head.weight` came
      *first*. Its output was permuted with nothing consuming it, and `layers.5`'s
      permutation never reached `head.weight`'s input axis.
    * only `.running_mean` / `.running_var` sharing the weight's own prefix were
      permuted, so a `Sequential(Linear, BatchNorm)` or `conv1`/`bn1` layout left the
      normalisation parameters behind.

    On the shipped 7-layer MLP fixture that capped permutation recovery at correlation
    0.7881 -- which `test_suite.py::alignment_permuted` reported as an alignment
    failure when it was a fixture defect.

    A group is permuted only when a consumer for it exists; the final layer's output
    ordering is part of the model's interface, not a free relabelling, so it is left
    alone.

    `return_perms=True` additionally returns `{weight_name: perm}` -- the ground-truth
    relabelling applied to each weight's output axis, i.e. `target_row[i] ==
    base_row[perm[i]]`. Benchmarks need this to score permutation-recovery accuracy
    against a known answer; nothing in the shipped pipeline consumes it, and the
    default return value is unchanged so existing callers are unaffected.
    """
    rng = np.random.RandomState(seed)
    result = {k: (v[0].copy(), v[1]) for k, v in tensors.items()}
    applied_perms: Dict[str, np.ndarray] = {}

    weight_names = sorted(
        [k for k in tensors if "weight" in k and tensors[k][0].ndim >= 2],
        key=_fixture_depth_key,
    )
    params_1d = {k: v[0].shape[0] for k, v in tensors.items() if v[0].ndim == 1}
    weight_prefixes = {k.rsplit(".", 1)[0] for k in weight_names}

    for i, wname in enumerate(weight_names):
        arr, dtype = result[wname]
        out_dim = arr.shape[0]
        prefix = wname.rsplit(".", 1)[0]

        # Find the consumer of this layer's outputs: the next weight whose input axis
        # is this layer's output, either directly or across a flatten (block layout).
        consumer = None
        block = 1
        if i + 1 < len(weight_names):
            nxt = weight_names[i + 1]
            next_in = tensors[nxt][0].shape[1]
            if next_in == out_dim:
                consumer, block = nxt, 1
            elif (arr.ndim == 4 and tensors[nxt][0].ndim == 2
                  and next_in > out_dim and next_in % out_dim == 0):
                consumer, block = nxt, next_in // out_dim

        if consumer is None:
            # No consumer: permuting here would change the model's output ordering,
            # which is not a function-preserving relabelling.
            continue

        perm = rng.permutation(out_dim)
        applied_perms[wname] = perm.copy()

        result[wname] = (arr[perm], dtype)

        # Every 1-D parameter riding on these output units: this layer's own bias and
        # stats, plus a following normalisation module that owns no weight matrix.
        for p_name, p_size in params_1d.items():
            if p_size != out_dim:
                continue
            p_prefix = p_name.rsplit(".", 1)[0]
            own = (p_prefix == prefix)
            sibling_norm = (
                p_prefix not in weight_prefixes
                and _fixture_norm_follows(prefix, p_prefix)
            )
            if own or sibling_norm:
                p_arr, p_dtype = result[p_name]
                result[p_name] = (p_arr[perm], p_dtype)

        # The consumer's input axis. Across a flatten each output channel owns `block`
        # contiguous columns, laid out channel-major, so whole blocks move together.
        next_arr, next_dtype = result[consumer]
        if block > 1:
            reshaped = next_arr.reshape(next_arr.shape[0], out_dim, block)
            result[consumer] = (
                reshaped[:, perm, :].reshape(next_arr.shape).copy(), next_dtype)
        elif next_arr.ndim == 2:
            result[consumer] = (next_arr[:, perm], next_dtype)
        elif next_arr.ndim == 4:
            result[consumer] = (next_arr[:, perm, :, :], next_dtype)

    if return_perms:
        return result, applied_perms
    return result


def _fixture_norm_follows(weight_prefix: str, param_prefix: str) -> bool:
    """
    True when `param_prefix` names the normalisation module applied to `weight_prefix`'s
    outputs, under the two conventions the generators emit:

      * `conv1` -> `bn1`      (sibling modules sharing an index)
      * `layers.N` -> `layers.N+1`  (nn.Sequential, where N+1 owns no weight matrix)
    """
    w_nums = re.findall(r"\d+", weight_prefix)
    p_nums = re.findall(r"\d+", param_prefix)

    w_stem = weight_prefix.rsplit(".", 1)[0] if "." in weight_prefix else ""
    p_stem = param_prefix.rsplit(".", 1)[0] if "." in param_prefix else ""

    if ("bn" in param_prefix or "norm" in param_prefix) and w_nums and w_nums == p_nums:
        if w_stem == p_stem:
            return True

    if w_nums and p_nums and w_stem == p_stem and len(w_nums) == len(p_nums):
        if w_nums[:-1] == p_nums[:-1] and int(p_nums[-1]) == int(w_nums[-1]) + 1:
            return True

    return False


def add_fine_tuning_noise(tensors: Dict[str, Tuple[np.ndarray, str]], noise_scale: float = 0.01, seed: int = 77) -> Dict[str, Tuple[np.ndarray, str]]:
    """Adds small Gaussian noise to simulate fine-tuning drift."""
    rng = np.random.RandomState(seed)
    result = {}
    for k, (arr, dtype) in tensors.items():
        noise = (rng.randn(*arr.shape) * noise_scale).astype(arr.dtype)
        result[k] = (arr + noise, dtype)
    return result

# ---------------------------------------------------------------------------
# SIZE PRESETS
# ---------------------------------------------------------------------------

SIZE_PRESETS = {
    "tiny":  {"mlp": (128, 4),    "resnet": ([32, 64, 128], 2)},
    "small": {"mlp": (512, 6),    "resnet": ([64, 128, 256, 512], 2)},
    "50M":   {"mlp": (2048, 6),   "resnet": ([64, 128, 256, 512], 3)},
    "100M":  {"mlp": (4096, 6),   "resnet": ([128, 256, 512, 1024], 3)},
    "500M":  {"mlp": (8192, 8),   "resnet": ([256, 512, 1024, 2048], 4)},
}

# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

def generate_fixture_set(output_dir: str, arch: str, size: str, dtype: str = "float16"):
    """Generates a base checkpoint and several variants for testing."""
    os.makedirs(output_dir, exist_ok=True)

    preset = SIZE_PRESETS.get(size, SIZE_PRESETS["small"])

    if arch == "mlp":
        hidden, layers = preset["mlp"]
        base_tensors = generate_mlp(hidden, layers, dtype)
    elif arch == "resnet":
        channels, blocks = preset["resnet"]
        base_tensors = generate_resnet(channels, blocks, dtype)
    else:
        raise ValueError(f"Unknown architecture: {arch}")

    total_params = sum(arr.size for arr, _ in base_tensors.values())
    print(f"  Architecture: {arch}, Size preset: {size}")
    print(f"  Total parameters: {total_params:,}")
    print(f"  Estimated file size: {total_params * 2 / 1024 / 1024:.1f} MB (fp16)")

    # 1. Base checkpoint
    base_path = os.path.join(output_dir, f"{arch}_{size}_base.safetensors")
    _write_safetensors(base_tensors, base_path)
    print(f"  [1/4] Base checkpoint:       {base_path} ({os.path.getsize(base_path) / 1024 / 1024:.1f} MB)")

    # 2. Fine-tuned (small noise, same neuron ordering)
    finetuned_tensors = add_fine_tuning_noise(base_tensors, noise_scale=0.005)
    ft_path = os.path.join(output_dir, f"{arch}_{size}_finetuned.safetensors")
    _write_safetensors(finetuned_tensors, ft_path)
    print(f"  [2/4] Fine-tuned checkpoint: {ft_path} ({os.path.getsize(ft_path) / 1024 / 1024:.1f} MB)")

    # 3. Permuted (same weights, different neuron indexing)
    permuted_tensors = permute_checkpoint(base_tensors, seed=123)
    perm_path = os.path.join(output_dir, f"{arch}_{size}_permuted.safetensors")
    _write_safetensors(permuted_tensors, perm_path)
    print(f"  [3/4] Permuted checkpoint:   {perm_path} ({os.path.getsize(perm_path) / 1024 / 1024:.1f} MB)")

    # 4. Fine-tuned + permuted (the hardest case)
    ft_perm_tensors = permute_checkpoint(finetuned_tensors, seed=456)
    ftp_path = os.path.join(output_dir, f"{arch}_{size}_finetuned_permuted.safetensors")
    _write_safetensors(ft_perm_tensors, ftp_path)
    print(f"  [4/4] Fine-tuned+permuted:   {ftp_path} ({os.path.getsize(ftp_path) / 1024 / 1024:.1f} MB)")

    # 5. Write config.json for topology parser
    config = {"architecture": arch, "size": size, "dtype": dtype, "total_params": total_params}
    config_path = os.path.join(output_dir, "config.json")
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)

    return {
        "base": base_path,
        "finetuned": ft_path,
        "permuted": perm_path,
        "finetuned_permuted": ftp_path,
        "config": config_path,
        "total_params": total_params
    }


def main():
    parser = argparse.ArgumentParser(description="SynapseFS Test Fixture Generator")
    parser.add_argument("--arch", choices=["mlp", "resnet"], default="mlp", help="Model architecture")
    parser.add_argument("--size", choices=list(SIZE_PRESETS.keys()), default="small", help="Model size preset")
    parser.add_argument("--dtype", choices=["float16", "float32"], default="float16", help="Tensor dtype")
    parser.add_argument("--output", default="tests/fixtures", help="Output directory")
    parser.add_argument("--all", action="store_true", help="Generate all arch/size combinations")
    args = parser.parse_args()

    if args.all:
        for arch in ["mlp", "resnet"]:
            for size in ["tiny", "small", "50M"]:
                print(f"\n{'='*60}")
                print(f"Generating {arch} / {size}")
                print(f"{'='*60}")
                out = os.path.join(args.output, f"{arch}_{size}")
                generate_fixture_set(out, arch, size, args.dtype)
    else:
        out = os.path.join(args.output, f"{args.arch}_{args.size}")
        generate_fixture_set(out, args.arch, args.size, args.dtype)

    print(f"\n✓ All fixtures generated in {args.output}/")


if __name__ == "__main__":
    main()
