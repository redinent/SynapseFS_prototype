"""
Synthetic checkpoint generators for tests and benchmarks.

Everything is generated, never committed: the problem statement asks for large test
fixtures to be scripted rather than checked in. All generators are deterministic in
their seed so two runs (or two peers) produce identical bytes.
"""
import json
import os
from typing import Dict, Tuple, Optional

import torch
from safetensors.torch import save_file


# ---------------------------------------------------------------------------
# Model builders
# ---------------------------------------------------------------------------

def make_mlp(depth: int = 4, width: int = 64, in_dim: int = 32, out_dim: int = 10,
             dtype: torch.dtype = torch.float16, seed: int = 0):
    """`(state_dict, config)` for a plain MLP: Linear -> ReLU -> ... -> Linear."""
    g = torch.Generator().manual_seed(seed)
    dims = [in_dim] + [width] * (depth - 1) + [out_dim]
    sd: Dict[str, torch.Tensor] = {}
    layers_cfg = []
    for i in range(depth):
        sd[f"layers.{i}.weight"] = torch.randn(dims[i + 1], dims[i], generator=g).to(dtype)
        sd[f"layers.{i}.bias"] = torch.randn(dims[i + 1], generator=g).to(dtype)
        layers_cfg.append({"type": "linear", "in_features": dims[i],
                           "out_features": dims[i + 1]})
        if i < depth - 1:
            layers_cfg.append({"type": "relu"})
    return sd, {"architecture": "mlp", "layers": layers_cfg}


def make_cnn(dtype: torch.dtype = torch.float16, seed: int = 0,
             c1: int = 16, c2: int = 32, spatial: int = 8):
    """
    `(state_dict, config)` for a small CNN with BatchNorm and a flatten boundary:
    Conv(3->c1) -> BN -> ReLU -> Conv(c1->c2) -> BN -> ReLU -> Flatten -> Linear.

    Includes int64 `num_batches_tracked` so the raw-passthrough codec is exercised.
    `spatial` is the H=W of the feature map entering the flatten, so the classifier
    input axis is blocked with block_size = spatial * spatial per channel.
    """
    g = torch.Generator().manual_seed(seed)
    hw = spatial * spatial
    sd: Dict[str, torch.Tensor] = {
        "conv1.weight": torch.randn(c1, 3, 3, 3, generator=g).to(dtype),
        "conv1.bias": torch.randn(c1, generator=g).to(dtype),
        "bn1.weight": torch.randn(c1, generator=g).to(dtype),
        "bn1.bias": torch.randn(c1, generator=g).to(dtype),
        "bn1.running_mean": torch.randn(c1, generator=g).to(dtype),
        "bn1.running_var": torch.rand(c1, generator=g).to(dtype),
        "bn1.num_batches_tracked": torch.tensor(1234, dtype=torch.int64),
        "conv2.weight": torch.randn(c2, c1, 3, 3, generator=g).to(dtype),
        "conv2.bias": torch.randn(c2, generator=g).to(dtype),
        "bn2.weight": torch.randn(c2, generator=g).to(dtype),
        "bn2.bias": torch.randn(c2, generator=g).to(dtype),
        "bn2.running_mean": torch.randn(c2, generator=g).to(dtype),
        "bn2.running_var": torch.rand(c2, generator=g).to(dtype),
        "bn2.num_batches_tracked": torch.tensor(1234, dtype=torch.int64),
        "fc.weight": torch.randn(10, c2 * hw, generator=g).to(dtype),
        "fc.bias": torch.randn(10, generator=g).to(dtype),
    }
    config = {
        "architecture": "cnn",
        "layers": [
            {"type": "conv2d", "in_channels": 3, "out_channels": c1, "kernel_size": 3},
            {"type": "batchnorm2d", "num_features": c1},
            {"type": "relu"},
            {"type": "conv2d", "in_channels": c1, "out_channels": c2, "kernel_size": 3},
            {"type": "batchnorm2d", "num_features": c2},
            {"type": "relu"},
            {"type": "flatten"},
            {"type": "linear", "in_features": c2 * hw, "out_features": 10},
        ],
    }
    return sd, config


# ---------------------------------------------------------------------------
# Function-preserving transformations
# ---------------------------------------------------------------------------

def perturb(sd: Dict[str, torch.Tensor], scale: float = 1e-3, seed: int = 2):
    """Simulated fine-tuning step: small Gaussian noise on every float tensor."""
    g = torch.Generator().manual_seed(seed)
    out = {}
    for k, v in sd.items():
        if v.is_floating_point():
            noise = torch.randn(v.shape, generator=g) * scale
            out[k] = (v.float() + noise).to(v.dtype)
        else:
            out[k] = v.clone()
    return out


def permute_mlp(sd: Dict[str, torch.Tensor], seed: int = 1):
    """
    Apply a random function-preserving neuron permutation to every hidden layer.
    Returns `(permuted_state_dict, {layer_index: permutation})`.
    """
    g = torch.Generator().manual_seed(seed)
    sd = {k: v.clone() for k, v in sd.items()}
    depth = len([k for k in sd if k.endswith(".weight")])
    perms = {}
    for i in range(depth - 1):
        n = sd[f"layers.{i}.weight"].shape[0]
        p = torch.randperm(n, generator=g)
        sd[f"layers.{i}.weight"] = sd[f"layers.{i}.weight"][p]
        sd[f"layers.{i}.bias"] = sd[f"layers.{i}.bias"][p]
        sd[f"layers.{i + 1}.weight"] = sd[f"layers.{i + 1}.weight"][:, p]
        perms[i] = p
    return sd, perms


def permute_cnn(sd: Dict[str, torch.Tensor], seed: int = 1):
    """
    Random channel permutation of both conv layers, including BN parameters and the
    block permutation of the classifier's flattened input axis.
    """
    g = torch.Generator().manual_seed(seed)
    sd = {k: v.clone() for k, v in sd.items()}
    perms = {}

    c1 = sd["conv1.weight"].shape[0]
    p1 = torch.randperm(c1, generator=g)
    for name in ("conv1.weight", "conv1.bias", "bn1.weight", "bn1.bias",
                 "bn1.running_mean", "bn1.running_var"):
        sd[name] = sd[name][p1]
    sd["conv2.weight"] = sd["conv2.weight"][:, p1, :, :]
    perms["conv1"] = p1

    c2 = sd["conv2.weight"].shape[0]
    p2 = torch.randperm(c2, generator=g)
    for name in ("conv2.weight", "conv2.bias", "bn2.weight", "bn2.bias",
                 "bn2.running_mean", "bn2.running_var"):
        sd[name] = sd[name][p2]
    out_dim, fc_in = sd["fc.weight"].shape
    hw = fc_in // c2
    sd["fc.weight"] = sd["fc.weight"].reshape(out_dim, c2, hw)[:, p2, :].reshape(out_dim, fc_in)
    perms["conv2"] = p2

    return sd, perms


# ---------------------------------------------------------------------------
# Serialisation helpers
# ---------------------------------------------------------------------------

def save_checkpoint(sd: Dict[str, torch.Tensor], path: str,
                    config: Optional[dict] = None,
                    metadata: Optional[Dict[str, str]] = None) -> str:
    """Save `sd` as .safetensors; write `<stem>_config.json` beside it if given."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    save_file({k: v.contiguous() for k, v in sd.items()}, path, metadata=metadata)
    if config is not None:
        stem = os.path.splitext(os.path.basename(path))[0]
        cfg_path = os.path.join(os.path.dirname(os.path.abspath(path)),
                                f"{stem}_config.json")
        with open(cfg_path, "w") as f:
            json.dump(config, f, indent=1)
    return path


def bitwise_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Bit-exact comparison that treats NaNs with identical payloads as equal."""
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if a.dtype in (torch.float16, torch.bfloat16):
        return torch.equal(a.view(torch.int16), b.view(torch.int16))
    if a.dtype == torch.float32:
        return torch.equal(a.view(torch.int32), b.view(torch.int32))
    return torch.equal(a, b)


def state_dicts_bitwise_equal(a: Dict[str, torch.Tensor], b: Dict[str, torch.Tensor]) -> bool:
    return set(a) == set(b) and all(bitwise_equal(a[k], b[k]) for k in a)
