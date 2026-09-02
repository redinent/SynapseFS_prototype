import json
import os
import struct
import re
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional

@dataclass
class TensorAxis:
    tensor_name: str
    axis: int
    block_size: int = 1
    """
    Number of contiguous slots this axis dedicates to a single group element.

    ``1`` for ordinary axes (one row/column per channel or neuron). Greater than 1
    when a spatial map has been flattened into the axis: a conv layer with C output
    channels feeding ``flatten -> linear`` occupies ``C * H * W`` columns of the
    classifier weight, laid out channel-major (index ``c * H*W + s``). Permuting
    channel ``c`` therefore has to move a whole block of ``H*W`` columns, so the
    group permutation is expanded to a block permutation before it is applied.
    """

@dataclass
class PermutationGroup:
    group_id: str
    axes: List[TensorAxis] = field(default_factory=list)
    size: int = 0

def parse_safetensors_header(file_path: str) -> Dict[str, Tuple[int, ...]]:
    """
    Parses the safetensors header to extract tensor shapes without loading data.
    Uses pure Python standard library (no external safetensors package required).
    """
    with open(file_path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header_json = f.read(header_len).decode("utf-8")
        header = json.loads(header_json)
        return {k: tuple(v["shape"]) for k, v in header.items() if k != "__metadata__"}

#: Config node types that own a 2D/4D weight and therefore start a permutation group.
MAIN_LAYER_TYPES = ("conv2d", "conv1d", "conv3d", "linear", "dense", "fc")

#: Config node types that carry per-channel parameters riding on the previous layer's
#: output group (their channels are permuted with it, never independently).
NORM_LAYER_TYPES = ("batchnorm2d", "batchnorm1d", "batchnorm3d", "batchnorm",
                    "layernorm", "groupnorm", "instancenorm2d")

#: Config node types that reshape a spatial map into a flat feature vector. Crossing
#: one turns the next layer's input axis into a *blocked* axis.
FLATTEN_LAYER_TYPES = ("flatten", "reshape", "view")


def load_config(config_path: Optional[str]) -> dict:
    """
    Load a checkpoint's accompanying `config.json`.

    Returns `{}` for a missing or unreadable file so callers can treat "no config" and
    "bad config" identically -- topology inference always has a shape-only fallback.
    """
    if not config_path:
        return {}
    try:
        with open(config_path, 'r') as f:
            cfg = json.load(f)
        return cfg if isinstance(cfg, dict) else {}
    except (OSError, ValueError):
        return {}


def find_config_for_checkpoint(checkpoint_path: str) -> Optional[str]:
    """
    Locate the `config.json` that ships alongside a checkpoint.

    The problem statement says evaluated checkpoints "will be accompanied by standard
    `config.json` files". Both shipped fixtures use the `<stem>_config.json` form, so
    that is tried first, then a plain `config.json` in the same directory. Returns None
    when neither exists.
    """
    directory = os.path.dirname(os.path.abspath(checkpoint_path))
    stem = os.path.splitext(os.path.basename(checkpoint_path))[0]
    for candidate in (f"{stem}_config.json", f"{stem}.config.json", "config.json"):
        path = os.path.join(directory, candidate)
        if os.path.isfile(path):
            return path
    return None


def groups_to_json(groups: List['PermutationGroup']) -> dict:
    """
    Serialise permutation groups for storage in a `.syndiff` container header.

    Deliberately compact. A tensor name appears in several groups (once as a producer
    axis, once as the next layer's input axis), and the header is paid for in every
    artifact, so names are interned into one list and axes reference them by index:

        {"n": [names...], "g": [[group_id, size, [[name_idx, axis, block], ...]], ...]}

    On the small fixtures this is roughly half the size of the obvious
    dict-per-axis encoding.
    """
    names: List[str] = []
    index: Dict[str, int] = {}

    def name_idx(n: str) -> int:
        if n not in index:
            index[n] = len(names)
            names.append(n)
        return index[n]

    packed = [
        [g.group_id, g.size, [[name_idx(ax.tensor_name), ax.axis, ax.block_size] for ax in g.axes]]
        for g in groups
    ]
    return {"n": names, "g": packed}


def groups_from_json(raw) -> List['PermutationGroup']:
    """
    Inverse of `groups_to_json`.

    Also accepts the verbose dict-per-axis form so a container written by any earlier
    build stays readable.
    """
    groups: List[PermutationGroup] = []

    if isinstance(raw, dict):
        names = raw.get("n", [])
        for group_id, size, axes in raw.get("g", []):
            groups.append(PermutationGroup(
                group_id=group_id,
                axes=[TensorAxis(names[i], axis, block) for i, axis, block in axes],
                size=size,
            ))
        return groups

    for g in raw or []:
        axes = [
            TensorAxis(a["tensor_name"], a["axis"], a.get("block_size", 1))
            for a in g.get("axes", [])
        ]
        groups.append(PermutationGroup(group_id=g["group_id"], axes=axes, size=g.get("size", 0)))
    return groups

def _extract_numbers(name: str) -> List[int]:
    nums = re.findall(r'\d+', name)
    return [int(n) for n in nums]

def _depth_sort_key(name: str) -> Tuple[int, List[int]]:
    """
    Orders weights by inferred network depth.

    Sorting on the embedded integers alone puts digit-less names *first*, because an empty
    list compares smallest. Classifier heads are conventionally digit-less (`fc.weight`,
    `classifier.weight`, `head.weight`), so they were being treated as the first layer and
    the layer feeding them never found a successor -- which also suppresses the
    conv -> flatten -> linear link for the most common CNN naming convention.
    Digit-less names therefore sort last, keeping their relative order (stable sort).
    """
    nums = _extract_numbers(name)
    return (1, []) if not nums else (0, nums)

def _get_prefix(name: str) -> str:
    """Extracts the prefix of the layer (e.g., 'layer.1.conv1.weight' -> 'layer.1.conv1')"""
    parts = name.split('.')
    return '.'.join(parts[:-1]) if len(parts) > 1 else name

def _infer_flatten_block_size(
    cur_shape: Tuple[int, ...],
    next_shape: Tuple[int, ...],
    out_dim: int
) -> int:
    """
    Detects a ``conv2d -> flatten -> linear`` boundary and returns the spatial block size.

    Returns the number of flattened spatial slots (H*W) that each output channel of the
    conv layer occupies in the following linear layer's input axis, or 0 when the two
    layers are not separated by a flatten.

    The signature is: the producer is 4D (Conv2d), the consumer is 2D (Linear), and the
    consumer's ``in_features`` is a strict multiple of the producer's ``out_channels``.
    Inference is deliberately shape-only (never config-derived) so that the encode and
    decode paths, which each re-derive the groups independently, can never disagree about
    the layout.

    A strict multiple is weaker evidence than an exact match, so the caller additionally
    requires the producer to be the deepest conv in the model: if the depth ordering is
    unreliable (see `_depth_sort_key`) it is better to leave the boundary unlinked than to
    block-permute the wrong pair of layers.
    """
    if len(cur_shape) != 4 or len(next_shape) != 2:
        return 0
    next_in = next_shape[1]
    if out_dim <= 0 or next_in <= out_dim:
        return 0
    if next_in % out_dim != 0:
        return 0
    return next_in // out_dim


def _config_main_layers(config: dict) -> List[dict]:
    """
    Extract the parameterised layers from a `config.json`, in graph order, annotating
    each with whether a flatten separates it from its predecessor.

    Returns [] for a config whose shape is not the one the problem statement
    describes, which sends the caller back to shape-only inference.
    """
    layers = config.get("layers")
    if not isinstance(layers, list):
        return []

    main: List[dict] = []
    flatten_pending = False
    for node in layers:
        if not isinstance(node, dict):
            continue
        ntype = str(node.get("type", "")).lower()
        if ntype in FLATTEN_LAYER_TYPES:
            flatten_pending = True
            continue
        if ntype not in MAIN_LAYER_TYPES:
            # relu / pool / dropout / norm: no weight of its own to anchor a group.
            continue

        out_dim = node.get("out_channels", node.get("out_features"))
        in_dim = node.get("in_channels", node.get("in_features"))
        if not isinstance(out_dim, int) or not isinstance(in_dim, int):
            return []
        main.append({
            "type": ntype,
            "in": in_dim,
            "out": out_dim,
            "kernel_size": node.get("kernel_size"),
            "flatten_before": flatten_pending,
        })
        flatten_pending = False
    return main


def _match_config_layers_to_tensors(
    main_layers: List[dict],
    tensor_shapes: Dict[str, Tuple[int, ...]],
    candidate_names: List[str]
) -> Optional[List[str]]:
    """
    Align config layers to weight tensors by shape, in config order.

    Matching on *shape* rather than on name ordering is what makes the config useful:
    `_depth_sort_key` sorts on embedded integers, so an interleaved naming scheme
    (`features.0` / `classifier.0`, i.e. VGG and AlexNet) gets an unreliable depth
    order and the flatten boundary is left unlinked. The config states the order
    directly.

    Returns one tensor name per config layer, or None if the correspondence is not
    exact -- a config that does not describe this checkpoint must not be trusted to
    link layers, so the caller falls back to shape-only inference.
    """
    if len(main_layers) != len(candidate_names):
        return None

    remaining = list(candidate_names)
    matched: List[str] = []
    for layer in main_layers:
        wanted_out, wanted_in = layer["out"], layer["in"]
        pick = None
        for name in remaining:
            shape = tensor_shapes[name]
            if shape[0] != wanted_out or shape[1] != wanted_in:
                continue
            is_conv = len(shape) == 4
            if is_conv != layer["type"].startswith("conv"):
                continue
            pick = name
            break
        if pick is None:
            return None
        remaining.remove(pick)
        matched.append(pick)
    return matched


def _config_link_plan(
    config: dict,
    tensor_shapes: Dict[str, Tuple[int, ...]],
    candidate_names: List[str]
) -> Tuple[Optional[Dict[str, Tuple[str, int]]], Optional[List[str]]]:
    """
    Build `{producer_weight: (consumer_weight, block_size)}` from a `config.json`,
    together with the weight tensors in true graph order.

    The config is authoritative about two things shape heuristics can only guess at:
    which layer feeds which, and whether a `flatten` sits between them. When it does,
    the consumer's input axis is blocked with `in_features // out_channels` contiguous
    columns per producer channel.

    Returns None whenever the config does not describe this checkpoint exactly, so a
    stale or mismatched config degrades to the heuristic rather than mis-linking.
    """
    main_layers = _config_main_layers(config)
    if not main_layers:
        return None, None

    matched = _match_config_layers_to_tensors(main_layers, tensor_shapes, candidate_names)
    if matched is None:
        return None, None

    plan: Dict[str, Tuple[str, int]] = {}
    for i in range(len(main_layers) - 1):
        cur, nxt = main_layers[i], main_layers[i + 1]
        out_dim, next_in = cur["out"], nxt["in"]
        if out_dim <= 0:
            continue
        if nxt["flatten_before"]:
            if next_in % out_dim != 0:
                # The config contradicts itself; refuse to guess a block size.
                return None, None
            block = next_in // out_dim
        elif next_in == out_dim:
            block = 1
        else:
            # Config says these are adjacent but the widths cannot be reconciled.
            continue
        plan[matched[i]] = (matched[i + 1], block)
    return plan, matched


def infer_permutation_groups(tensor_shapes: Dict[str, Tuple[int, ...]], config: Optional[dict] = None) -> List[PermutationGroup]:
    """
    Constructs the layer graph and identifies permutation groups for MLP and CNN architectures.
    Links 2D/4D weights with corresponding biases, normalization parameters (BatchNorm/LayerNorm),
    and the subsequent layer's input channels. Handles multi-branch ResNet residual shortcuts
    by locking shortcut branches to their corresponding block output/input groups.
    """
    # 1. Identify all 2D+ weights (Linear out, in or Conv2d out, in, kH, kW)
    weights_nd = [k for k, shape in tensor_shapes.items() if len(shape) >= 2 and ('weight' in k or 'kernel' in k)]
    
    # Separate main branch weights from shortcut/downsample weights
    main_weights = [w for w in weights_nd if 'downsample' not in w and 'shortcut' not in w]
    shortcut_weights = [w for w in weights_nd if 'downsample' in w or 'shortcut' in w]
    
    main_weights.sort(key=_depth_sort_key)
    shortcut_weights.sort(key=_depth_sort_key)

    # The flatten always sits behind the last conv, so only that conv may claim a
    # block-structured link into a linear layer. This guard exists because shape-only
    # inference cannot see a flatten node; with a config it is unnecessary.
    conv_weights = [w for w in main_weights if len(tensor_shapes[w]) == 4]
    deepest_conv = conv_weights[-1] if conv_weights else None

    # A `config.json`, when it describes this exact checkpoint, states the layer
    # succession and the flatten boundaries outright. It is used only for the
    # inter-layer link (axis 1 and its block size) -- the part shape heuristics get
    # wrong -- while 1-D parameter binding stays name/shape driven below.
    config_plan, config_order = _config_link_plan(config or {}, tensor_shapes, main_weights)

    if config_order is not None:
        # Solve groups in true graph order. PCD is coordinate descent: a group solved
        # against a still-scrambled neighbour can settle on a wrong permutation and the
        # iteration then converges to that. `main_weights` is ordered by
        # `_depth_sort_key`, which is unreliable for interleaved module paths -- for
        # `features.*` / `classifier.*` it puts the classifier head *between* the two
        # conv layers, so the head was solved before the layer feeding it. The config
        # states the real order, so use it.
        main_weights = config_order + [w for w in main_weights if w not in config_order]

    # 1D parameters (biases, running stats, affine scales)
    params_1d = {k: shape[0] for k, shape in tensor_shapes.items() if len(shape) == 1}
    assigned_1d = set()

    # Module prefixes that own a 2D/4D weight. A 1-D parameter under one of these
    # belongs to *that* layer's own output group and to no other -- the
    # `is_sequential_next` rule below exists for `Sequential(Linear, BatchNorm)`, where
    # `layers.N+1` is a normalisation with no weight matrix of its own. In a plain MLP,
    # `layers.N+1` is the next Linear, so the rule was pulling `layers.N+1.bias` into
    # layer N's group as well, contaminating that group's Hungarian cost with a bias
    # that belongs to the next layer. Measured effect on a 7-layer 512-wide MLP with
    # ground-truth permutations: correlation 0.7881 -> 1.0000.
    main_prefixes = {_get_prefix(w) for w in main_weights}

    groups_map: Dict[str, PermutationGroup] = {}
    
    for i, w_name in enumerate(main_weights):
        shape = tensor_shapes[w_name]
        out_dim = shape[0]
        w_nums = _extract_numbers(w_name)
        w_num = w_nums[0] if w_nums else i
        
        group = PermutationGroup(group_id=f"group_{i}_{w_name}", size=out_dim)
        group.axes.append(TensorAxis(w_name, 0))
        
        # Link direct layer bias (e.g., conv1.bias or layers.0.bias)
        prefix = _get_prefix(w_name)
        bias_name = prefix + '.bias'
        if bias_name in params_1d and params_1d[bias_name] == out_dim:
            group.axes.append(TensorAxis(bias_name, 0))
            assigned_1d.add(bias_name)
            
        # Link normalization parameters (bn1.*, norm1.*, or sequential layers.(w_num+1).*)
        for p_name, p_size in params_1d.items():
            if p_name in assigned_1d:
                continue
            if p_size != out_dim:
                continue
                
            p_prefix = _get_prefix(p_name)
            if p_prefix in main_prefixes and p_prefix != prefix:
                # Owned by a different weighted layer; only that layer may claim it.
                continue

            p_nums = _extract_numbers(p_name)
            p_num = p_nums[0] if p_nums else -1
            
            is_bn_or_norm = ('bn' in p_name or 'norm' in p_name or 'mean' in p_name or 'var' in p_name)
            shares_index = (p_num == w_num)
            is_sequential_next = (p_num == w_num + 1 and 'layers' in p_name)
            
            if (is_bn_or_norm and shares_index) or is_sequential_next:
                group.axes.append(TensorAxis(p_name, 0))
                assigned_1d.add(p_name)

        # Link to next main layer's input dimension (axis 1)
        if config_plan is not None and w_name in config_plan:
            next_w, block = config_plan[w_name]
            group.axes.append(TensorAxis(next_w, 1, block_size=block))
        elif config_plan is not None:
            # The config covers this model and simply says this layer feeds nothing
            # (it is the head). Do not let the heuristic invent a successor.
            pass
        elif i + 1 < len(main_weights):
            next_w = main_weights[i + 1]
            next_shape = tensor_shapes[next_w]
            if next_shape[1] == out_dim:
                group.axes.append(TensorAxis(next_w, 1))
            elif w_name == deepest_conv:
                # conv -> flatten -> linear: the classifier's input axis holds H*W
                # contiguous columns per channel, so link it as a block axis.
                block = _infer_flatten_block_size(shape, next_shape, out_dim)
                if block:
                    group.axes.append(TensorAxis(next_w, 1, block_size=block))

        groups_map[w_name] = group

    # 2. Lock shortcut / downsample branches to block output & input groups
    for sc_w in shortcut_weights:
        sc_shape = tensor_shapes[sc_w]
        sc_out, sc_in = sc_shape[0], sc_shape[1]
        sc_prefix = _get_prefix(sc_w)
        
        # Find matching main block output group with same prefix/block number
        matched_out_group = None
        for w_name in main_weights:
            if _get_prefix(w_name).split('.')[0] == sc_prefix.split('.')[0] and tensor_shapes[w_name][0] == sc_out:
                matched_out_group = groups_map[w_name]
        
        if matched_out_group is not None:
            matched_out_group.axes.append(TensorAxis(sc_w, 0))
            # Link shortcut bias / bn if present
            for p_name in params_1d:
                if sc_prefix in p_name and p_name not in assigned_1d:
                    matched_out_group.axes.append(TensorAxis(p_name, 0))
                    assigned_1d.add(p_name)

    return list(groups_map.values())

