import json
import struct
import re
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional

@dataclass
class TensorAxis:
    tensor_name: str
    axis: int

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

def load_config(config_path: str) -> dict:
    try:
        with open(config_path, 'r') as f:
            return json.load(f)
    except Exception:
        return {}

def _extract_numbers(name: str) -> List[int]:
    nums = re.findall(r'\d+', name)
    return [int(n) for n in nums]

def _get_prefix(name: str) -> str:
    """Extracts the prefix of the layer (e.g., 'layer.1.conv1.weight' -> 'layer.1.conv1')"""
    parts = name.split('.')
    return '.'.join(parts[:-1]) if len(parts) > 1 else name

def infer_permutation_groups(tensor_shapes: Dict[str, Tuple[int, ...]], config: Optional[dict] = None) -> List[PermutationGroup]:
    """
    Constructs the layer graph and identifies permutation groups for MLP and CNN architectures.
    Links 2D/4D weights with corresponding biases, normalization parameters (BatchNorm/LayerNorm),
    and the subsequent layer's input channels.
    """
    # 1. Identify all 2D+ weights (Linear out, in or Conv2d out, in, kH, kW)
    weights_nd = [k for k, shape in tensor_shapes.items() if len(shape) >= 2 and ('weight' in k or 'kernel' in k)]
    weights_nd.sort(key=_extract_numbers)
    
    # 1D parameters (biases, running stats, affine scales)
    params_1d = {k: shape[0] for k, shape in tensor_shapes.items() if len(shape) == 1}
    assigned_1d = set()

    groups_map: Dict[str, PermutationGroup] = {}
    
    for i, w_name in enumerate(weights_nd):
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
                
            p_nums = _extract_numbers(p_name)
            p_num = p_nums[0] if p_nums else -1
            
            # Match if:
            # a) same index (e.g., conv1 and bn1)
            # b) sequential index in nn.Sequential (e.g., layers.0 and layers.1)
            # c) common prefix
            is_bn_or_norm = ('bn' in p_name or 'norm' in p_name or 'mean' in p_name or 'var' in p_name)
            shares_index = (p_num == w_num)
            is_sequential_next = (p_num == w_num + 1 and 'layers' in p_name)
            
            if (is_bn_or_norm and shares_index) or is_sequential_next:
                group.axes.append(TensorAxis(p_name, 0))
                assigned_1d.add(p_name)

        # Link to next layer's input dimension (axis 1)
        if i + 1 < len(weights_nd):
            next_w = weights_nd[i + 1]
            next_shape = tensor_shapes[next_w]
            # Next layer's input channel is axis 1
            if next_shape[1] == out_dim:
                group.axes.append(TensorAxis(next_w, 1))
                
        groups_map[w_name] = group

    return list(groups_map.values())
