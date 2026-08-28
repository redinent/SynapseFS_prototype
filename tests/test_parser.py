from synapsefs.parser.topology import infer_permutation_groups, TensorAxis

def test_heuristic_parser_mlp():
    # Mock shapes for a simple MLP
    # layer1: 128 in, 256 out
    # layer2: 256 in, 64 out
    tensor_shapes = {
        "layer1.weight": (256, 128),
        "layer1.bias": (256,),
        "layer2.weight": (64, 256),
        "layer2.bias": (64,)
    }
    
    groups = infer_permutation_groups(tensor_shapes)
    
    # Expect 2 groups (one for layer1's output, one for layer2's output)
    assert len(groups) == 2
    
    # Group 1 should cover layer1.weight out_dim(0), layer1.bias out_dim(0), and layer2.weight in_dim(1)
    g1 = groups[0]
    assert g1.size == 256
    axes = {(ax.tensor_name, ax.axis) for ax in g1.axes}
    assert axes == {("layer1.weight", 0), ("layer1.bias", 0), ("layer2.weight", 1)}
    
    # Group 2 should cover layer2.weight out_dim(0) and layer2.bias out_dim(0)
    g2 = groups[1]
    assert g2.size == 64
    axes2 = {(ax.tensor_name, ax.axis) for ax in g2.axes}
    assert axes2 == {("layer2.weight", 0), ("layer2.bias", 0)}

def test_heuristic_parser_cnn():
    # Mock shapes for a simple CNN (Conv2d -> BatchNorm2d)
    tensor_shapes = {
        "conv1.weight": (64, 3, 3, 3), # out_channels, in_channels, kH, kW
        "conv1.bias": (64,),
        "bn1.weight": (64,),
        "bn1.bias": (64,),
        "bn1.running_mean": (64,),
        "bn1.running_var": (64,),
        "conv2.weight": (128, 64, 3, 3),
    }
    
    groups = infer_permutation_groups(tensor_shapes)
    
    assert len(groups) >= 1
    g1 = groups[0]
    assert g1.size == 64
    
    axes = {(ax.tensor_name, ax.axis) for ax in g1.axes}
    
    expected_axes = {
        ("conv1.weight", 0),
        ("conv1.bias", 0),
        ("bn1.weight", 0),
        ("bn1.bias", 0),
        ("bn1.running_mean", 0),
        ("bn1.running_var", 0),
        ("conv2.weight", 1),
    }
    assert axes == expected_axes

if __name__ == "__main__":
    import pytest
    pytest.main([__file__])
