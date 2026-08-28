import torch
import pytest

from synapsefs.alignment.hungarian.align import align_hungarian
from synapsefs.alignment.engine import align_models_pcd, UnalignableCheckpointsError
from synapsefs.parser.topology import infer_permutation_groups

def test_hungarian_alignment():
    # Setup dummy cost matrix where the ideal matching is a shift of 1
    cost_matrix = torch.tensor([
        [10.,  1., 10., 10., 10.],
        [10., 10.,  1., 10., 10.],
        [10., 10., 10.,  1., 10.],
        [10., 10., 10., 10.,  1.],
        [ 1., 10., 10., 10., 10.]
    ])
    permutation = align_hungarian(cost_matrix, maximize=False)
    expected = torch.tensor([1, 2, 3, 4, 0])
    assert torch.equal(permutation, expected)

def test_pcd_alignment_mlp():
    torch.manual_seed(42)
    dtype = torch.float16
    
    # 3-layer MLP
    W1 = torch.randn(128, 64, dtype=dtype) * 0.02
    b1 = torch.randn(128, dtype=dtype) * 0.01
    W2 = torch.randn(64, 128, dtype=dtype) * 0.02
    b2 = torch.randn(64, dtype=dtype) * 0.01
    W3 = torch.randn(10, 64, dtype=dtype) * 0.02
    b3 = torch.randn(10, dtype=dtype) * 0.01

    model_a = {
        "fc1.weight": W1, "fc1.bias": b1,
        "fc2.weight": W2, "fc2.bias": b2,
        "fc3.weight": W3, "fc3.bias": b3
    }

    P1 = torch.randperm(128)
    P2 = torch.randperm(64)
    inv_P1 = torch.argsort(P1)
    inv_P2 = torch.argsort(P2)

    model_b = {
        "fc1.weight": W1[P1] + torch.randn_like(W1) * 0.0001,
        "fc1.bias": b1[P1] + torch.randn_like(b1) * 0.0001,
        "fc2.weight": W2[P2][:, P1] + torch.randn_like(W2) * 0.0001,
        "fc2.bias": b2[P2] + torch.randn_like(b2) * 0.0001,
        "fc3.weight": W3[:, P2] + torch.randn_like(W3) * 0.0001,
        "fc3.bias": b3 + torch.randn_like(b3) * 0.0001
    }

    shapes = {k: tuple(v.shape) for k, v in model_a.items()}
    groups = infer_permutation_groups(shapes)

    b_aligned, perms, metrics = align_models_pcd(model_a, model_b, groups, max_iters=5)
    
    g0_id = groups[0].group_id
    g1_id = groups[1].group_id
    
    assert torch.equal(perms[g0_id], inv_P1), "Group 1 permutation failed to recover ground truth!"
    assert torch.equal(perms[g1_id], inv_P2), "Group 2 permutation failed to recover ground truth!"
    assert metrics["is_alignable"] is True
    assert metrics["correlation"] > 0.99

def test_pcd_alignment_cnn():
    torch.manual_seed(42)
    dtype = torch.float16
    
    # Conv1 -> BN1 -> Conv2
    W1 = torch.randn(16, 3, 3, 3, dtype=dtype) * 0.02
    b1 = torch.randn(16, dtype=dtype) * 0.01
    bn1_w = torch.randn(16, dtype=dtype) * 0.01
    bn1_b = torch.randn(16, dtype=dtype) * 0.01
    bn1_mean = torch.randn(16, dtype=dtype) * 0.01
    bn1_var = torch.randn(16, dtype=dtype) * 0.01
    W2 = torch.randn(32, 16, 3, 3, dtype=dtype) * 0.02
    b2 = torch.randn(32, dtype=dtype) * 0.01

    model_a = {
        "conv1.weight": W1, "conv1.bias": b1,
        "bn1.weight": bn1_w, "bn1.bias": bn1_b,
        "bn1.running_mean": bn1_mean, "bn1.running_var": bn1_var,
        "conv2.weight": W2, "conv2.bias": b2
    }

    P1 = torch.randperm(16)
    inv_P1 = torch.argsort(P1)

    model_b = {
        "conv1.weight": W1[P1] + torch.randn_like(W1) * 0.0001,
        "conv1.bias": b1[P1] + torch.randn_like(b1) * 0.0001,
        "bn1.weight": bn1_w[P1] + torch.randn_like(bn1_w) * 0.0001,
        "bn1.bias": bn1_b[P1] + torch.randn_like(bn1_b) * 0.0001,
        "bn1.running_mean": bn1_mean[P1] + torch.randn_like(bn1_mean) * 0.0001,
        "bn1.running_var": bn1_var[P1] + torch.randn_like(bn1_var) * 0.0001,
        "conv2.weight": W2[:, P1, :, :] + torch.randn_like(W2) * 0.0001,
        "conv2.bias": b2 + torch.randn_like(b2) * 0.0001
    }

    shapes = {k: tuple(v.shape) for k, v in model_a.items()}
    groups = infer_permutation_groups(shapes)

    b_aligned, perms, metrics = align_models_pcd(model_a, model_b, groups, max_iters=5)
    g0_id = groups[0].group_id
    
    assert torch.equal(perms[g0_id], inv_P1), "CNN Conv/BN permutation failed to recover ground truth!"
    assert metrics["is_alignable"] is True
    assert metrics["correlation"] > 0.99

def test_unalignable_checkpoints():
    torch.manual_seed(42)
    W1 = torch.randn(64, 32) * 0.02
    W2 = torch.randn(10, 64) * 0.02
    model_a = {"fc1.weight": W1, "fc2.weight": W2}
    
    # Completely unrelated random weights
    model_unrelated = {"fc1.weight": torch.randn(64, 32) * 0.02, "fc2.weight": torch.randn(10, 64) * 0.02}
    shapes = {k: tuple(v.shape) for k, v in model_a.items()}
    groups = infer_permutation_groups(shapes)

    _, _, metrics = align_models_pcd(model_a, model_unrelated, groups, max_iters=5)
    assert metrics["is_alignable"] is False, "Unrelated model should be detected as unalignable!"
    
    # Strict mode should raise error
    with pytest.raises(UnalignableCheckpointsError):
        align_models_pcd(model_a, model_unrelated, groups, max_iters=5, strict_alignable=True)

if __name__ == "__main__":
    pytest.main([__file__])
