import time
import torch
from synapsefs.parser.topology import infer_permutation_groups
from synapsefs.alignment.hungarian.align import align_hungarian
from synapsefs.alignment.engine import align_models_pcd
from synapsefs.core.compression import compress_residual

def benchmark_alignment_comparison():
    torch.manual_seed(42)
    device = torch.device("cpu")
    dtype = torch.float16

    print("==================================================================")
    print("SynapseFS Alignment Engine Benchmark: Naive Hungarian vs PCD")
    print("==================================================================")
    print()

    # -------------------------------------------------------------
    # Experiment 1: 3-Layer MLP Architecture (784 -> 1024 -> 512 -> 10)
    # -------------------------------------------------------------
    print("--- Experiment 1: 3-Layer MLP (784 -> 1024 -> 512 -> 10) ---")
    W1 = torch.randn(1024, 784, dtype=dtype, device=device) * 0.02
    b1 = torch.randn(1024, dtype=dtype, device=device) * 0.01
    W2 = torch.randn(512, 1024, dtype=dtype, device=device) * 0.02
    b2 = torch.randn(512, dtype=dtype, device=device) * 0.01
    W3 = torch.randn(10, 512, dtype=dtype, device=device) * 0.02
    b3 = torch.randn(10, dtype=dtype, device=device) * 0.01

    model_a = {
        "fc1.weight": W1, "fc1.bias": b1,
        "fc2.weight": W2, "fc2.bias": b2,
        "fc3.weight": W3, "fc3.bias": b3
    }

    # Ground truth random permutations for hidden units
    P1 = torch.randperm(1024, device=device)
    P2 = torch.randperm(512, device=device)
    inv_P1 = torch.argsort(P1)
    inv_P2 = torch.argsort(P2)

    # Model B: Permuted weights + fine-tuning noise (std=0.0001)
    noise_std = 0.0001
    model_b = {
        "fc1.weight": W1[P1] + torch.randn_like(W1) * noise_std,
        "fc1.bias": b1[P1] + torch.randn_like(b1) * noise_std,
        "fc2.weight": W2[P2][:, P1] + torch.randn_like(W2) * noise_std,
        "fc2.bias": b2[P2] + torch.randn_like(b2) * noise_std,
        "fc3.weight": W3[:, P2] + torch.randn_like(W3) * noise_std,
        "fc3.bias": b3 + torch.randn_like(b3) * noise_std,
    }

    shapes = {k: tuple(v.shape) for k, v in model_a.items()}
    groups = infer_permutation_groups(shapes)
    total_bytes = sum(v.numel() * v.element_size() for v in model_a.values())

    # Raw unaligned baseline
    raw_l2 = sum(torch.norm(model_a[k].float() - model_b[k].float()).item()**2 for k in model_a)**0.5
    raw_comp = sum(len(compress_residual(model_b[k], model_a[k], method="fmpp")) for k in model_a)

    # 1. Naive Isolated Hungarian (matches rows independently without coupling)
    t0 = time.time()
    b_naive = {k: v.clone() for k, v in model_b.items()}
    
    # fc1 match
    cost1 = -torch.mm(b_naive["fc1.weight"].float(), model_a["fc1.weight"].float().t())
    p1_n = align_hungarian(cost1, maximize=False)
    inv_p1_n = torch.argsort(p1_n)
    b_naive["fc1.weight"] = b_naive["fc1.weight"][inv_p1_n]
    b_naive["fc1.bias"] = b_naive["fc1.bias"][inv_p1_n]
    
    # fc2 match (ignores input permutation from fc1)
    cost2 = -torch.mm(b_naive["fc2.weight"].float(), model_a["fc2.weight"].float().t())
    p2_n = align_hungarian(cost2, maximize=False)
    inv_p2_n = torch.argsort(p2_n)
    b_naive["fc2.weight"] = b_naive["fc2.weight"][inv_p2_n]
    b_naive["fc2.bias"] = b_naive["fc2.bias"][inv_p2_n]
    naive_time = time.time() - t0

    acc_p1_naive = (inv_p1_n == inv_P1).float().mean().item() * 100.0
    acc_p2_naive = (inv_p2_n == inv_P2).float().mean().item() * 100.0
    naive_acc = (acc_p1_naive + acc_p2_naive) / 2.0
    naive_l2 = sum(torch.norm(model_a[k].float() - b_naive[k].float()).item()**2 for k in model_a)**0.5
    naive_comp = sum(len(compress_residual(b_naive[k], model_a[k], method="fmpp")) for k in model_a)

    # 2. Permutation Coordinate Descent (PCD)
    t0 = time.time()
    b_pcd, perms_pcd, metrics = align_models_pcd(model_a, model_b, groups, max_iters=5)
    pcd_time = time.time() - t0

    g0_id = groups[0].group_id
    g1_id = groups[1].group_id
    acc_p1_pcd = (perms_pcd[g0_id] == inv_P1).float().mean().item() * 100.0
    acc_p2_pcd = (perms_pcd[g1_id] == inv_P2).float().mean().item() * 100.0
    pcd_acc = (acc_p1_pcd + acc_p2_pcd) / 2.0
    pcd_l2 = metrics["final_l2_dist"]
    pcd_comp = sum(len(compress_residual(b_pcd[k], model_a[k], method="fmpp")) for k in model_a)

    print(f"{'Method':<32} | {'Accuracy':<10} | {'L2 Dist':<10} | {'Comp Ratio':<10} | {'Time':<8}")
    print("-" * 78)
    print(f"{'0. Raw Unaligned Baseline':<32} | {'0.00%':>10} | {raw_l2:>10.4f} | {raw_comp/total_bytes*100:>8.2f}%  | {'N/A':>7}")
    print(f"{'1. Naive Isolated Hungarian':<32} | {naive_acc:>8.2f}% | {naive_l2:>10.4f} | {naive_comp/total_bytes*100:>8.2f}%  | {naive_time:>6.4f}s")
    print(f"{'2. Permutation Coord Descent (PCD)':<32} | {pcd_acc:>8.2f}% | {pcd_l2:>10.4f} | {pcd_comp/total_bytes*100:>8.2f}%  | {pcd_time:>6.4f}s")
    print()

    # -------------------------------------------------------------
    # Experiment 2: CNN Architecture with Conv2d + BatchNorm
    # -------------------------------------------------------------
    print("--- Experiment 2: CNN with Conv2d + BatchNorm ---")
    cnn_a = {
        "conv1.weight": torch.randn(64, 3, 3, 3, dtype=dtype) * 0.02,
        "conv1.bias": torch.randn(64, dtype=dtype) * 0.01,
        "bn1.weight": torch.randn(64, dtype=dtype) * 0.01,
        "bn1.bias": torch.randn(64, dtype=dtype) * 0.01,
        "bn1.running_mean": torch.randn(64, dtype=dtype) * 0.01,
        "bn1.running_var": torch.randn(64, dtype=dtype) * 0.01,
        "conv2.weight": torch.randn(128, 64, 3, 3, dtype=dtype) * 0.02,
        "conv2.bias": torch.randn(128, dtype=dtype) * 0.01,
    }

    P_conv1 = torch.randperm(64)
    inv_P_conv1 = torch.argsort(P_conv1)

    cnn_b = {
        "conv1.weight": cnn_a["conv1.weight"][P_conv1] + torch.randn_like(cnn_a["conv1.weight"]) * noise_std,
        "conv1.bias": cnn_a["conv1.bias"][P_conv1] + torch.randn_like(cnn_a["conv1.bias"]) * noise_std,
        "bn1.weight": cnn_a["bn1.weight"][P_conv1] + torch.randn_like(cnn_a["bn1.weight"]) * noise_std,
        "bn1.bias": cnn_a["bn1.bias"][P_conv1] + torch.randn_like(cnn_a["bn1.bias"]) * noise_std,
        "bn1.running_mean": cnn_a["bn1.running_mean"][P_conv1] + torch.randn_like(cnn_a["bn1.running_mean"]) * noise_std,
        "bn1.running_var": cnn_a["bn1.running_var"][P_conv1] + torch.randn_like(cnn_a["bn1.running_var"]) * noise_std,
        "conv2.weight": cnn_a["conv2.weight"][:, P_conv1, :, :] + torch.randn_like(cnn_a["conv2.weight"]) * noise_std,
        "conv2.bias": cnn_a["conv2.bias"] + torch.randn_like(cnn_a["conv2.bias"]) * noise_std,
    }

    cnn_shapes = {k: tuple(v.shape) for k, v in cnn_a.items()}
    cnn_groups = infer_permutation_groups(cnn_shapes)
    cnn_bytes = sum(v.numel() * v.element_size() for v in cnn_a.values())

    raw_cnn_l2 = sum(torch.norm(cnn_a[k].float() - cnn_b[k].float()).item()**2 for k in cnn_a)**0.5
    raw_cnn_comp = sum(len(compress_residual(cnn_b[k], cnn_a[k], method="fmpp")) for k in cnn_a)

    t0 = time.time()
    b_cnn_pcd, perms_cnn, cnn_metrics = align_models_pcd(cnn_a, cnn_b, cnn_groups, max_iters=5)
    cnn_pcd_time = time.time() - t0

    rec_p_conv1 = perms_cnn[cnn_groups[0].group_id]
    cnn_acc = (rec_p_conv1 == inv_P_conv1).float().mean().item() * 100.0
    cnn_pcd_l2 = cnn_metrics["final_l2_dist"]
    cnn_pcd_comp = sum(len(compress_residual(b_cnn_pcd[k], cnn_a[k], method="fmpp")) for k in cnn_a)

    print(f"{'Method':<32} | {'Accuracy':<10} | {'L2 Dist':<10} | {'Comp Ratio':<10} | {'Time':<8}")
    print("-" * 78)
    print(f"{'0. Raw Unaligned Baseline':<32} | {'0.00%':>10} | {raw_cnn_l2:>10.4f} | {raw_cnn_comp/cnn_bytes*100:>8.2f}%  | {'N/A':>7}")
    print(f"{'2. Permutation Coord Descent (PCD)':<32} | {cnn_acc:>8.2f}% | {cnn_pcd_l2:>10.4f} | {cnn_pcd_comp/cnn_bytes*100:>8.2f}%  | {cnn_pcd_time:>6.4f}s")
    print()

    # -------------------------------------------------------------
    # Experiment 3: Unalignable Checkpoint Detection (Requirement 1.h)
    # -------------------------------------------------------------
    print("--- Experiment 3: Unalignable Checkpoint Detection (Requirement 1.h) ---")
    unrelated_b = {k: torch.randn_like(v) * 0.02 for k, v in model_a.items()}
    _, _, unalign_metrics = align_models_pcd(model_a, unrelated_b, groups, max_iters=5)
    print(f"Post-alignment correlation score on unrelated model: {unalign_metrics['correlation']:.4f}")
    print(f"Is alignable flag: {unalign_metrics['is_alignable']} (Expected: False)")
    print(f"Explicit rejection triggered: {not unalign_metrics['is_alignable']}")
    print("==================================================================")

if __name__ == "__main__":
    benchmark_alignment_comparison()
