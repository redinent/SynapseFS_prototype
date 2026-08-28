import time
import torch

from synapsefs.core.compression import compress_residual, decompress_residual
from synapsefs.alignment.hungarian.align import align_hungarian

try:
    import zstandard as zstd
    HAS_ZSTD = True
except ImportError:
    HAS_ZSTD = False

def benchmark_compression(N=2048, M=2048, dtype=torch.float16, noise_std=0.0001):
    dtype_name = str(dtype).split(".")[-1]
    print(f"==================================================================")
    print(f"Benchmarking Compression for {N}x{M} {dtype_name} Tensor")
    print(f"==================================================================")
    
    # 1. Generate two separate random models (Evaluation fixture precision: fp16/bf16)
    # Typical weights are roughly N(0, 0.02)
    model_a = torch.randn(N, M, dtype=dtype) * 0.02
    
    # Simulate a fine-tuned model (same architecture, trained from same base)
    # Permuted version of A + typical fine-tuning update (e.g. std=0.0001)
    true_perm = torch.randperm(N)
    noise = torch.randn(N, M, dtype=dtype) * noise_std
    model_b = model_a[true_perm] + noise
    
    # 2. Align Model B to Model A using Hungarian
    print("Aligning Model B to Model A using Hungarian Algorithm...")
    t_align_start = time.time()
    a_f32 = model_a.float()
    b_f32 = model_b.float()
    a_norm = a_f32 / a_f32.norm(dim=1, keepdim=True)
    b_norm = b_f32 / b_f32.norm(dim=1, keepdim=True)
    cost_matrix = -torch.mm(b_norm, a_norm.t())
    
    perm_b_to_a = align_hungarian(cost_matrix, maximize=False)
    inv_perm = torch.argsort(perm_b_to_a)
    b_aligned = model_b[inv_perm]
    align_time = time.time() - t_align_start
    print(f"  Alignment finished in {align_time:.4f}s")
    
    original_size = b_aligned.element_size() * b_aligned.nelement()
    print(f"Original uncompressed size ({dtype_name}): {original_size / 1024 / 1024:.2f} MB")
    print()
    
    view_type = torch.int16 if dtype in (torch.float16, torch.bfloat16) else torch.int32

    results = []

    def run_method(name, method_key):
        print(f"Running {name}...")
        t0 = time.time()
        comp = compress_residual(b_aligned, model_a, method=method_key)
        enc_time = time.time() - t0
        
        comp_size = len(comp)
        ratio = (comp_size / original_size) * 100.0
        
        t0 = time.time()
        recon = decompress_residual(comp, model_a, method=method_key)
        dec_time = time.time() - t0
        
        exact = torch.equal(b_aligned.view(view_type), recon.view(view_type))
        assert exact, f"Reconstruction failed for {name}!"
        
        print(f"  Encode Time: {enc_time:.4f}s | Decode Time: {dec_time:.4f}s")
        print(f"  Compressed Size: {comp_size / 1024 / 1024:.2f} MB ({ratio:.2f}%)")
        print(f"  Exact bit reconstruction: {exact}")
        print()
        results.append((name, ratio, comp_size, enc_time, dec_time))

    # 1. FM-Delta [Range Coding]
    run_method("1. FM-Delta [Range Coding]", "range_cpp")

    # 2. FM++ [Chunk-Parallel Prefix Range Coding]
    run_method("2. FM++ [Chunk-Parallel Prefix Range Coding]", "fmpp")

    # 3. FM-Delta [ZigZag Diff + Byte Grouping + Range Coding]
    run_method("3. FM-Delta [ZigZag Diff + Byte Grouping + Range Coding]", "zigzag_bg_range")

    # 4. FM-Delta [Raw Diff + Byte Grouping + Range Coding]
    run_method("4. FM-Delta [Raw Diff + Byte Grouping + Range Coding]", "bg_range")

    # 5. FM-Delta [Byte Grouping + Zstd]
    run_method("5. FM-Delta [Byte Grouping + Zstd]", "zstd")

    # 6. Baseline: Raw bitcast subtraction + Zstd
    if HAS_ZSTD:
        print("Running 6. Baseline: Raw Subtraction + Zstd...")
        t0 = time.time()
        raw_delta = (b_aligned.view(view_type) - model_a.view(view_type)).cpu().numpy().tobytes()
        cctx = zstd.ZstdCompressor(level=3)
        comp_base = cctx.compress(raw_delta)
        enc_time = time.time() - t0
        base_size = len(comp_base)
        ratio = (base_size / original_size) * 100.0
        
        t0 = time.time()
        dctx = zstd.ZstdDecompressor()
        decomp_delta = dctx.decompress(comp_base)
        dec_time = time.time() - t0
        print(f"  Encode Time: {enc_time:.4f}s | Decode Time: {dec_time:.4f}s")
        print(f"  Compressed Size: {base_size / 1024 / 1024:.2f} MB ({ratio:.2f}%)")
        print()
        results.append(("6. Baseline: Raw Subtraction + Zstd", ratio, base_size, enc_time, dec_time))

    # ---------------------------------------------------------
    # Summary Table
    # ---------------------------------------------------------
    print(f"==================================================================")
    print(f"--- SUMMARY ({dtype_name}, noise_std={noise_std}) ---")
    print(f"{'Method':<52} | {'Ratio':<8} | {'Size (MB)':<9} | {'Enc Time':<9} | {'Dec Time':<9}")
    print("-" * 96)
    for name, ratio, sz, enc_t, dec_t in results:
        print(f"{name:<52} | {ratio:>6.2f}%  | {sz / 1024 / 1024:>7.2f} MB | {enc_t:>7.4f}s  | {dec_t:>7.4f}s")
    print("==================================================================")
    print()

if __name__ == "__main__":
    # Benchmark in fp16 with Hungarian alignment
    benchmark_compression(2048, 2048, dtype=torch.float16, noise_std=0.0001)
