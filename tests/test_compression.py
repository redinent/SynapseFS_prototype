import torch
import pytest
from synapsefs.core.compression import compress_residual, decompress_residual

def test_compression_all_methods_and_dtypes():
    N, M = 128, 128
    for dtype in [torch.float16, torch.bfloat16, torch.float32]:
        base = torch.randn(N, M, dtype=dtype) * 0.02
        tuned = base + torch.randn(N, M, dtype=dtype) * 0.001

        methods = ["zstd", "range_cpp", "fmpp", "zigzag_bg_range", "bg_range"]
        for method in methods:
            compressed = compress_residual(tuned, base, method=method)
            decompressed = decompress_residual(compressed, base, method=method)
            # Verify exact bit-for-bit reconstruction
            view_type = torch.int16 if dtype in (torch.float16, torch.bfloat16) else torch.int32
            assert torch.equal(tuned.view(view_type), decompressed.view(view_type)), \
                f"Bit mismatch with dtype {dtype} and method {method}"

if __name__ == "__main__":
    pytest.main([__file__])
