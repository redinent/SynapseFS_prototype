"""FM-Delta mapping + FM++ range coder: bit-exactness across dtypes and edge values."""
import math

import pytest
import torch

from synapsefs.core.compression import (
    compress_residual,
    decompress_residual,
    decompress_residual_range,
    float_to_unsigned_int,
    unsigned_int_to_float,
    fmpp_chunk_size,
    RAW_PASSTHROUGH_METHOD,
)

FLOAT_DTYPES = [torch.float16, torch.bfloat16, torch.float32]


def _bits(t: torch.Tensor) -> torch.Tensor:
    if t.dtype in (torch.float16, torch.bfloat16):
        return t.view(torch.int16)
    return t.view(torch.int32)


@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_fm_delta_mapping_is_bijective(dtype):
    g = torch.Generator().manual_seed(0)
    t = torch.randn(4096, generator=g).to(dtype)
    back = unsigned_int_to_float(float_to_unsigned_int(t), dtype)
    assert torch.equal(_bits(t), _bits(back))


@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_fm_delta_mapping_is_monotonic(dtype):
    # Monotonicity over ordinary ordered floats is what makes nearby weights map to
    # small integer deltas.
    vals = torch.tensor([-100.0, -1.0, -1e-3, 0.0, 1e-3, 1.0, 100.0]).to(dtype)
    mapped = float_to_unsigned_int(vals).to(torch.int64)
    if dtype in (torch.float16, torch.bfloat16):
        mapped = mapped & 0xFFFF  # interpret as unsigned
    else:
        mapped = mapped & 0xFFFFFFFF
    assert torch.all(mapped[1:] > mapped[:-1])


@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_roundtrip_bit_exact_random(dtype):
    g = torch.Generator().manual_seed(1)
    base = torch.randn(300, 257, generator=g).to(dtype)
    tuned = (base.float() + torch.randn(300, 257, generator=g) * 1e-3).to(dtype)
    comp = compress_residual(tuned, base)
    rec = decompress_residual(comp, base)
    assert torch.equal(_bits(rec), _bits(tuned))


@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_roundtrip_special_values(dtype):
    # inf, -inf, NaN, signed zero, denormals: the mapping views raw bits, so all of
    # these must survive a delta roundtrip bit-for-bit.
    specials = [0.0, -0.0, math.inf, -math.inf, math.nan, 1e-8, -1e-8, 65504.0, -65504.0]
    base = torch.tensor(specials, dtype=dtype)
    tuned = torch.tensor(list(reversed(specials)), dtype=dtype)
    comp = compress_residual(tuned, base)
    rec = decompress_residual(comp, base)
    assert torch.equal(_bits(rec), _bits(tuned))


@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_identical_tensors_compress_to_near_nothing(dtype):
    g = torch.Generator().manual_seed(2)
    t = torch.randn(512, 512, generator=g).to(dtype)
    comp = compress_residual(t.clone(), t)
    raw_bytes = t.numel() * t.element_size()
    # All-zero deltas: a handful of chunk headers, orders of magnitude below raw.
    assert len(comp) < raw_bytes * 0.01


def test_small_perturbation_compresses_well_fp16():
    g = torch.Generator().manual_seed(3)
    base = torch.randn(512, 512, generator=g).to(torch.float16)
    tuned = (base.float() + torch.randn(512, 512, generator=g) * 1e-4).to(torch.float16)
    comp = compress_residual(tuned, base)
    raw_bytes = tuned.numel() * tuned.element_size()
    # Perturbations this small flip only low-order mantissa bits.
    assert len(comp) < raw_bytes * 0.75


@pytest.mark.parametrize("dtype,make", [
    (torch.int64, lambda g: torch.randint(0, 2**40, (1000,), generator=g)),
    (torch.bool, lambda g: torch.rand(1000, generator=g) > 0.5),
])
def test_raw_passthrough_roundtrip(dtype, make):
    g = torch.Generator().manual_seed(4)
    tuned = make(g).to(dtype)
    base = torch.zeros_like(tuned)
    comp = compress_residual(tuned, base, method=RAW_PASSTHROUGH_METHOD)
    rec = decompress_residual(comp, base, method=RAW_PASSTHROUGH_METHOD)
    assert torch.equal(rec, tuned)


def test_delta_rejects_unsupported_dtype():
    t = torch.randint(0, 10, (16,), dtype=torch.int64)
    with pytest.raises(TypeError):
        compress_residual(t, torch.zeros_like(t))


def test_dtype_mismatch_rejected():
    with pytest.raises(TypeError):
        compress_residual(torch.zeros(4, dtype=torch.float16),
                          torch.zeros(4, dtype=torch.float32))


@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_range_decode_matches_full_decode(dtype):
    # The mount's partial-read path decodes only the FM++ chunks a byte range needs;
    # every window it can produce must agree bit-for-bit with the full decode.
    chunk = fmpp_chunk_size()
    n = chunk * 2 + 1234  # spans 3 chunks, last one partial
    g = torch.Generator().manual_seed(5)
    base = torch.randn(n, generator=g).to(dtype)
    tuned = (base.float() + torch.randn(n, generator=g) * 1e-3).to(dtype)
    comp = compress_residual(tuned, base)

    windows = [
        (0, 17),                       # head
        (chunk - 5, chunk + 5),        # straddles a chunk boundary
        (chunk * 2, n),                # partial final chunk
        (0, n),                        # everything
        (n - 1, n),                    # single trailing element
        (100, 100),                    # empty range
    ]
    for s, e in windows:
        rec = decompress_residual_range(comp, base[s:e], s, e, n)
        assert torch.equal(_bits(rec), _bits(tuned[s:e])), f"window [{s}, {e})"


def test_range_decode_accepts_memoryview():
    # The FUSE mount hands memoryview slices over an mmap'd container straight to the
    # decoder; a bytes-only signature regresses every mounted read to EIO.
    g = torch.Generator().manual_seed(6)
    base = torch.randn(70000, generator=g).to(torch.float16)
    tuned = (base.float() + 1e-3).to(torch.float16)
    comp = memoryview(compress_residual(tuned, base))
    rec = decompress_residual(comp, base)
    assert torch.equal(_bits(rec), _bits(tuned))
    rec2 = decompress_residual_range(comp, base[10:50], 10, 50, 70000)
    assert torch.equal(_bits(rec2), _bits(tuned[10:50]))


def test_extreme_deltas_roundtrip_fp32():
    # Deltas spanning the full int32 range (e.g. -inf -> +inf) must be lossless,
    # including the INT32_MIN wraparound case.
    base = torch.tensor([math.inf, -math.inf, 0.0, 3.4e38], dtype=torch.float32)
    tuned = torch.tensor([-math.inf, math.inf, -3.4e38, 0.0], dtype=torch.float32)
    comp = compress_residual(tuned, base)
    rec = decompress_residual(comp, base)
    assert torch.equal(_bits(rec), _bits(tuned))
