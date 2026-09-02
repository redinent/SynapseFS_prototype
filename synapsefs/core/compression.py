import torch
import numpy as np
import lzma
import os
import warnings
from torch.utils.cpp_extension import load

_range_coder = None
def _warn_if_extension_is_stale(ext) -> None:
    """
    Warn when the compiled extension predates `csrc/range_coder.cpp`.
    """
    try:
        src = os.path.join(os.path.dirname(__file__), "csrc", "range_coder.cpp")
        so = getattr(ext, "__file__", None)
        if not so or not os.path.exists(src) or not os.path.exists(so):
            return
        if os.path.getmtime(src) > os.path.getmtime(so):
            warnings.warn(
                f"The compiled range coder ({os.path.basename(so)}) is older than its "
                f"source (csrc/range_coder.cpp). You are running a stale build; "
                f"rebuild with `pip install -e . --no-build-isolation` or you may hit "
                f"decoder TypeErrors that surface as EIO through a FUSE mount.",
                RuntimeWarning,
                stacklevel=3,
            )
    except OSError:
        pass


def get_range_coder():
    global _range_coder
    if _range_coder is None:
        try:
            from synapsefs.core import range_coder_ext
            _range_coder = range_coder_ext
            _warn_if_extension_is_stale(_range_coder)
        except ImportError:
            src_path = os.path.join(os.path.dirname(__file__), "csrc", "range_coder.cpp")
            if os.path.exists(src_path):
                _range_coder = load(
                    name="range_coder_ext",
                    sources=[src_path],
                    extra_cflags=['-O3', '-std=c++17'],
                    verbose=False
                )
            else:
                raise RuntimeError(f"Source file not found at {src_path}")
    return _range_coder


# Codec used for tensors whose dtype has no FM-Delta mapping (int64
# `num_batches_tracked`, bool masks, quantised int8 blocks...). The target tensor's
# raw bytes are stored verbatim under lzma instead of as a residual, so a real
# BatchNorm state dict no longer aborts the diff and degrades the whole file to a
# full blob. Reconstruction ignores the base entirely, which makes it exact by
# construction for any dtype.
RAW_PASSTHROUGH_METHOD = "raw_lzma"

# Dtypes that have a monotonic float -> int bijection and can therefore be delta-coded.
DELTA_CODEABLE_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def is_delta_codeable(dtype: torch.dtype) -> bool:
    """True when `dtype` can be FM-Delta mapped; False means use RAW_PASSTHROUGH_METHOD."""
    return dtype in DELTA_CODEABLE_DTYPES


def _tensor_raw_bytes(t: torch.Tensor) -> bytes:
    """Raw little-endian buffer of a tensor, including dtypes numpy cannot view."""
    t = t.contiguous().cpu()
    if t.dtype == torch.bfloat16:
        return t.view(torch.int16).numpy().tobytes()
    return t.numpy().tobytes()


SUPPORTED_METHODS = (
    "fmpp",
    RAW_PASSTHROUGH_METHOD,
)


def _check_method(method: str):
    if method not in SUPPORTED_METHODS:
        raise ValueError(
            f"Unknown compression method '{method}'. "
            f"Supported methods: {', '.join(SUPPORTED_METHODS)}."
        )


def float_to_unsigned_int(t: torch.Tensor) -> torch.Tensor:
    """
    Maps floating point tensor to unsigned integers while preserving monotonicity.
    Supports float16, bfloat16, and float32. (FM-Delta mapping)
    """
    if t.dtype in (torch.float16, torch.bfloat16):
        t_int = t.contiguous().view(torch.int16)
        mask = t_int < 0
        result = t_int.clone()
        msb_mask = torch.tensor([-32768], dtype=torch.int16, device=t.device)
        all_mask = torch.tensor([-1], dtype=torch.int16, device=t.device)
        result[~mask] = result[~mask] ^ msb_mask
        result[mask] = result[mask] ^ all_mask
        return result
    else:
        t_int = t.contiguous().view(torch.int32)
        mask = t_int < 0
        result = t_int.clone()
        msb_mask = torch.tensor([-2147483648], dtype=torch.int32, device=t.device)
        all_mask = torch.tensor([-1], dtype=torch.int32, device=t.device)
        result[~mask] = result[~mask] ^ msb_mask
        result[mask] = result[mask] ^ all_mask
        return result


def unsigned_int_to_float(t_int: torch.Tensor, target_dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """
    Reverses the mapping from unsigned integers to floating point.
    Supports float16, bfloat16, and float32.
    """
    if target_dtype in (torch.float16, torch.bfloat16):
        result = t_int.clone()
        mask_positive = result < 0
        msb_mask = torch.tensor([-32768], dtype=torch.int16, device=t_int.device)
        all_mask = torch.tensor([-1], dtype=torch.int16, device=t_int.device)
        result[mask_positive] = result[mask_positive] ^ msb_mask
        result[~mask_positive] = result[~mask_positive] ^ all_mask
        return result.view(target_dtype)
    else:
        result = t_int.clone()
        mask_positive = result < 0
        msb_mask = torch.tensor([-2147483648], dtype=torch.int32, device=t_int.device)
        all_mask = torch.tensor([-1], dtype=torch.int32, device=t_int.device)
        result[mask_positive] = result[mask_positive] ^ msb_mask
        result[~mask_positive] = result[~mask_positive] ^ all_mask
        return result.view(torch.float32)


def _as_bytes(buf) -> bytes:
    """Normalise any buffer-like payload (memoryview over an mmap, bytearray) to bytes."""
    if isinstance(buf, bytes):
        return buf
    return bytes(buf)


def _tensor_from_raw_bytes(raw: bytes, shape, dtype: torch.dtype) -> torch.Tensor:
    """Inverse of `_tensor_raw_bytes`: rebuild a tensor from its raw little-endian buffer."""
    view_dtype = torch.int16 if dtype == torch.bfloat16 else dtype
    t = torch.frombuffer(bytearray(raw), dtype=view_dtype)
    if dtype == torch.bfloat16:
        t = t.view(torch.bfloat16)
    return t.reshape(tuple(shape))


def compress_residual(tuned_tensor: torch.Tensor, base_tensor: torch.Tensor, method: str = "fmpp") -> bytes:
    """
    Compresses the residual between tuned_tensor and base_tensor.
    Defaults to chunk-parallel FM++ prefix-extended range coder.
    Natively supports float16, bfloat16, and float32.
    """
    _check_method(method)
    orig_dtype = tuned_tensor.dtype
    if base_tensor.dtype != orig_dtype:
        raise TypeError(f"Dtype mismatch: {tuned_tensor.dtype} vs {base_tensor.dtype}")

    if method == RAW_PASSTHROUGH_METHOD:
        return lzma.compress(_tensor_raw_bytes(tuned_tensor), preset=6)

    if not is_delta_codeable(orig_dtype):
        raise TypeError(
            f"Unsupported dtype for delta compression: {orig_dtype}. "
            f"Use method='{RAW_PASSTHROUGH_METHOD}' to store this tensor verbatim."
        )
    
    # 1. FM-Delta mapping in native precision (int16 for fp16/bf16, int32 for fp32)
    u_tuned = float_to_unsigned_int(tuned_tensor)
    u_base = float_to_unsigned_int(base_tensor)
    
    # 2. Integer subtraction
    int_delta = u_tuned - u_base
    
    rc = get_range_coder()
    return rc.encode_fmpp_cxx(int_delta.to(torch.int32).cpu())


def supports_range_decode(method: str) -> bool:
    """True when `method`'s payload can be decoded a chunk at a time."""
    return method == "fmpp"


def fmpp_chunk_size() -> int:
    """Elements per independently-decodable FM++ chunk."""
    return int(get_range_coder().FMPP_CHUNK_SIZE)


def decode_fmpp_chunks(compressed_bytes, chunk_start: int, chunk_end: int,
                       total_elements: int) -> torch.Tensor:
    """
    Raw int32 deltas for FM++ chunks `[chunk_start, chunk_end)`.
    """
    rc = get_range_coder()
    return rc.decode_fmpp_range_cxx(compressed_bytes, chunk_start, chunk_end,
                                    total_elements)


def apply_delta_to_base(base_slice: torch.Tensor, int_delta: torch.Tensor) -> torch.Tensor:
    """
    `unsigned_int_to_float(float_to_unsigned_int(base) + delta)` over a flat slice.
    """
    dtype = base_slice.dtype
    if dtype in (torch.float16, torch.bfloat16):
        int_delta = int_delta.to(torch.int16)
    return unsigned_int_to_float(float_to_unsigned_int(base_slice) + int_delta, dtype)


def decompress_residual_range(
    compressed_bytes,
    base_slice: torch.Tensor,
    elem_start: int,
    elem_end: int,
    total_elements: int,
) -> torch.Tensor:
    """
    Reconstruct the aligned values for flat element range `[elem_start, elem_end)`
    without decoding the rest of the tensor.
    """
    if elem_start > elem_end:
        raise ValueError("elem_start must not exceed elem_end")
    if base_slice.numel() != (elem_end - elem_start):
        raise ValueError(
            f"base_slice has {base_slice.numel()} elements, expected "
            f"{elem_end - elem_start} for range [{elem_start}, {elem_end})")

    rc = get_range_coder()
    chunk = int(rc.FMPP_CHUNK_SIZE)
    c0 = elem_start // chunk
    c1 = (elem_end + chunk - 1) // chunk

    raw = rc.decode_fmpp_range_cxx(compressed_bytes, c0, c1, total_elements)
    off = elem_start - c0 * chunk
    int_delta = raw[off: off + (elem_end - elem_start)]

    dtype = base_slice.dtype
    if dtype in (torch.float16, torch.bfloat16):
        int_delta = int_delta.to(torch.int16)

    u_aligned = float_to_unsigned_int(base_slice) + int_delta
    return unsigned_int_to_float(u_aligned, dtype)


def decompress_residual(compressed_bytes: bytes, base_tensor: torch.Tensor, target_dtype=None, method: str = "fmpp") -> torch.Tensor:
    """
    Reconstructs the fine-tuned tensor exactly in its native precision.
    Defaults to chunk-parallel FM++ prefix-extended range coder.
    """
    _check_method(method)
    if target_dtype is None:
        target_dtype = base_tensor.dtype

    if method == RAW_PASSTHROUGH_METHOD:
        raw = lzma.decompress(_as_bytes(compressed_bytes))
        return _tensor_from_raw_bytes(raw, base_tensor.shape, target_dtype)

    rc = get_range_coder()
    int_delta = rc.decode_fmpp_cxx(compressed_bytes, list(base_tensor.shape))
    int_delta = int_delta.to(base_tensor.device)
    if base_tensor.dtype in (torch.float16, torch.bfloat16):
        int_delta = int_delta.to(torch.int16)
    
    # Integer addition in native precision
    u_base = float_to_unsigned_int(base_tensor)
    u_tuned = u_base + int_delta
    
    # Reverse FM-Delta mapping
    return unsigned_int_to_float(u_tuned, target_dtype)
