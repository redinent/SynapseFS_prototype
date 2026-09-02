import torch
import numpy as np
import lzma
import os
import warnings
import zlib
from torch.utils.cpp_extension import load

_range_coder = None
def _warn_if_extension_is_stale(ext) -> None:
    """
    Warn when the compiled extension predates `csrc/range_coder.cpp`.

    A stale build is silently wrong rather than loudly broken: an editable install
    keeps serving the old `.so`, most code paths still work, and the only symptom is
    an obscure `TypeError` deep inside a decoder -- which, through a FUSE mount,
    surfaces to the caller as a generic `EIO`/"Input/output error" that reads exactly
    like a kernel or filesystem problem. This check turns that into one clear sentence.

    Best-effort by construction: a wheel install has no `csrc/` next to the extension,
    in which case there is nothing to compare and nothing is reported.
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

def zigzag_encode(t: torch.Tensor) -> torch.Tensor:
    """
    Encodes signed integers to unsigned integers to eliminate two's-complement
    sign extension (maps 0->0, -1->1, 1->2, -2->3, etc.).
    Uses 64-bit intermediate to prevent overflow on extreme values.
    """
    t_64 = t.to(torch.int64)
    is_neg = t_64 < 0
    res = torch.empty_like(t_64)
    res[~is_neg] = t_64[~is_neg] * 2
    res[is_neg] = (-t_64[is_neg]) * 2 - 1
    return res.to(t.dtype)

def zigzag_decode(z: torch.Tensor) -> torch.Tensor:
    """
    Reverses ZigZag encoding back to signed integers without overflow.
    """
    elem_size = z.element_size()
    if elem_size == 2:
        z_unsigned = z.to(torch.int32) & 0xFFFF
    else:
        z_unsigned = z.to(torch.int64) & 0xFFFFFFFF
    is_odd = (z_unsigned & 1) == 1
    res = torch.empty_like(z_unsigned)
    res[~is_odd] = z_unsigned[~is_odd] // 2
    res[is_odd] = -((z_unsigned[is_odd] + 1) // 2)
    return res.to(z.dtype)

try:
    import zstandard as zstd
    HAS_ZSTD = True
except ImportError:
    zstd = None
    HAS_ZSTD = False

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


# Every codec this module knows how to encode *and* decode. Anything outside this
# set is rejected up front: silently falling through to the generic branch turned a
# typo'd method name into a confusing error from deep inside the codec.
SUPPORTED_METHODS = (
    "fmpp",
    "range_cpp",
    "zigzag_bg_range",
    "fm_diff_bg_range",
    "bg_range",
    "bytegroup_range",
    "lzma",
    "zstd",
    "zlib",
    RAW_PASSTHROUGH_METHOD,
)


def _check_method(method: str):
    if method not in SUPPORTED_METHODS:
        raise ValueError(
            f"Unknown compression method '{method}'. "
            f"Supported methods: {', '.join(SUPPORTED_METHODS)}."
        )
    if method == "zstd" and not HAS_ZSTD:
        raise ValueError(
            "Compression method 'zstd' requires the 'zstandard' package, which is not "
            "installed. Install it or use one of: "
            f"{', '.join(m for m in SUPPORTED_METHODS if m != 'zstd')}."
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

def byte_group_encode(t_int_delta: torch.Tensor) -> bytes:
    """
    Takes an integer tensor delta (int16 or int32), views it as bytes,
    and groups the bytes by significance.
    """
    bytes_per_elem = t_int_delta.element_size()
    flat = t_int_delta.flatten()
    bytes_tensor = flat.view(torch.uint8).view(-1, bytes_per_elem).t().contiguous()
    return bytes_tensor.cpu().numpy().tobytes()

def byte_group_decode(grouped_bytes: bytes, original_shape: torch.Size, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """
    Reverses byte grouping for both 16-bit and 32-bit floats.
    """
    bytes_per_elem = 2 if dtype in (torch.float16, torch.bfloat16) else 4
    int_type = torch.int16 if bytes_per_elem == 2 else torch.int32
    grouped_tensor = torch.from_numpy(np.frombuffer(grouped_bytes, dtype=np.uint8).copy()).to(device)
    N = grouped_tensor.numel() // bytes_per_elem
    grouped_tensor = grouped_tensor.view(bytes_per_elem, N)
    bytes_tensor = grouped_tensor.t().contiguous()
    t_int_delta = bytes_tensor.view(int_type)
    return t_int_delta.view(original_shape)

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
    
    if method == "fmpp":
        rc = get_range_coder()
        return rc.encode_fmpp_cxx(int_delta.to(torch.int32).cpu())
        
    if method == "range_cpp":
        rc = get_range_coder()
        return rc.encode_cxx(int_delta.to(torch.int32).cpu())
        
    if method in ("zigzag_bg_range", "fm_diff_bg_range"):
        zz = zigzag_encode(int_delta)
        grouped_bytes = byte_group_encode(zz)
        num_planes = 2 if orig_dtype in (torch.float16, torch.bfloat16) else 4
        plane_size = int_delta.numel()
        rc = get_range_coder()
        return rc.encode_byte_grouped_cxx(grouped_bytes, num_planes, plane_size)
        
    if method in ("bg_range", "bytegroup_range"):
        grouped_bytes = byte_group_encode(int_delta)
        num_planes = 2 if orig_dtype in (torch.float16, torch.bfloat16) else 4
        plane_size = int_delta.numel()
        rc = get_range_coder()
        return rc.encode_byte_grouped_cxx(grouped_bytes, num_planes, plane_size)
        
    grouped_bytes = byte_group_encode(int_delta)
    
    # Standard compression fallbacks
    if method == "lzma":
        return lzma.compress(grouped_bytes, preset=9 | lzma.PRESET_EXTREME)
    elif method == "zstd" and HAS_ZSTD:
        cctx = zstd.ZstdCompressor(level=3)
        return cctx.compress(grouped_bytes)
    else:
        return zlib.compress(grouped_bytes, level=6)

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

    if method == "fmpp":
        rc = get_range_coder()
        int_delta = rc.decode_fmpp_cxx(compressed_bytes, list(base_tensor.shape))
        int_delta = int_delta.to(base_tensor.device)
        if base_tensor.dtype in (torch.float16, torch.bfloat16):
            int_delta = int_delta.to(torch.int16)
    elif method == "range_cpp":
        rc = get_range_coder()
        int_delta = rc.decode_cxx(compressed_bytes, list(base_tensor.shape))
        int_delta = int_delta.to(base_tensor.device)
        if base_tensor.dtype in (torch.float16, torch.bfloat16):
            int_delta = int_delta.to(torch.int16)
    elif method in ("zigzag_bg_range", "fm_diff_bg_range"):
        rc = get_range_coder()
        plane_size = base_tensor.numel()
        grouped_bytes = rc.decode_byte_grouped_cxx(compressed_bytes, plane_size)
        zz = byte_group_decode(grouped_bytes, base_tensor.shape, base_tensor.device, dtype=base_tensor.dtype)
        int_delta = zigzag_decode(zz)
    elif method in ("bg_range", "bytegroup_range"):
        rc = get_range_coder()
        plane_size = base_tensor.numel()
        grouped_bytes = rc.decode_byte_grouped_cxx(compressed_bytes, plane_size)
        int_delta = byte_group_decode(grouped_bytes, base_tensor.shape, base_tensor.device, dtype=base_tensor.dtype)
    else:
        # Standard decompression fallbacks
        if method == "lzma":
            grouped_bytes = lzma.decompress(compressed_bytes)
        elif method == "zstd" and HAS_ZSTD:
            dctx = zstd.ZstdDecompressor()
            grouped_bytes = dctx.decompress(compressed_bytes)
        else:
            grouped_bytes = zlib.decompress(compressed_bytes)
            
        int_delta = byte_group_decode(grouped_bytes, base_tensor.shape, base_tensor.device, dtype=base_tensor.dtype)
    
    # Integer addition in native precision
    u_base = float_to_unsigned_int(base_tensor)
    u_tuned = u_base + int_delta
    
    # Reverse FM-Delta mapping
    return unsigned_int_to_float(u_tuned, target_dtype)
