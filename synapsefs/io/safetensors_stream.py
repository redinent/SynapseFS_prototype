import struct
import json
import mmap
import hashlib
from typing import Dict, Tuple, List
import torch

class LazySafetensorsReader:
    """
    Zero-dependency, memory-mapped out-of-core reader for .safetensors files.
    Allows loading individual tensors on demand without loading the whole model into RAM.
    """
    DTYPE_MAP = {
        "F16": torch.float16,
        "BF16": torch.bfloat16,
        "F32": torch.float32,
        "F64": torch.float64,
        "I64": torch.int64,
        "I32": torch.int32,
        "I16": torch.int16,
        "I8": torch.int8,
        "U8": torch.uint8,
        "BOOL": torch.bool
    }

    def __init__(self, file_path: str, drop_pages_after_read: bool = False):
        """
        `drop_pages_after_read` releases each tensor's mmap pages as soon as they have
        been copied out. A full streaming sweep otherwise leaves the whole file
        resident -- the pages are clean and file-backed, so the kernel can reclaim
        them, but they still count against a peak-RSS measurement. Enable it for
        one-pass streaming over a checkpoint far larger than RAM; leave it off when
        the same tensors are read repeatedly, since dropped pages must be re-faulted.
        """
        self.drop_pages_after_read = drop_pages_after_read
        self.file_path = file_path
        self.f = open(file_path, "rb")
        self.header_len = struct.unpack("<Q", self.f.read(8))[0]
        self.raw_header_bytes = self.f.read(self.header_len)
        self.header = json.loads(self.raw_header_bytes.decode("utf-8"))
        self.data_start = 8 + self.header_len
        self.mm = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ)
        
    def get_tensor(self, name: str) -> torch.Tensor:
        if name not in self.header:
            raise KeyError(f"Tensor '{name}' not found in {self.file_path}")
        info = self.header[name]
        dtype_str = info["dtype"]
        if dtype_str not in self.DTYPE_MAP:
            raise ValueError(f"Unsupported dtype '{dtype_str}' in {self.file_path}")
        dtype = self.DTYPE_MAP[dtype_str]
        shape = tuple(info["shape"])
        start_off, end_off = info["data_offsets"]
        abs_start = self.data_start + start_off
        abs_end = self.data_start + end_off
        
        # One copy, not three. The previous `bytearray(self.mm[a:b])` materialised a
        # bytes slice, copied it into a bytearray, and then `.clone()`d the tensor on
        # top -- three transient copies of every tensor, which is most of why peak RSS
        # measured ~3.5x the checkpoint size. `torch.frombuffer` over a single
        # writable bytearray built straight from the mmap range keeps exactly one.
        buf = bytearray(abs_end - abs_start)
        with memoryview(buf) as dst, memoryview(self.mm)[abs_start:abs_end] as src:
            dst[:] = src
        if self.drop_pages_after_read:
            self._drop_range(abs_start, abs_end)
        return torch.frombuffer(buf, dtype=dtype).view(shape)

    def _drop_range(self, start: int, end: int):
        """Release the mmap pages fully covered by [start, end). Best-effort."""
        try:
            page = mmap.PAGESIZE
        except AttributeError:  # pragma: no cover
            return
        aligned_start = ((start + page - 1) // page) * page
        aligned_end = (end // page) * page
        if aligned_end <= aligned_start:
            return
        try:
            self.mm.madvise(mmap.MADV_DONTNEED, aligned_start, aligned_end - aligned_start)
        except (AttributeError, OSError, ValueError):
            pass

    def get_shapes(self) -> Dict[str, Tuple[int, ...]]:
        return {k: tuple(v["shape"]) for k, v in self.header.items() if k != "__metadata__"}

    def get_dtypes(self) -> Dict[str, torch.dtype]:
        return {k: self.DTYPE_MAP[v["dtype"]] for k, v in self.header.items() if k != "__metadata__"}

    def get_tensor_names(self) -> List[str]:
        return [k for k in self.header.keys() if k != "__metadata__"]

    def get_raw_header_bytes(self) -> bytes:
        return self.raw_header_bytes

    def close(self):
        if not self.f.closed:
            self.mm.close()
            self.f.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

def file_sha256(file_path: str) -> str:
    """Computes SHA256 checksum of a file in 64KB streaming chunks."""
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()
