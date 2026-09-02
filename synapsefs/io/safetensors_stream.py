import struct
import json
import mmap
import hashlib
import warnings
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
        
        # Read the 8-byte header length
        length_bytes = self.f.read(8)
        if len(length_bytes) != 8:
            raise ValueError(f"File too short to contain safetensors header: {file_path}")
        header_len = struct.unpack("<Q", length_bytes)[0]
        
        # Read the JSON header
        self.raw_header_bytes = self.f.read(header_len)
        self.header = json.loads(self.raw_header_bytes.decode("utf-8"))
        
        # The tensor data begins immediately after the header
        self.data_start = 8 + header_len
        
        # We mmap the entire file read-only.
        # This keeps it out-of-core: the OS pages in just the chunks we read.
        self.mm = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ)
        
    def get_tensor(self, name: str) -> torch.Tensor:
        if name not in self.header:
            raise KeyError(f"Tensor '{name}' not found in {self.file_path}")
        entry = self.header[name]
        dtype_str = entry["dtype"]
        if dtype_str not in self.DTYPE_MAP:
            raise ValueError(f"Unsupported dtype '{dtype_str}' in {self.file_path}")
        dtype = self.DTYPE_MAP[dtype_str]
        shape = tuple(entry["shape"])
        start_off, end_off = entry["data_offsets"]
        abs_start = self.data_start + start_off
        abs_end = self.data_start + end_off
        
        # Return a zero-copy view of the file-backed mmap.
        # This prevents duplicating the data into an anonymous mmap or bytearray.
        view = memoryview(self.mm)[abs_start:abs_end]
        with warnings.catch_warnings():
            # torch warns (once per process) that the buffer is not writable. Here
            # that is the point: the mmap is ACCESS_READ and every consumer copies
            # before mutating, so the warning is pure noise on stderr.
            warnings.simplefilter("ignore", UserWarning)
            return torch.frombuffer(view, dtype=dtype).view(shape)

    def drop_tensor(self, name: str):
        """Release the mmap pages for a specific tensor. Best-effort."""
        if not self.drop_pages_after_read:
            return
        entry = self.header[name]
        start_off, end_off = entry["data_offsets"]
        abs_start = self.data_start + start_off
        abs_end = self.data_start + end_off
        self._drop_range(abs_start, abs_end)

    def get_tensor_range(self, name: str, elem_start: int, elem_end: int) -> torch.Tensor:
        """
        Flat 1-D view of elements `[elem_start, elem_end)` of a tensor, read straight
        out of the mmap without materialising the whole tensor.

        The partial mount read path needs a handful of rows out of what may be a 262 MB
        embedding; `get_tensor` would fault in and copy all of it to serve a 4 KiB
        request. Only the pages spanning the requested elements are touched here.
        """
        if name not in self.header:
            raise KeyError(f"Tensor '{name}' not found in {self.file_path}")
        info = self.header[name]
        dtype_str = info["dtype"]
        if dtype_str not in self.DTYPE_MAP:
            raise ValueError(f"Unsupported dtype '{dtype_str}' in {self.file_path}")
        dtype = self.DTYPE_MAP[dtype_str]

        start_off, end_off = info["data_offsets"]
        itemsize = torch.empty(0, dtype=dtype).element_size()
        n_total = (end_off - start_off) // itemsize
        if elem_start < 0 or elem_end > n_total or elem_start > elem_end:
            raise ValueError(
                f"element range [{elem_start}, {elem_end}) out of bounds for "
                f"'{name}' with {n_total} elements")

        abs_start = self.data_start + start_off + elem_start * itemsize
        abs_end = self.data_start + start_off + elem_end * itemsize
        buf = bytearray(abs_end - abs_start)
        if abs_end > abs_start:
            with memoryview(buf) as dst, memoryview(self.mm)[abs_start:abs_end] as src:
                dst[:] = src
        else:
            return torch.empty(0, dtype=dtype)
        return torch.frombuffer(buf, dtype=dtype)

    def _drop_range(self, start: int, end: int):
        """Release the mmap pages fully covered by [start, end). Best-effort."""
        try:
            page = mmap.PAGESIZE
        except AttributeError:  # pragma: no cover
            return
            
        # Round OUTWARDS to ensure the entire tensor is dropped from RSS, 
        # even if it means re-faulting an overlap page for the next tensor.
        aligned_start = (start // page) * page
        aligned_end = ((end + page - 1) // page) * page
        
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
            try:
                self.mm.close()
            except BufferError:
                pass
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
