import os
import struct
import json
import torch
import numpy as np
import threading
from typing import Dict, Tuple, Optional, Any
from synapsefs.io.safetensors_stream import LazySafetensorsReader
from synapsefs.core.compression import decompress_residual
from synapsefs.alignment.engine import apply_permutation_to_tensor
from synapsefs.parser.topology import infer_permutation_groups

class VirtualSafetensorsReader:
    """
    On-demand, zero-prematerialization dynamic reader for virtual .safetensors files.
    Serves exact byte streams for headers, metadata, and reconstructed tensors without
    ever writing temporary reconstructed files to disk. Thread-safe for concurrent reads.
    """
    def __init__(self, target_schema_raw: str, base_file_path: Optional[str] = None, 
                 diff_payload_map: Optional[Dict[str, bytes]] = None,
                 permutations: Optional[Dict[str, Any]] = None,
                 method: str = "fmpp",
                 full_blob_bytes: Optional[bytes] = None):
        self.cache_lock = threading.Lock()
        self.tensor_locks = {}
        self.full_blob_bytes = full_blob_bytes
        self.method = method
        
        if full_blob_bytes is not None:
            self.total_size = len(full_blob_bytes)
            self.header_bytes = None
            self.schema = None
            return

        # 8-byte uint64 length prefix + raw JSON header string
        header_json_bytes = target_schema_raw.encode('utf-8')
        header_len = len(header_json_bytes)
        self.header_bytes = struct.pack('<Q', header_len) + header_json_bytes
        self.header_total_len = len(self.header_bytes)
        
        self.schema = json.loads(target_schema_raw)
        self.base_reader = LazySafetensorsReader(base_file_path) if base_file_path else None
        self.diff_payload_map = diff_payload_map or {}
        
        # Build inverted permutations map: {group_id: inv_perms tensor}
        raw_perms = permutations or {}
        self.inv_perms = {gid: torch.argsort(torch.tensor(p, dtype=torch.int64)) for gid, p in raw_perms.items()}
        
        # Map tensor axes to permutation group IDs
        target_shapes = {k: tuple(v["shape"]) for k, v in self.schema.items() if k != "__metadata__"}
        groups = infer_permutation_groups(target_shapes)
        self.tensor_axis_to_group = {}
        for g in groups:
            for ax in g.axes:
                self.tensor_axis_to_group[(ax.tensor_name, ax.axis)] = g.group_id
        
        # Calculate tensor offset ranges relative to 8 + header_len
        self.tensor_ranges = {}
        max_end = 0
        for name, meta in self.schema.items():
            if name == "__metadata__":
                continue
            begin, end = meta["data_offsets"]
            self.tensor_ranges[name] = (begin, end, meta["dtype"], meta["shape"])
            if end > max_end:
                max_end = end
                
        self.total_size = self.header_total_len + max_end
        self._tensor_cache: Dict[str, bytes] = {}
        self._cache_order = []
        self._max_cache_bytes = 256 * 1024 * 1024  # 256 MB default limit
        self._current_cache_bytes = 0

    @staticmethod
    def _as_bytes(buf) -> bytes:
        """
        Normalise a payload buffer to a real `bytes` object.

        The FUSE layer hands us `memoryview` slices over an mmap'd .syndiff blob so
        that nothing is copied at mount time. The C++ range coders are bound with
        pybind11 `py::bytes` parameters and reject `memoryview`, so the conversion
        has to happen at the point of use -- never eagerly over the whole payload
        map, which would defeat the lazy mmap.
        """
        if isinstance(buf, bytes):
            return buf
        if isinstance(buf, memoryview):
            return buf.tobytes()
        return bytes(buf)

    def _get_tensor_bytes(self, tensor_name: str) -> bytes:
        with self.cache_lock:
            if tensor_name in self._tensor_cache:
                return self._tensor_cache[tensor_name]
            if tensor_name not in self.tensor_locks:
                self.tensor_locks[tensor_name] = threading.Lock()
            t_lock = self.tensor_locks[tensor_name]
            
        with t_lock:
            with self.cache_lock:
                if tensor_name in self._tensor_cache:
                    return self._tensor_cache[tensor_name]
            
            begin, end, dtype_str, shape = self.tensor_ranges[tensor_name]
            
            # Decompress and reconstruct tensor from base + residual
            if self.base_reader and tensor_name in self.base_reader.header:
                t_base = self.base_reader.get_tensor(tensor_name)
                if tensor_name in self.diff_payload_map:
                    compressed_bytes = self._as_bytes(self.diff_payload_map[tensor_name])
                    t_aligned = decompress_residual(compressed_bytes, t_base, method=self.method)
                else:
                    t_aligned = t_base
            elif tensor_name in self.diff_payload_map:
                compressed_bytes = self._as_bytes(self.diff_payload_map[tensor_name])
                dummy_base = torch.zeros(shape, dtype=getattr(torch, dtype_str.lower()))
                t_aligned = decompress_residual(compressed_bytes, dummy_base, method=self.method)
            else:
                return bytes(end - begin)
                
            # Invert permutations to restore exact target channel ordering
            t_target = t_aligned.clone()
            for axis in (1, 0): # invert in reverse order
                key = (tensor_name, axis)
                if key in self.tensor_axis_to_group:
                    gid = self.tensor_axis_to_group[key]
                    if gid in self.inv_perms:
                        t_target = apply_permutation_to_tensor(t_target, self.inv_perms[gid], axis)
            
            t_contig = t_target.contiguous()
            if t_contig.dtype == torch.bfloat16:
                raw_bytes = t_contig.view(torch.int16).numpy().tobytes()
            else:
                raw_bytes = t_contig.numpy().tobytes()
                
            # Manage LRU cache
            with self.cache_lock:
                if tensor_name not in self._tensor_cache:
                    tensor_size = len(raw_bytes)
                    # Evict oldest tensors until we have enough space (or the cache is empty)
                    while self._cache_order and (self._current_cache_bytes + tensor_size > self._max_cache_bytes):
                        evict = self._cache_order.pop(0)
                        evicted_bytes = self._tensor_cache.pop(evict)
                        self._current_cache_bytes -= len(evicted_bytes)
                        self.tensor_locks.pop(evict, None)
                        
                    self._tensor_cache[tensor_name] = raw_bytes
                    self._cache_order.append(tensor_name)
                    self._current_cache_bytes += tensor_size
            return raw_bytes

    def read(self, offset: int, size: int) -> bytes:
        if offset >= self.total_size:
            return b""
        end_offset = min(offset + size, self.total_size)
        req_len = end_offset - offset
        
        if self.full_blob_bytes is not None:
            # fusepy passes this return value straight to ctypes.memmove, which needs a
            # real bytes object. `full_blob_bytes` is a memoryview over an mmap (see
            # fuse_mount), and slicing a memoryview yields another memoryview -- which
            # raised ctypes.ArgumentError, surfacing as EIO on read() and SIGBUS on mmap().
            return self._as_bytes(self.full_blob_bytes[offset:end_offset])
            
        out = bytearray(req_len)
        
        # 1. Check if read touches header region
        if offset < self.header_total_len:
            hdr_start = offset
            hdr_end = min(end_offset, self.header_total_len)
            hdr_slice = self.header_bytes[hdr_start:hdr_end]
            out[0:len(hdr_slice)] = hdr_slice
            
        # 2. Check if read touches data region
        if end_offset > self.header_total_len:
            data_start = max(0, offset - self.header_total_len)
            data_end = end_offset - self.header_total_len
            
            for name, (t_begin, t_end, _, _) in self.tensor_ranges.items():
                if max(data_start, t_begin) < min(data_end, t_end):
                    # Intersecting tensor
                    t_bytes = self._get_tensor_bytes(name)
                    
                    overlap_start = max(data_start, t_begin)
                    overlap_end = min(data_end, t_end)
                    
                    src_start = overlap_start - t_begin
                    src_end = overlap_end - t_begin
                    
                    dst_start = (overlap_start + self.header_total_len) - offset
                    dst_end = dst_start + (src_end - src_start)
                    
                    out[dst_start:dst_end] = t_bytes[src_start:src_end]
                    
        return bytes(out)
