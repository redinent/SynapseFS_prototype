"""
Open a `.syndiff` as a virtual mount, without a mount.

`SynapseFuseOperations._init_virtual_readers` is the production path, but it calls
`os.getuid()` and needs `fusepy`, so it cannot be constructed off Linux. The mount
benchmarks need the thing being graded - `VirtualSafetensorsReader` - and the FUSE
layer above it is a thin syscall adapter. This module reproduces exactly the
construction FUSE performs (mmap the container, hand tensor payloads down as
zero-copy `memoryview` slices, resolve the base to the anchor's stored blob path)
so the benchmark drives the identical object with the identical inputs.

Keeping the reproduction here rather than inside the benchmark keeps one honest
statement possible: what is measured below the FUSE boundary is the same code the
FUSE boundary calls.
"""

from __future__ import annotations

import json
import mmap
import struct
from dataclasses import dataclass
from typing import Any, Dict, Optional

from synapsefs.mount.virtual_reader import VirtualSafetensorsReader

MAGIC = b"SYNDIFF\x01"


@dataclass
class VirtualMount:
    """A live reader plus the mmap resources that must outlive it."""
    reader: VirtualSafetensorsReader
    meta: Dict[str, Any]
    _fh: Any = None
    _mm: Any = None
    _root_view: Any = None
    _payload_views: Optional[Dict[str, memoryview]] = None

    def close(self):
        """
        Tear down in the one order Python permits.

        `mmap.close()` raises `BufferError: cannot close exported pointers exist`
        while *any* memoryview over the mapping is still alive, and this design
        deliberately keeps one per tensor payload so residuals are never copied. So
        every exported view has to be released first: the reader's payload map, then
        our own copies of those slices, then the root view over the mmap. Only then
        can the mapping and the file handle go.

        `SynapseFuseOperations.__del__` swallows this same failure with a bare
        `except`, which is survivable there (process teardown reclaims it anyway) but
        would leak a mapping per mount here, where mounts are opened in a loop.
        """
        try:
            if self.reader is not None:
                payloads = getattr(self.reader, "diff_payload_map", None)
                if payloads:
                    for view in payloads.values():
                        if isinstance(view, memoryview):
                            view.release()
                    self.reader.diff_payload_map = {}
                base_reader = getattr(self.reader, "base_reader", None)
                if base_reader is not None:
                    base_reader.close()
                    self.reader.base_reader = None
            if self._payload_views:
                for view in self._payload_views.values():
                    try:
                        view.release()
                    except BufferError:
                        pass
                self._payload_views = None
            if self._root_view is not None:
                self._root_view.release()
                self._root_view = None
        finally:
            try:
                if self._mm is not None:
                    self._mm.close()
                    self._mm = None
            finally:
                if self._fh is not None:
                    self._fh.close()
                    self._fh = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def read_syndiff_header(path: str) -> Dict[str, Any]:
    with open(path, "rb") as fh:
        if fh.read(8) != MAGIC:
            raise ValueError(f"{path} is not a .syndiff container")
        header_len = struct.unpack("<Q", fh.read(8))[0]
        return json.loads(fh.read(header_len).decode("utf-8"))


def open_virtual_mount(syndiff_path: str, base_path: Optional[str]) -> VirtualMount:
    """
    Build the reader FUSE would build for a `syndiff` tree entry.

    The container is mmap'd and each tensor's compressed payload is passed down as a
    `memoryview` slice over that mapping. That is not an optimisation detail: it is
    what makes "no pre-materialization" (PS 3.e) true at the payload level as well as
    the checkpoint level, since the residuals are never copied into the heap either.
    """
    fh = open(syndiff_path, "rb")
    mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
    view = memoryview(mm)

    if view[:8].tobytes() != MAGIC:
        view.release()
        mm.close()
        fh.close()
        raise ValueError(f"{syndiff_path} is not a .syndiff container")

    header_len = struct.unpack("<Q", view[8:16].tobytes())[0]
    meta = json.loads(view[16:16 + header_len].tobytes().decode("utf-8"))

    payloads: Dict[str, memoryview] = {}
    offset = 16 + header_len
    for entry in meta["tensor_entries"]:
        n = entry["comp_len"]
        payloads[entry["name"]] = view[offset:offset + n]
        offset += n

    reader = VirtualSafetensorsReader(
        target_schema_raw=meta["target_header_raw"],
        base_file_path=base_path,
        diff_payload_map=payloads,
        permutations=meta.get("permutations", {}),
        method=meta.get("compression_method", "fmpp"),
        tensor_methods={t["name"]: t["method"]
                        for t in meta["tensor_entries"] if "method" in t},
        permutation_groups=meta.get("permutation_groups"),
    )
    return VirtualMount(reader=reader, meta=meta, _fh=fh, _mm=mm,
                        _root_view=view, _payload_views=payloads)


def stream_mount_bytes(mount: VirtualMount, block: int = 1 << 20) -> bytes:
    """Read the whole virtual file through `read()`, exactly as a `cat` would."""
    out = bytearray()
    off, total = 0, mount.reader.total_size
    while off < total:
        chunk = mount.reader.read(off, min(block, total - off))
        if not chunk:
            break
        out += chunk
        off += len(chunk)
    return bytes(out)
