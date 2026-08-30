import os
import sys
import stat
import errno
import time
import struct
import json
import threading
import mmap
from typing import Dict, Optional, Any
from synapsefs.vcs.vcs import SynapseVCS
from synapsefs.mount.virtual_reader import VirtualSafetensorsReader

try:
    from fuse import FUSE, FuseOSError, Operations, LoggingMixIn
    _FUSE_AVAILABLE = True
except ImportError:
    _FUSE_AVAILABLE = False
    class Operations: pass
    class LoggingMixIn: pass
    class FuseOSError(Exception):
        def __init__(self, err): self.errno = err

class SynapseFuseOperations(Operations):
    """
    Read-only POSIX-compliant virtual filesystem exposing SynapseFS checkpoints
    as on-the-fly reconstructed .safetensors files without pre-materialization.
    """
    def __init__(self, vcs: SynapseVCS, commit_or_branch: str):
        self.vcs = vcs
        self.commit_hash = vcs.get_branch(commit_or_branch) or commit_or_branch
        self.commit = vcs.store.load_commit(self.commit_hash)
        self.tree = vcs.store.load_tree(self.commit.tree_hash)
        
        self.readers: Dict[str, VirtualSafetensorsReader] = {}
        self.files_meta: Dict[str, int] = {}
        self.mapped_files = [] # Keep file objects and mmaps alive
        self._init_virtual_readers()

    def __del__(self):
        for f, mm in self.mapped_files:
            try:
                mm.close()
                f.close()
            except: pass

    def _init_virtual_readers(self):
        for filename, entry in self.tree.entries.items():
            blob_path = self.vcs.backend.get_path(entry.hash)
            f = open(blob_path, 'rb')
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            self.mapped_files.append((f, mm))
            blob_data_view = memoryview(mm)
            
            if entry.blob_type == "full":
                reader = VirtualSafetensorsReader("", full_blob_bytes=blob_data_view)
                self.readers[filename] = reader
                self.files_meta[filename] = reader.total_size
            elif entry.blob_type == "syndiff":
                # Load syndiff payload metadata via memoryview
                magic = blob_data_view[:8].tobytes()
                if magic != b"SYNDIFF\x01":
                    raise ValueError(f"Invalid syndiff container magic: {magic}")
                    
                header_len = struct.unpack('<Q', blob_data_view[8:16].tobytes())[0]
                diff_meta = json.loads(blob_data_view[16:16 + header_len].tobytes().decode('utf-8'))
                
                target_schema_raw = diff_meta["target_header_raw"]
                permutations = diff_meta.get("permutations", {})
                
                # Extract diff payloads map as memoryviews
                diff_payload_map = {}
                cur_offset = 16 + header_len
                for t_entry in diff_meta["tensor_entries"]:
                    name = t_entry["name"]
                    comp_len = t_entry["comp_len"]
                    diff_payload_map[name] = blob_data_view[cur_offset:cur_offset + comp_len]
                    cur_offset += comp_len
                    
                # Setup base checkpoint reader path
                base_path = None
                if entry.base_commit:
                    base_path = os.path.join(self.vcs.backend.tmp_dir, f"base_{entry.base_commit}_{filename}")
                    if not os.path.exists(base_path):
                        self.vcs._checkout_file(entry.base_commit, filename, base_path)
                        
                reader = VirtualSafetensorsReader(
                    target_schema_raw=target_schema_raw,
                    base_file_path=base_path,
                    diff_payload_map=diff_payload_map,
                    permutations=permutations
                )
                self.readers[filename] = reader
                self.files_meta[filename] = reader.total_size


    def getattr(self, path: str, fh=None):
        if path == "/":
            return {
                'st_mode': (stat.S_IFDIR | 0o555),
                'st_nlink': 2,
                'st_size': 4096,
                'st_ctime': self.commit.timestamp,
                'st_mtime': self.commit.timestamp,
                'st_atime': self.commit.timestamp
            }
        
        name = path.lstrip("/")
        if name in self.files_meta:
            size = self.files_meta[name]
            return {
                'st_mode': (stat.S_IFREG | 0o444),
                'st_nlink': 1,
                'st_size': size,
                'st_ctime': self.commit.timestamp,
                'st_mtime': self.commit.timestamp,
                'st_atime': self.commit.timestamp
            }
        raise FuseOSError(errno.ENOENT)

    def readdir(self, path: str, fh):
        if path != "/":
            raise FuseOSError(errno.ENOENT)
        return ['.', '..'] + list(self.files_meta.keys())

    def open(self, path: str, flags):
        name = path.lstrip("/")
        if name not in self.readers:
            raise FuseOSError(errno.ENOENT)
        # Check read-only
        accmode = flags & os.O_ACCMODE
        if accmode != os.O_RDONLY:
            raise FuseOSError(errno.EACCES)
        return 0

    def read(self, path: str, size: int, offset: int, fh) -> bytes:
        name = path.lstrip("/")
        if name not in self.readers:
            raise FuseOSError(errno.ENOENT)
        reader = self.readers[name]
        return reader.read(offset, size)

    def release(self, path: str, fh):
        return 0

def mount_synapsefs(repo_dir: str, commit_or_branch: str, mount_point: str, foreground: bool = False):
    """Mount a SynapseFS checkpoint as a virtual filesystem."""
    if not _FUSE_AVAILABLE:
        raise RuntimeError("fusepy is not installed. Please install fusepy.")
    vcs = SynapseVCS(repo_dir)
    ops = SynapseFuseOperations(vcs, commit_or_branch)
    os.makedirs(mount_point, exist_ok=True)
    FUSE(ops, mount_point, nothreads=False, foreground=foreground, ro=True, allow_other=False)
