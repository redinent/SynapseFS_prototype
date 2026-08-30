import os
import hashlib
import tempfile
from abc import ABC, abstractmethod

class StorageBackend(ABC):
    """Interface for all storage backends (Local, S3, RAM, etc.)."""
    @abstractmethod
    def write(self, data: bytes) -> str: pass
    
    @abstractmethod
    def read(self, obj_hash: str) -> bytes: pass
    
    @abstractmethod
    def exists(self, obj_hash: str) -> bool: pass

    @abstractmethod
    def write_from_path(self, source_path: str) -> str: pass
    
    @abstractmethod
    def read_to_path(self, obj_hash: str, dest_path: str): pass

class LocalAtomicStorage(StorageBackend):
    """Concrete implementation ensuring crash-resilient local disk I/O."""
    def __init__(self, base_dir: str):
        self.base_dir = base_dir
        self.objects_dir = os.path.join(base_dir, "objects")
        self.tmp_dir = os.path.join(base_dir, "tmp")
        os.makedirs(self.objects_dir, exist_ok=True)
        os.makedirs(self.tmp_dir, exist_ok=True)

    def _get_path(self, obj_hash: str) -> str:
        return os.path.join(self.objects_dir, obj_hash[:2], obj_hash[2:])

    def get_path(self, obj_hash: str) -> str:
        return self._get_path(obj_hash)

    def exists(self, obj_hash: str) -> bool:
        return os.path.exists(self._get_path(obj_hash))

    def write(self, data: bytes) -> str:
        obj_hash = hashlib.sha256(data).hexdigest()
        target_path = self._get_path(obj_hash)
        
        if self.exists(obj_hash):
            return obj_hash
            
        os.makedirs(os.path.dirname(target_path), exist_ok=True)
        
        fd, tmp_path = tempfile.mkstemp(dir=self.tmp_dir)
        with os.fdopen(fd, 'wb') as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno()) 
        os.replace(tmp_path, target_path)
        
        return obj_hash

    def read(self, obj_hash: str) -> bytes:
        path = self._get_path(obj_hash)
        if not os.path.exists(path):
            raise FileNotFoundError(f"Object not found: {obj_hash}")
        with open(path, 'rb') as f:
            return f.read()

    def write_from_path(self, source_path: str) -> str:
        h = hashlib.sha256()
        fd, tmp_path = tempfile.mkstemp(dir=self.tmp_dir)
        try:
            with open(source_path, 'rb') as src, os.fdopen(fd, 'wb') as dst:
                while chunk := src.read(65536):
                    h.update(chunk)
                    dst.write(chunk)
                dst.flush()
                os.fsync(dst.fileno())
            
            obj_hash = h.hexdigest()
            target_path = self._get_path(obj_hash)
            if self.exists(obj_hash):
                os.remove(tmp_path)
                return obj_hash
                
            os.makedirs(os.path.dirname(target_path), exist_ok=True)
            os.replace(tmp_path, target_path)
            return obj_hash
        except Exception:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            raise

    def read_to_path(self, obj_hash: str, dest_path: str):
        path = self._get_path(obj_hash)
        if not os.path.exists(path):
            raise FileNotFoundError(f"Object not found: {obj_hash}")
        
        h = hashlib.sha256()
        dest_dir = os.path.dirname(dest_path)
        if dest_dir:
            os.makedirs(dest_dir, exist_ok=True)
        
        fd, tmp_path = tempfile.mkstemp(dir=self.tmp_dir)
        try:
            with open(path, 'rb') as src, os.fdopen(fd, 'wb') as dst:
                while chunk := src.read(65536):
                    h.update(chunk)
                    dst.write(chunk)
                dst.flush()
                os.fsync(dst.fileno())
            
            if h.hexdigest() != obj_hash:
                raise ValueError(f"CORRUPTION DETECTED: Hash mismatch for {obj_hash}")
                
            os.replace(tmp_path, dest_path)
        except Exception:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            raise

    def verify_blob_streaming(self, obj_hash: str) -> bool:
        """
        Stream-verifies a blob's SHA-256 hash without loading it entirely into RAM.
        Reads in 64KB chunks so a 14GB blob only uses 64KB of memory.
        """
        path = self._get_path(obj_hash)
        if not os.path.exists(path):
            return False
        h = hashlib.sha256()
        with open(path, 'rb') as f:
            while chunk := f.read(65536):
                h.update(chunk)
        return h.hexdigest() == obj_hash

    def atomic_write_ref(self, ref_path: str, content: str):
        """
        Atomically writes a branch ref file using tmpfile→rename.
        A crash mid-write leaves either the old ref or the new ref, never a partial file.
        """
        ref_dir = os.path.dirname(ref_path)
        os.makedirs(ref_dir, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(dir=ref_dir)
        with os.fdopen(fd, 'w') as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, ref_path)
