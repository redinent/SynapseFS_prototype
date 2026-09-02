import os
import re
import time
import errno
import hashlib
import tempfile
from abc import ABC, abstractmethod

#: A content address is exactly one sha256 hex digest. Anything else must never reach
#: the filesystem: `_get_path` splits a hash into `<first two chars>/<rest>` and joins
#: it onto the objects directory, and `os.path.join` discards every component before an
#: absolute one -- so a hash of "../etc/passwd" resolves to literally "/etc/passwd".
#: A served repository turned that into an unauthenticated arbitrary file read
#: (`GET /objects/../etc/passwd` returned the file on a *read-only* peer). Validating
#: here, at the single choke point every read and write funnels through, closes it for
#: all callers rather than relying on each one to sanitise its own input.
_HASH_RE = re.compile(r"^[0-9a-f]{64}$")


class InvalidObjectHashError(ValueError):
    """Raised when a supposed content address is not a sha256 hex digest."""


def validate_object_hash(obj_hash) -> str:
    if not isinstance(obj_hash, str) or not _HASH_RE.match(obj_hash):
        raise InvalidObjectHashError(
            f"Not a valid sha256 object hash: {obj_hash!r}")
    return obj_hash

try:
    import fcntl
    _HAS_FCNTL = True
except ImportError:  # pragma: no cover - Windows
    _HAS_FCNTL = False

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

    @abstractmethod
    def write_expecting(self, expected_hash: str, data: bytes) -> str: pass

class LocalAtomicStorage(StorageBackend):
    """Concrete implementation ensuring crash-resilient local disk I/O."""
    def __init__(self, base_dir: str):
        self.base_dir = base_dir
        self.objects_dir = os.path.join(base_dir, "objects")
        self.tmp_dir = os.path.join(base_dir, "tmp")
        os.makedirs(self.objects_dir, exist_ok=True)
        os.makedirs(self.tmp_dir, exist_ok=True)

    def _get_path(self, obj_hash: str) -> str:
        validate_object_hash(obj_hash)
        return os.path.join(self.objects_dir, obj_hash[:2], obj_hash[2:])

    def get_path(self, obj_hash: str) -> str:
        return self._get_path(obj_hash)

    def exists(self, obj_hash: str) -> bool:
        # A query, not an assertion: an unparseable address simply is not present.
        try:
            return os.path.exists(self._get_path(obj_hash))
        except InvalidObjectHashError:
            return False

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

    def write_expecting(self, expected_hash: str, data: bytes) -> str:
        """
        Store `data` only if it actually hashes to `expected_hash`.

        `write()` is content-addressed by *computed* hash, which is right for local
        writes but useless as a network receipt primitive: it cannot fail, so a peer
        sending corrupted bytes gets them stored happily under the wrong name. Every
        object arriving from outside this repository must come through here.
        """
        actual = hashlib.sha256(data).hexdigest()
        if actual != expected_hash:
            raise ValueError(
                f"Object hash mismatch: requested {expected_hash[:16]}..., "
                f"received content hashing to {actual[:16]}..."
            )
        return self.write(data)

    def write_stream_expecting(self, expected_hash: str, chunks) -> str:
        """
        Stream `chunks` to a staging file, hashing as it goes, and publish it only if
        the digest matches `expected_hash`.

        Never holds the object in RAM, so a multi-gigabyte base blob can be received
        on a small machine. A mismatch deletes the staged file and raises, leaving
        the object store untouched.
        """
        h = hashlib.sha256()
        fd, tmp_path = tempfile.mkstemp(dir=self.tmp_dir)
        written = 0
        try:
            with os.fdopen(fd, 'wb') as dst:
                for chunk in chunks:
                    h.update(chunk)
                    dst.write(chunk)
                    written += len(chunk)
                dst.flush()
                os.fsync(dst.fileno())

            actual = h.hexdigest()
            if actual != expected_hash:
                raise ValueError(
                    f"Object hash mismatch: requested {expected_hash[:16]}..., "
                    f"received content hashing to {actual[:16]}..."
                )

            target_path = self._get_path(expected_hash)
            if self.exists(expected_hash):
                os.remove(tmp_path)
                return expected_hash
            os.makedirs(os.path.dirname(target_path), exist_ok=True)
            os.replace(tmp_path, target_path)
            return expected_hash
        except Exception:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            raise

    def iter_blob(self, obj_hash: str, chunk_size: int = 65536):
        """Yield a stored object in chunks so a server can send it without buffering."""
        path = self._get_path(obj_hash)
        if not os.path.exists(path):
            raise FileNotFoundError(f"Object not found: {obj_hash}")
        with open(path, 'rb') as f:
            while chunk := f.read(chunk_size):
                yield chunk

    def blob_size(self, obj_hash: str) -> int:
        path = self._get_path(obj_hash)
        if not os.path.exists(path):
            raise FileNotFoundError(f"Object not found: {obj_hash}")
        return os.path.getsize(path)

    def gc_tmp(self, min_age_seconds: float = 0.0):
        """
        Delete staging files left in `tmp/` by crashed operations.

        Objects are published with tmpfile -> fsync -> rename, so a crash mid-write
        never corrupts the store -- but it does leave a full-size staging file behind,
        and nothing ever removed them. For multi-gigabyte checkpoints each orphan
        costs a whole checkpoint of disk.

        `min_age_seconds` protects operations still in flight: only files last
        modified longer ago than that are removed. Returns (files_removed,
        bytes_reclaimed).
        """
        removed = 0
        reclaimed = 0
        now = time.time()
        if not os.path.isdir(self.tmp_dir):
            return removed, reclaimed
        for name in os.listdir(self.tmp_dir):
            path = os.path.join(self.tmp_dir, name)
            try:
                st = os.stat(path)
                if not os.path.isfile(path):
                    continue
                if now - st.st_mtime < min_age_seconds:
                    continue
                os.remove(path)
                removed += 1
                reclaimed += st.st_size
            except OSError:
                continue
        return removed, reclaimed

    def list_objects(self):
        """Yield every object hash currently in the store."""
        if not os.path.isdir(self.objects_dir):
            return
        for prefix in os.listdir(self.objects_dir):
            prefix_dir = os.path.join(self.objects_dir, prefix)
            if not os.path.isdir(prefix_dir):
                continue
            for rest in os.listdir(prefix_dir):
                yield prefix + rest

    def delete_object(self, obj_hash: str) -> int:
        """Remove one object, returning the bytes reclaimed (0 if it was absent)."""
        path = self._get_path(obj_hash)
        if not os.path.exists(path):
            return 0
        size = os.path.getsize(path)
        os.remove(path)
        return size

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


class RepoWriteLock:
    """
    Advisory exclusive lock over a repository's write path.

    `commit()` is a read-modify-write of a branch ref (read the parent, write the
    objects, move the ref). Two concurrent committers could both read the same parent
    and the second `update_branch` would drop the first commit from the branch. The
    objects survive -- content-addressed storage makes the loss recoverable -- but the
    branch silently loses a revision.

    An `flock` on `.synapsefs/repo.lock` serialises the whole sequence. It is advisory
    and process-local to this codebase, not a defence against an unrelated process
    editing refs by hand. On platforms without `fcntl` it degrades to a no-op rather
    than failing the commit.
    """

    def __init__(self, synapse_dir: str, timeout: float = 60.0):
        self.lock_path = os.path.join(synapse_dir, "repo.lock")
        self.timeout = timeout
        self._fd = None

    def __enter__(self):
        if not _HAS_FCNTL:
            return self
        os.makedirs(os.path.dirname(self.lock_path), exist_ok=True)
        self._fd = os.open(self.lock_path, os.O_CREAT | os.O_RDWR, 0o644)
        deadline = time.time() + self.timeout
        while True:
            try:
                fcntl.flock(self._fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return self
            except OSError as e:
                if e.errno not in (errno.EACCES, errno.EAGAIN):
                    os.close(self._fd)
                    self._fd = None
                    raise
                if time.time() >= deadline:
                    os.close(self._fd)
                    self._fd = None
                    raise TimeoutError(
                        f"Timed out after {self.timeout}s waiting for the repository "
                        f"write lock at {self.lock_path}. Another commit is in progress."
                    )
                time.sleep(0.02)

    def __exit__(self, exc_type, exc, tb):
        if self._fd is not None:
            try:
                fcntl.flock(self._fd, fcntl.LOCK_UN)
            finally:
                os.close(self._fd)
                self._fd = None
        return False
