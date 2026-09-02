import json
import hashlib
from dataclasses import asdict
from .models import Tree, Commit
from .storage import StorageBackend

class ObjectStore:
    """Translates high-level Python objects into raw bytes for the StorageBackend."""
    def __init__(self, backend: StorageBackend):
        self.backend = backend

    def exists(self, obj_hash: str) -> bool:
        return self.backend.exists(obj_hash)

    def save_blob(self, raw_tensor_bytes: bytes) -> str:
        return self.backend.write(raw_tensor_bytes)

    def load_blob(self, obj_hash: str) -> bytes:
        data = self.backend.read(obj_hash)
        self._verify_hash(data, obj_hash)
        return data

    def save_blob_from_path(self, file_path: str) -> str:
        return self.backend.write_from_path(file_path)

    def load_blob_to_path(self, obj_hash: str, dest_path: str):
        self.backend.read_to_path(obj_hash, dest_path)

    def save_tree(self, tree: Tree) -> str:
        data = json.dumps(asdict(tree), sort_keys=True).encode('utf-8')
        return self.backend.write(data)

    def save_commit(self, commit: Commit) -> str:
        data = json.dumps(asdict(commit), sort_keys=True).encode('utf-8')
        return self.backend.write(data)

    def load_tree(self, tree_hash: str) -> Tree:
        data = self.backend.read(tree_hash)
        self._verify_hash(data, tree_hash)
        raw = json.loads(data)
        
        from .models import TreeEntry
        if "entries" in raw:
            entries = {k: TreeEntry(**v) for k, v in raw["entries"].items()}
            return Tree(entries=entries)
        elif "blobs" in raw:
            entries = {k: TreeEntry(hash=v, blob_type="full") for k, v in raw["blobs"].items()}
            return Tree(entries=entries)
        else:
            return Tree(entries={})

    def load_commit(self, commit_hash: str) -> Commit:
        data = self.backend.read(commit_hash)
        self._verify_hash(data, commit_hash)
        return Commit(**json.loads(data))

    def _verify_hash(self, data: bytes, expected_hash: str):
        if hashlib.sha256(data).hexdigest() != expected_hash:
            raise ValueError(f"CORRUPTION DETECTED: Hash mismatch for {expected_hash}")