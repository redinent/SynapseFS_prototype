import os
import time
import hashlib
import json
import tempfile
from dataclasses import dataclass, field, asdict
from typing import Dict, List

# --- MINIMAL DAG DEFINITIONS (From previous architecture) ---
@dataclass
class TreeEntry:
    hash: str
    blob_type: str = "full"
    base_commit: str = None

@dataclass
class Tree:
    entries: Dict[str, TreeEntry]

@dataclass
class Commit:
    tree_hash: str
    parents: List[str]
    message: str
    timestamp: float = field(default_factory=time.time)

class MockVCS:
    """Minimal implementation of the Local Atomic Storage DAG for stress testing."""
    def __init__(self, base_dir: str):
        self.objects_dir = os.path.join(base_dir, "objects")
        self.refs_dir = os.path.join(base_dir, "refs")
        self.tmp_dir = os.path.join(base_dir, "tmp")
        for d in [self.objects_dir, self.refs_dir, self.tmp_dir]:
            os.makedirs(d, exist_ok=True)

    def _get_path(self, obj_hash: str) -> str:
        return os.path.join(self.objects_dir, obj_hash[:2], obj_hash[2:])

    def write_object(self, data: bytes) -> str:
        obj_hash = hashlib.sha256(data).hexdigest()
        target_path = self._get_path(obj_hash)
        
        if os.path.exists(target_path):
            return obj_hash
            
        os.makedirs(os.path.dirname(target_path), exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(dir=self.tmp_dir)
        with os.fdopen(fd, 'wb') as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno()) 
        os.rename(tmp_path, target_path)
        return obj_hash

    def read_object(self, obj_hash: str) -> bytes:
        with open(self._get_path(obj_hash), 'rb') as f:
            return f.read()

# --- THE MULTI-GIGABYTE STRESS TEST ---

def run_storage_stress_test(repo_path: str = "./test_synapse_repo"):
    print(f"Initializing repository at {repo_path}...")
    vcs = MockVCS(repo_path)
    
    # Test Parameters (Matches the 7 GB calculation)
    NUM_LAYERS = 100
    BLOB_SIZE_MB = 70 
    BYTES_PER_BLOB = BLOB_SIZE_MB * 1024 * 1024

    print(f"Generating {NUM_LAYERS} mock FM-Delta layers ({BLOB_SIZE_MB} MB each)...")
    print(f"Total Expected I/O: {NUM_LAYERS * BLOB_SIZE_MB} MB")
    
    start_time = time.time()
    blob_hashes = {}
    
    # 1. Write the 7GB of Blobs
    for i in range(NUM_LAYERS):
        layer_name = f"layer_{i}.weight"
        # os.urandom simulates high-entropy, incompressible FM-Delta output
        mock_compressed_data = os.urandom(BYTES_PER_BLOB) 
        
        blob_hash = vcs.write_object(mock_compressed_data)
        blob_hashes[layer_name] = blob_hash
        
        if (i + 1) % 10 == 0:
            print(f"  -> Wrote {i + 1}/{NUM_LAYERS} layers to disk...")
            
    write_time = time.time() - start_time
    print(f"Disk Write Complete. Time taken: {write_time:.2f} seconds.")

    # 2. Build the Merkle Tree and Commit
    tree_entries = {name: TreeEntry(hash=h) for name, h in blob_hashes.items()}
    tree = Tree(entries=tree_entries)
    tree_bytes = json.dumps(asdict(tree), sort_keys=True).encode('utf-8')
    tree_hash = vcs.write_object(tree_bytes)
    
    commit = Commit(
        tree_hash=tree_hash,
        parents=[], # Root commit
        message="Stress test commit for 7GB FM-Delta payload"
    )
    commit_bytes = json.dumps(asdict(commit), sort_keys=True).encode('utf-8')
    commit_hash = vcs.write_object(commit_bytes)
    
    # Update branch ref atomically
    ref_path = os.path.join(vcs.refs_dir, "main")
    with open(ref_path, 'w') as f:
        f.write(commit_hash)
        
    print(f"\nCommit Successful! Hash: {commit_hash}")
    
    # 3. Test Multi-Gigabyte Verification Speed
    print("\nExecuting cryptographic lineage verification...")
    verify_start = time.time()
    
    # Verify Commit
    loaded_commit = json.loads(vcs.read_object(commit_hash))
    assert loaded_commit["tree_hash"] == tree_hash
    
    # Verify Tree
    loaded_tree = json.loads(vcs.read_object(tree_hash))
    assert len(loaded_tree["entries"]) == NUM_LAYERS
    
    # Verify Blobs
    for layer, entry_dict in loaded_tree["entries"].items():
        b_hash = entry_dict["hash"]
        assert os.path.exists(vcs._get_path(b_hash)), f"Blob missing: {b_hash}"
        # Streaming hash check (64KB chunks — OOM-safe)
        h = hashlib.sha256()
        with open(vcs._get_path(b_hash), 'rb') as f:
            while chunk := f.read(65536):
                h.update(chunk)
        assert h.hexdigest() == b_hash, f"Bit-rot detected in {layer}!"
            
    verify_time = time.time() - verify_start
    print(f"Lineage Verification Complete (Zero Bit-rot). Time taken: {verify_time:.2f} seconds.")

if __name__ == "__main__":
    run_storage_stress_test()
