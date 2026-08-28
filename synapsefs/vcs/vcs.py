import os
import time
from typing import Optional, List, Dict, Tuple
from .storage import LocalAtomicStorage
from .object_store import ObjectStore
from .models import Tree, Commit, TreeEntry


class SynapseVCS:
    """
    High-level orchestrator for version control operations.
    
    Implements Git-like semantics (init, commit, checkout, branch, log, verify, merge)
    over a content-addressable Merkle DAG backed by LocalAtomicStorage.
    """
    
    SYNAPSE_DIR = ".synapsefs"
    
    def __init__(self, repo_dir: str):
        self.repo_dir = os.path.abspath(repo_dir)
        self.synapse_dir = os.path.join(self.repo_dir, self.SYNAPSE_DIR)
        self.refs_dir = os.path.join(self.synapse_dir, "refs")
        self.head_path = os.path.join(self.synapse_dir, "HEAD")
        
        os.makedirs(self.refs_dir, exist_ok=True)
        
        self.backend = LocalAtomicStorage(self.synapse_dir)
        self.store = ObjectStore(self.backend)
    
    # ==========================================
    # INIT
    # ==========================================
    
    @classmethod
    def init(cls, repo_dir: str) -> 'SynapseVCS':
        """Initialize a new SynapseFS repository."""
        repo_dir = os.path.abspath(repo_dir)
        synapse_dir = os.path.join(repo_dir, cls.SYNAPSE_DIR)
        
        for subdir in ["refs", "objects", "tmp"]:
            os.makedirs(os.path.join(synapse_dir, subdir), exist_ok=True)
        
        head_path = os.path.join(synapse_dir, "HEAD")
        if not os.path.exists(head_path):
            with open(head_path, 'w') as f:
                f.write("main")
        
        return cls(repo_dir)
    
    # ==========================================
    # BRANCH MANAGEMENT
    # ==========================================
    
    def get_current_branch(self) -> str:
        if os.path.exists(self.head_path):
            with open(self.head_path, 'r') as f:
                return f.read().strip()
        return "main"
    
    def _set_current_branch(self, branch_name: str):
        self.backend.atomic_write_ref(self.head_path, branch_name)
    
    def update_branch(self, branch_name: str, commit_hash: str):
        ref_path = os.path.join(self.refs_dir, branch_name)
        self.backend.atomic_write_ref(ref_path, commit_hash)
    
    def get_branch(self, branch_name: str) -> Optional[str]:
        ref_path = os.path.join(self.refs_dir, branch_name)
        if os.path.exists(ref_path):
            with open(ref_path, 'r') as f:
                return f.read().strip()
        return None
    
    def list_branches(self) -> List[str]:
        if not os.path.exists(self.refs_dir):
            return []
        return sorted(f for f in os.listdir(self.refs_dir) if not f.startswith('.'))
    
    def create_branch(self, branch_name: str, source_branch: Optional[str] = None):
        source = source_branch or self.get_current_branch()
        source_hash = self.get_branch(source)
        if source_hash is None:
            raise ValueError(f"Source branch '{source}' does not exist or has no commits.")
        if self.get_branch(branch_name) is not None:
            raise ValueError(f"Branch '{branch_name}' already exists.")
        self.update_branch(branch_name, source_hash)

    def branch(self, branch_name: Optional[str] = None, source_branch: Optional[str] = None) -> List[str] | str:
        if branch_name is not None:
            self.create_branch(branch_name, source_branch)
            return branch_name
        return self.list_branches()

    def status(self) -> Dict[str, Optional[str]]:
        return {
            "branch": self.get_current_branch(),
            "head": self.get_head_commit()
        }
    
    def get_head_commit(self) -> Optional[str]:
        return self.get_branch(self.get_current_branch())
    
    # ==========================================
    # COMMIT
    # ==========================================
    
    def commit(self, file_paths: List[str], message: str) -> str:
        """
        Creates a new commit from the given checkpoint files.
        If a .safetensors file is being committed, we attempt to diff it against
        the previous version from the HEAD commit to produce a highly compressed .syndiff.
        """
        entries: Dict[str, TreeEntry] = {}
        
        parent_hash = self.get_head_commit()
        parent_tree = None
        if parent_hash:
            parent_commit = self.store.load_commit(parent_hash)
            parent_tree = self.store.load_tree(parent_commit.tree_hash)
            
        for path in file_paths:
            name = os.path.basename(path)
            
            if name.endswith(".safetensors") and parent_tree and name in parent_tree.entries:
                parent_file_path = os.path.join(self.backend.tmp_dir, f"base_{name}")
                diff_path = os.path.join(self.backend.tmp_dir, f"diff_{name}")
                
                try:
                    self._checkout_file(parent_hash, name, parent_file_path)
                    
                    from synapsefs.core.artifact import create_diff_artifact
                    create_diff_artifact(parent_file_path, path, diff_path)
                    
                    with open(diff_path, 'rb') as f:
                        blob_hash = self.store.save_blob(f.read())
                    entries[name] = TreeEntry(hash=blob_hash, blob_type="syndiff", base_commit=parent_hash)
                    
                    if os.path.exists(parent_file_path): os.remove(parent_file_path)
                    if os.path.exists(diff_path): os.remove(diff_path)
                    continue
                    
                except Exception as e:
                    # Fallback to full file on error (e.g., topology divergence, fake test data)
                    print(f"Warning: Failed to create diff artifact for {name}, falling back to full blob. Error: {e}")
                    if os.path.exists(parent_file_path): os.remove(parent_file_path)
                    if os.path.exists(diff_path): os.remove(diff_path)
            
            # Full file fallback
            with open(path, 'rb') as f:
                blob_hash = self.store.save_blob(f.read())
            entries[name] = TreeEntry(hash=blob_hash, blob_type="full", base_commit=None)
        
        tree = Tree(entries=entries)
        tree_hash = self.store.save_tree(tree)
        
        parents = []
        if parent_hash is not None:
            parents.append(parent_hash)
        
        commit_obj = Commit(
            tree_hash=tree_hash,
            parents=parents,
            message=message
        )
        commit_hash = self.store.save_commit(commit_obj)
        
        current_branch = self.get_current_branch()
        self.update_branch(current_branch, commit_hash)
        
        return commit_hash
    
    # ==========================================
    # CHECKOUT
    # ==========================================
    
    def _checkout_file(self, commit_hash: str, filename: str, out_path: str):
        """Recursively checks out a file. Handles base reconstruction for syndiffs."""
        commit = self.store.load_commit(commit_hash)
        tree = self.store.load_tree(commit.tree_hash)
        entry = tree.entries.get(filename)
        if not entry:
            raise ValueError(f"File {filename} not in commit {commit_hash}")

        if entry.blob_type == "full":
            blob_data = self.backend.read(entry.hash)
            self.store._verify_hash(blob_data, entry.hash)
            with open(out_path, 'wb') as f:
                f.write(blob_data)
        elif entry.blob_type == "syndiff":
            if not entry.base_commit:
                raise ValueError(f"syndiff entry for {filename} missing base_commit")
                
            base_path = os.path.join(self.backend.tmp_dir, f"base_{entry.base_commit}_{filename}")
            self._checkout_file(entry.base_commit, filename, base_path)
            
            diff_data = self.backend.read(entry.hash)
            self.store._verify_hash(diff_data, entry.hash)
            diff_path = os.path.join(self.backend.tmp_dir, f"diff_{entry.hash}")
            with open(diff_path, 'wb') as f:
                f.write(diff_data)
                
            from synapsefs.core.artifact import apply_diff_artifact
            apply_diff_artifact(base_path, diff_path, out_path)
            
            os.remove(base_path)
            os.remove(diff_path)
        else:
            raise ValueError(f"Unknown blob_type: {entry.blob_type}")
            
    def checkout(self, target: str, output_dir: Optional[str] = None) -> str:
        """Checkout a branch or commit, restoring files and applying diff artifacts."""
        out = output_dir or self.repo_dir
        os.makedirs(out, exist_ok=True)
        
        branch_hash = self.get_branch(target)
        if branch_hash is not None:
            self._set_current_branch(target)
            commit_hash = branch_hash
        else:
            commit_hash = target
        
        commit = self.store.load_commit(commit_hash)
        tree = self.store.load_tree(commit.tree_hash)
        
        for filename in tree.entries:
            filepath = os.path.join(out, filename)
            self._checkout_file(commit_hash, filename, filepath)
        
        return commit_hash
    
    # ==========================================
    # LOG
    # ==========================================
    
    def log(self, branch_name: Optional[str] = None, max_entries: int = 50) -> List[Tuple[str, Commit]]:
        branch = branch_name or self.get_current_branch()
        head = self.get_branch(branch)
        if head is None:
            return []
        
        entries: List[Tuple[str, Commit]] = []
        visited: set = set()
        queue = [head]
        
        while queue and len(entries) < max_entries:
            commit_hash = queue.pop(0)
            if commit_hash in visited:
                continue
            visited.add(commit_hash)
            
            commit = self.store.load_commit(commit_hash)
            entries.append((commit_hash, commit))
            queue.extend(commit.parents)
        
        return entries
    
    # ==========================================
    # VERIFY
    # ==========================================
    
    def verify(self, branch_name: Optional[str] = None) -> Tuple[bool, int, int]:
        branch = branch_name or self.get_current_branch()
        head_commit = self.get_branch(branch)
        if not head_commit:
            raise ValueError(f"Branch '{branch}' does not exist or has no commits.")
        
        visited: set = set()
        stack = [head_commit]
        commit_count = 0
        blob_count = 0
        
        while stack:
            curr_hash = stack.pop()
            if curr_hash in visited:
                continue
            
            commit = self.store.load_commit(curr_hash)
            tree = self.store.load_tree(commit.tree_hash)
            commit_count += 1
            
            for blob_name, entry in tree.entries.items():
                if not self.backend.verify_blob_streaming(entry.hash):
                    raise ValueError(
                        f"CORRUPTION DETECTED: Hash mismatch for blob '{blob_name}' "
                        f"(hash: {entry.hash[:16]}...) in commit {curr_hash[:12]}..."
                    )
                blob_count += 1
            
            visited.add(curr_hash)
            stack.extend(commit.parents)
        
        return True, commit_count, blob_count
    
    # ==========================================
    # MERGE
    # ==========================================
    
    def _find_lca(self, hash_a: str, hash_b: str) -> Optional[str]:
        ancestors_a: set = set()
        queue = [hash_a]
        while queue:
            h = queue.pop(0)
            if h in ancestors_a:
                continue
            ancestors_a.add(h)
            commit = self.store.load_commit(h)
            queue.extend(commit.parents)
        
        visited: set = set()
        queue = [hash_b]
        while queue:
            h = queue.pop(0)
            if h in visited:
                continue
            if h in ancestors_a:
                return h
            visited.add(h)
            commit = self.store.load_commit(h)
            queue.extend(commit.parents)
        
        return None
    
    def _is_ancestor(self, potential_ancestor: str, descendant: str) -> bool:
        visited: set = set()
        stack = [descendant]
        while stack:
            h = stack.pop()
            if h == potential_ancestor:
                return True
            if h in visited:
                continue
            visited.add(h)
            commit = self.store.load_commit(h)
            stack.extend(commit.parents)
        return False
    
    def merge(self, source_branch: str, message: Optional[str] = None) -> str:
        current_branch = self.get_current_branch()
        current_hash = self.get_branch(current_branch)
        source_hash = self.get_branch(source_branch)
        
        if current_hash is None:
            raise ValueError(f"Current branch '{current_branch}' has no commits.")
        if source_hash is None:
            raise ValueError(f"Source branch '{source_branch}' does not exist or has no commits.")
        
        if current_hash == source_hash:
            return current_hash
        
        if self._is_ancestor(current_hash, source_hash):
            self.update_branch(current_branch, source_hash)
            return source_hash
        
        if self._is_ancestor(source_hash, current_hash):
            return current_hash
        
        lca_hash = self._find_lca(current_hash, source_hash)
        if lca_hash is None:
            raise ValueError("Cannot merge: no common ancestor found between branches.")
        
        base_tree = self.store.load_tree(self.store.load_commit(lca_hash).tree_hash)
        ours_tree = self.store.load_tree(self.store.load_commit(current_hash).tree_hash)
        theirs_tree = self.store.load_tree(self.store.load_commit(source_hash).tree_hash)
        
        merged_entries: Dict[str, TreeEntry] = dict(ours_tree.entries)
        conflicts: List[str] = []
        
        all_names = set(base_tree.entries) | set(ours_tree.entries) | set(theirs_tree.entries)
        
        for name in all_names:
            base_hash = base_tree.entries[name].hash if name in base_tree.entries else None
            ours_hash = ours_tree.entries[name].hash if name in ours_tree.entries else None
            theirs_hash = theirs_tree.entries[name].hash if name in theirs_tree.entries else None
            
            if ours_hash == theirs_hash:
                if name in ours_tree.entries:
                    merged_entries[name] = ours_tree.entries[name]
                else:
                    merged_entries.pop(name, None)
            elif ours_hash == base_hash:
                if name in theirs_tree.entries:
                    merged_entries[name] = theirs_tree.entries[name]
                else:
                    merged_entries.pop(name, None)
            elif theirs_hash == base_hash:
                pass
            else:
                conflicts.append(name)
        
        if conflicts:
            raise ValueError(
                f"Merge conflict on tensors: {conflicts}. "
                f"Both branches modified these tensors differently from the common ancestor."
            )
        
        merged_tree = Tree(entries=merged_entries)
        merged_tree_hash = self.store.save_tree(merged_tree)
        
        merge_msg = message or f"Merge branch '{source_branch}' into {current_branch}"
        merge_commit = Commit(
            tree_hash=merged_tree_hash,
            parents=[current_hash, source_hash],
            message=merge_msg
        )
        merge_hash = self.store.save_commit(merge_commit)
        self.update_branch(current_branch, merge_hash)
        self.checkout(current_branch)
        
        return merge_hash
