import os
import json
from typing import Set, List, Dict
from synapsefs.vcs.vcs import SynapseVCS
from synapsefs.vcs.object_store import ObjectStore

def collect_reachable_objects(store: ObjectStore, head_commit_hash: str) -> Set[str]:
    """
    Traverses the Merkle DAG from head_commit_hash backwards,
    collecting all reachable commit, tree, and blob hashes.
    """
    reachable: Set[str] = set()
    queue = [head_commit_hash]
    
    while queue:
        commit_hash = queue.pop(0)
        if commit_hash in reachable or not store.exists(commit_hash):
            continue
        reachable.add(commit_hash)
        
        try:
            commit = store.load_commit(commit_hash)
        except Exception:
            continue
            
        tree_hash = commit.tree_hash
        if store.exists(tree_hash):
            reachable.add(tree_hash)
            try:
                tree = store.load_tree(tree_hash)
                for entry in tree.entries.values():
                    reachable.add(entry.hash)
            except Exception:
                pass
                
        queue.extend(commit.parents)
        
    return reachable

def compute_missing_objects(store: ObjectStore, remote_reachable_hashes: List[str]) -> List[str]:
    """
    Identifies which content-addressed objects are missing from the local object store.
    """
    return [h for h in remote_reachable_hashes if not store.exists(h)]
