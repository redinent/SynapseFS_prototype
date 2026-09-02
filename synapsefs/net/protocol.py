import os
import json
from typing import Set, List, Dict, Tuple
from synapsefs.vcs.vcs import SynapseVCS
from synapsefs.vcs.object_store import ObjectStore


def collect_reachable_objects_detailed(
    store: ObjectStore, head_commit_hash: str
) -> Tuple[Set[str], List[str]]:
    """
    Walk the Merkle DAG from `head_commit_hash`, returning
    `(reachable, unreadable)`.

    `unreadable` names every object the traversal needed but could not load -- missing
    or corrupt commits, trees, and the blobs a tree points at. Reporting them instead
    of skipping them matters more than it looks:

    * `_missing_from_head` (the server's push guard) derives its answer from this walk
      over its *own* store. When a missing commit silently truncated the traversal,
      everything beneath the hole became invisible, so the guard could only ever see
      objects at the frontier of what the server already had -- it accepted a ref
      advance onto a history with a hole in the middle and the peer's repository was
      permanently unreadable from that ref.
    * `SynapseVCS.reachable_objects` has the same shape, and `gc(prune_objects=True)`
      deletes whatever it does not return. One lost commit object turned into "every
      ancestor is garbage", including the full-blob anchor that all the surviving
      deltas reconstruct against.

    `entry.base_commit` is followed as a real graph edge. Today `_find_anchor` only ever
    returns an ancestor, so `parents` alone happens to cover it; that is an invariant no
    code enforces, and the cost of not relying on it is one `queue.append`.
    """
    reachable: Set[str] = set()
    unreadable: List[str] = []
    seen: Set[str] = set()
    queue = [head_commit_hash]

    while queue:
        commit_hash = queue.pop(0)
        if commit_hash in seen:
            continue
        seen.add(commit_hash)

        if not store.exists(commit_hash):
            unreadable.append(commit_hash)
            continue
        try:
            commit = store.load_commit(commit_hash)
        except Exception:
            unreadable.append(commit_hash)
            continue
        reachable.add(commit_hash)

        tree_hash = commit.tree_hash
        if not store.exists(tree_hash):
            unreadable.append(tree_hash)
        else:
            try:
                tree = store.load_tree(tree_hash)
            except Exception:
                unreadable.append(tree_hash)
            else:
                reachable.add(tree_hash)
                for entry in tree.entries.values():
                    if store.exists(entry.hash):
                        reachable.add(entry.hash)
                    else:
                        unreadable.append(entry.hash)
                    # An anchor is reachable in its own right: a delta is worthless
                    # without the full blob it was taken against.
                    base = getattr(entry, "base_commit", None)
                    if base:
                        queue.append(base)

        queue.extend(commit.parents)

    return reachable, unreadable


def collect_reachable_objects(store: ObjectStore, head_commit_hash: str) -> Set[str]:
    """
    Every object hash reachable from `head_commit_hash`.

    Thin wrapper over `collect_reachable_objects_detailed` for callers that only need
    the set. Callers making a *safety* decision (advancing a ref, deleting objects)
    must use the detailed form and refuse to act when `unreadable` is non-empty.
    """
    reachable, _unreadable = collect_reachable_objects_detailed(store, head_commit_hash)
    return reachable


def compute_missing_objects(store: ObjectStore, remote_reachable_hashes: List[str]) -> List[str]:
    """
    Identifies which content-addressed objects are missing from the local object store.
    """
    return [h for h in remote_reachable_hashes if not store.exists(h)]
