import os
import re
from typing import Optional, List, Dict, Tuple
from .storage import LocalAtomicStorage, RepoWriteLock
from .object_store import ObjectStore
from .models import Tree, Commit, TreeEntry

#: Branch names become filenames under `.synapsefs/refs/`. Without this, a pushed ref
#: named `../../pwned` escaped the refs directory entirely (`update_branch` joins the
#: name straight onto `refs_dir`), letting a peer create files at chosen paths in the
#: repository. Keep it to the characters a branch legitimately needs.
_BRANCH_RE = re.compile(r"^[A-Za-z0-9._-][A-Za-z0-9._/-]*$")


class InvalidBranchNameError(ValueError):
    """Raised when a branch name is not a safe, single-segment-ish ref name."""


def validate_branch_name(name) -> str:
    if (not isinstance(name, str) or not name or len(name) > 255
            or not _BRANCH_RE.match(name)
            or name.startswith("/") or name.endswith("/")
            or ".." in name or "//" in name):
        raise InvalidBranchNameError(f"Invalid branch name: {name!r}")
    return name


class MergeConflictError(ValueError):
    """
    Raised when two branches changed the same checkpoint file differently.

    Subclasses ValueError so existing `except ValueError` handlers keep working, while
    callers that want the file list can read `.conflicts`.
    """

    def __init__(self, message: str, conflicts: Optional[List[str]] = None):
        super().__init__(message)
        self.conflicts = conflicts or []


class SynapseVCS:
    """
    High-level orchestrator for version control operations.
    
    Implements Git-like semantics (init, commit, checkout, branch, log, verify, merge)
    over a content-addressable Merkle DAG backed by LocalAtomicStorage.
    """
    
    SYNAPSE_DIR = ".synapsefs"

    # ---- Delta storage policy -------------------------------------------------
    # A .syndiff is always taken against an *anchor* commit that stores the file as
    # a full blob, never against the immediate parent. Every reconstruction is then
    # exactly one hop (anchor + one delta) instead of walking a parent chain whose
    # cost grows linearly with history length.
    #
    # If a delta grows past ANCHOR_RATIO_THRESHOLD of the raw checkpoint the file is
    # re-anchored (stored full again), which bounds delta size as a model drifts
    # away from its anchor. 0.70 sits above the measured saturation point for
    # realistic fine-tuning drift and below the point where a delta stops paying for
    # itself. See documentation.md ("Storage format") for the measurements.
    ANCHOR_RATIO_THRESHOLD = 0.70
    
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
    
    # HEAD holds either a branch name ("main") or, when a bare commit has been
    # checked out, "detached:<commit-hash>". Checking out a commit hash used to leave
    # HEAD pointing at the branch, so the next commit silently parented off the branch
    # tip instead of the state the user had just restored.
    DETACHED_PREFIX = "detached:"

    def _read_head(self) -> str:
        if os.path.exists(self.head_path):
            with open(self.head_path, 'r') as f:
                return f.read().strip()
        return "main"

    def is_detached(self) -> bool:
        return self._read_head().startswith(self.DETACHED_PREFIX)

    def get_current_branch(self) -> Optional[str]:
        """The checked-out branch name, or None when HEAD is detached."""
        head = self._read_head()
        if head.startswith(self.DETACHED_PREFIX):
            return None
        return head

    def _set_current_branch(self, branch_name: str):
        self.backend.atomic_write_ref(self.head_path, branch_name)

    def _set_detached_head(self, commit_hash: str):
        self.backend.atomic_write_ref(self.head_path, self.DETACHED_PREFIX + commit_hash)
    
    def update_branch(self, branch_name: str, commit_hash: str):
        validate_branch_name(branch_name)
        ref_path = os.path.join(self.refs_dir, branch_name)
        self.backend.atomic_write_ref(ref_path, commit_hash)

    def get_branch(self, branch_name: str) -> Optional[str]:
        try:
            validate_branch_name(branch_name)
        except InvalidBranchNameError:
            return None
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
        if source is None:
            # Detached HEAD: branch off the commit that is actually checked out.
            source_hash = self.get_head_commit()
            source = source_hash
        else:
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
            "head": self.get_head_commit(),
            "detached": self.is_detached()
        }
    
    def get_head_commit(self) -> Optional[str]:
        head = self._read_head()
        if head.startswith(self.DETACHED_PREFIX):
            return head[len(self.DETACHED_PREFIX):] or None
        return self.get_branch(head)
    
    # ==========================================
    # COMMIT
    # ==========================================

    def _find_anchor(self, start_commit: Optional[str], filename: str) -> Optional[str]:
        """
        Walk `base_commit` links back from `start_commit` until reaching the commit
        that stores `filename` as a full blob, and return that commit's hash.

        For anchored repositories this terminates in one step, because a syndiff's
        base_commit already points at the anchor. For legacy parent-chained
        repositories it walks the chain, which is exactly what lets the next commit
        re-anchor onto a real full blob. Returns None if the file has no full-blob
        ancestor (e.g. it does not exist in this history).
        """
        seen = set()
        current = start_commit
        while current and current not in seen:
            seen.add(current)
            try:
                tree = self.store.load_tree(self.store.load_commit(current).tree_hash)
            except (FileNotFoundError, ValueError):
                return None
            entry = tree.entries.get(filename)
            if entry is None:
                return None
            if entry.blob_type == "full":
                return current
            current = entry.base_commit
        return None

    def _anchor_blob_path(self, anchor_hash: str, filename: str) -> str:
        """
        On-disk path of the anchor's checkpoint, read directly from the object store.

        A `full` blob is byte-identical to the original .safetensors file, so the
        differ can stream from it in place -- no temporary copy is made, which is
        what keeps committing a multi-gigabyte checkpoint from doubling its disk and
        RAM cost. The path is read-only as far as the differ is concerned.
        """
        anchor_tree = self.store.load_tree(self.store.load_commit(anchor_hash).tree_hash)
        anchor_blob = anchor_tree.entries[filename].hash

        # Verify before differing against it. `get_path` hands back raw bytes with no
        # integrity check, and every delta taken against a corrupted anchor encodes
        # that corruption *as if it were real content*. The resulting objects all hash
        # correctly, so `verify()` reports a clean repository forever while checkout
        # silently returns a checkpoint that never existed -- a byte-exactness
        # (clause 1.f) violation no later verification can detect. The differ is about
        # to stream this whole file several times during alignment anyway, so one
        # sha256 pass is cheap relative to the operation it guards.
        if not self.backend.verify_blob_streaming(anchor_blob):
            raise ValueError(
                f"CORRUPTION DETECTED: anchor blob for '{filename}' in commit "
                f"{anchor_hash[:12]}... (hash: {anchor_blob[:16]}...) failed "
                f"verification; refusing to compute a delta against it."
            )
        return self.backend.get_path(anchor_blob)
    
    def commit(self, file_paths: List[str], message: str) -> str:
        """
        Creates a new commit from the given checkpoint files.
        If a .safetensors file is being committed, we attempt to diff it against
        the previous version from the HEAD commit to produce a highly compressed .syndiff.

        The whole sequence -- read parent, write objects, move the ref -- runs under
        the repository write lock, so two concurrent committers cannot both read the
        same parent and have the second one drop the first commit off the branch.

        Files already tracked by the parent commit and not named here are carried
        forward unchanged; `commit()` is a snapshot of the repository, not of the
        argument list.
        """
        with RepoWriteLock(self.synapse_dir):
            return self._commit_locked(file_paths, message)

    def _commit_locked(self, file_paths: List[str], message: str) -> str:
        entries: Dict[str, TreeEntry] = {}
        
        parent_hash = self.get_head_commit()
        parent_tree = None
        if parent_hash:
            parent_commit = self.store.load_commit(parent_hash)
            parent_tree = self.store.load_tree(parent_commit.tree_hash)
            entries = dict(parent_tree.entries)
            
        for path in file_paths:
            name = os.path.basename(path)
            
            anchor_hash = None
            if name.endswith(".safetensors") and parent_tree and name in parent_tree.entries:
                anchor_hash = self._find_anchor(parent_hash, name)

            if anchor_hash is not None:
                diff_path = os.path.join(self.backend.tmp_dir, f"diff_{name}")
                try:
                    # Stream straight out of the anchor's stored blob: no temp copy.
                    anchor_blob_path = self._anchor_blob_path(anchor_hash, name)

                    from synapsefs.core.artifact import create_diff_artifact
                    create_diff_artifact(anchor_blob_path, path, diff_path)

                    diff_size = os.path.getsize(diff_path)
                    raw_size = os.path.getsize(path)

                    if diff_size < raw_size * self.ANCHOR_RATIO_THRESHOLD:
                        blob_hash = self.store.save_blob_from_path(diff_path)
                        entries[name] = TreeEntry(hash=blob_hash, blob_type="syndiff",
                                                  base_commit=anchor_hash)
                        os.remove(diff_path)
                        continue

                    # The delta has drifted too far from its anchor to be worth
                    # storing; fall through and re-anchor this file as a full blob.
                    print(f"Note: delta for {name} is {diff_size / raw_size * 100:.1f}% of the "
                          f"checkpoint (threshold {self.ANCHOR_RATIO_THRESHOLD * 100:.0f}%); "
                          f"re-anchoring as a full blob.")
                    os.remove(diff_path)

                except Exception as e:
                    # Fallback to full file on error (e.g. topology divergence,
                    # unalignable checkpoints, non-float dtypes, fake test data).
                    print(f"Warning: Failed to create diff artifact for {name}, falling back to full blob. Error: {e}")
                    if os.path.exists(diff_path): os.remove(diff_path)

            # Full blob: first commit of this file, a new file, an unalignable or
            # failed diff, or a deliberate re-anchor. This commit becomes the anchor
            # for subsequent deltas of this file.
            blob_hash = self.store.save_blob_from_path(path)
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
        if current_branch is None:
            # Detached HEAD: advance HEAD itself and leave every branch alone, so the
            # new commit is anchored to the state that was actually checked out.
            self._set_detached_head(commit_hash)
        else:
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
            self.store.load_blob_to_path(entry.hash, out_path)
        elif entry.blob_type == "syndiff":
            if not entry.base_commit:
                raise ValueError(f"syndiff entry for {filename} missing base_commit")

            from synapsefs.core.artifact import apply_diff_artifact

            base_tree = self.store.load_tree(
                self.store.load_commit(entry.base_commit).tree_hash)
            base_entry = base_tree.entries.get(filename)
            if base_entry is None:
                raise ValueError(
                    f"syndiff base commit {entry.base_commit[:12]} has no entry "
                    f"for '{filename}'")

            tmp_base = None
            try:
                if base_entry.blob_type == "full":
                    # Anchored fast path (always taken for repositories written by
                    # this codebase): a full blob is byte-identical to the original
                    # .safetensors file, so the differ can stream from the object
                    # store in place. Copying it to tmp/ first cost a full extra
                    # checkpoint of disk and I/O per checkout; a streaming hash pass
                    # gives the same verify-on-read guarantee the copy did.
                    if not self.backend.verify_blob_streaming(base_entry.hash):
                        raise ValueError(
                            f"CORRUPTION DETECTED: anchor blob for '{filename}' in "
                            f"commit {entry.base_commit[:12]}... failed verification")
                    base_path = self.backend.get_path(base_entry.hash)
                else:
                    # Legacy chained-syndiff layout: the base itself must be
                    # reconstructed before this delta can be applied.
                    tmp_base = os.path.join(
                        self.backend.tmp_dir, f"base_{entry.base_commit}_{filename}")
                    self._checkout_file(entry.base_commit, filename, tmp_base)
                    base_path = tmp_base

                if not self.backend.verify_blob_streaming(entry.hash):
                    raise ValueError(
                        f"CORRUPTION DETECTED: diff blob for '{filename}' "
                        f"(hash: {entry.hash[:16]}...) failed verification")
                diff_path = self.backend.get_path(entry.hash)

                apply_diff_artifact(base_path, diff_path, out_path)
            finally:
                # Reconstruction failures used to leave the temporary behind -- a
                # full-size checkpoint copy on the legacy path.
                if tmp_base and os.path.exists(tmp_base):
                    os.remove(tmp_base)
        else:
            raise ValueError(f"Unknown blob_type: {entry.blob_type}")
            
    def checkout(self, target: str, output_dir: Optional[str] = None) -> str:
        """Checkout a branch or commit, restoring files and applying diff artifacts."""
        out = output_dir or self.repo_dir
        os.makedirs(out, exist_ok=True)

        branch_hash = self.get_branch(target)
        commit_hash = branch_hash if branch_hash is not None else target

        # Resolve and validate the commit BEFORE moving HEAD. Detaching HEAD first
        # meant a mistyped hash left HEAD pointing at a commit that does not exist,
        # after which `commit` and `status` both failed until the user manually
        # checked a branch out again.
        try:
            commit = self.store.load_commit(commit_hash)
        except (FileNotFoundError, ValueError) as e:
            raise ValueError(
                f"Cannot checkout '{target}': not a branch, and not a commit this "
                f"repository can load ({e})"
            ) from e
        tree = self.store.load_tree(commit.tree_hash)

        if branch_hash is not None:
            self._set_current_branch(target)
        else:
            # A bare commit hash detaches HEAD, exactly like `git checkout <sha>`.
            # Leaving HEAD on the branch made the next commit parent off the branch
            # tip rather than the restored state -- a silent divergence.
            self._set_detached_head(commit_hash)
        
        for filename in tree.entries:
            filepath = os.path.join(out, filename)
            self._checkout_file(commit_hash, filename, filepath)
        
        return commit_hash
    
    # ==========================================
    # GARBAGE COLLECTION
    # ==========================================

    def reachable_objects(self) -> set:
        """Every object hash reachable from any branch ref or from a detached HEAD."""
        reachable, _unreadable = self.reachable_objects_detailed()
        return reachable

    def reachable_objects_detailed(self) -> Tuple[set, List[str]]:
        """
        `(reachable, unreadable)` over every branch ref and any detached HEAD.

        `unreadable` lists objects the walk needed but could not load. This used to be
        swallowed with a bare `continue`, which silently amputated the entire subgraph
        beneath a missing or corrupt commit -- and `gc(prune_objects=True)` deletes
        exactly what this method does not return. Measured: deleting one mid-history
        commit object dropped the reachable set from 15 to 6, after which `gc --prune`
        removed 8 objects *including the full-blob anchor*, leaving HEAD permanently
        unreconstructable. One recoverable object loss became total history loss.

        `TreeEntry.base_commit` is walked as a real edge for the same reason it is in
        `net/protocol.py`: an anchor is not garbage just because nothing links to it
        through `parents`.
        """
        roots = [h for h in (self.get_branch(b) for b in self.list_branches()) if h]
        if self.is_detached():
            head = self.get_head_commit()
            if head:
                roots.append(head)

        reachable: set = set()
        unreadable: List[str] = []
        seen: set = set()
        stack = list(roots)
        while stack:
            commit_hash = stack.pop()
            if commit_hash in seen:
                continue
            seen.add(commit_hash)

            if not self.backend.exists(commit_hash):
                unreadable.append(commit_hash)
                continue
            try:
                commit = self.store.load_commit(commit_hash)
            except (ValueError, FileNotFoundError):
                unreadable.append(commit_hash)
                continue
            reachable.add(commit_hash)

            if not self.backend.exists(commit.tree_hash):
                unreadable.append(commit.tree_hash)
            else:
                try:
                    tree = self.store.load_tree(commit.tree_hash)
                except (ValueError, FileNotFoundError):
                    unreadable.append(commit.tree_hash)
                else:
                    reachable.add(commit.tree_hash)
                    for entry in tree.entries.values():
                        if self.backend.exists(entry.hash):
                            reachable.add(entry.hash)
                        else:
                            unreadable.append(entry.hash)
                        if entry.base_commit:
                            stack.append(entry.base_commit)
            stack.extend(commit.parents)
        return reachable, unreadable

    def gc(self, prune_objects: bool = False, min_age_seconds: float = 0.0) -> Dict[str, int]:
        """
        Reclaim disk left behind by crashed or superseded operations.

        `tmp/` staging files are always swept: a crash between `mkstemp` and
        `os.replace` never corrupts the store, but it does strand a full-size file
        that nothing removed. `min_age_seconds` keeps in-flight operations safe.

        `prune_objects=True` additionally deletes objects that no branch ref and no
        detached HEAD can reach -- e.g. commits orphaned by a re-anchor. It is opt-in
        because an unreferenced object is exactly what a not-yet-published commit
        looks like; run it only when no other writer is active. Both phases hold the
        repository write lock.
        """
        with RepoWriteLock(self.synapse_dir):
            tmp_removed, tmp_bytes = self.backend.gc_tmp(min_age_seconds=min_age_seconds)

            objects_removed = 0
            objects_bytes = 0
            if prune_objects:
                reachable, unreadable = self.reachable_objects_detailed()
                if unreadable:
                    # Refuse to delete anything while part of the graph is unreadable.
                    # Everything under a hole looks unreachable, so pruning here would
                    # turn one recoverable missing object into the deletion of every
                    # anchor beneath it. Repair (e.g. `synapse pull`) comes first.
                    raise ValueError(
                        f"Refusing to prune: {len(unreadable)} object(s) reachable from "
                        f"a ref could not be read, e.g. {unreadable[0][:16]}... "
                        f"Objects beneath a missing or corrupt object cannot be "
                        f"distinguished from garbage, so pruning now could delete live "
                        f"history. Restore the missing object(s) first "
                        f"(e.g. `synapse pull` from a peer), then re-run."
                    )
                for obj_hash in list(self.backend.list_objects()):
                    if obj_hash in reachable:
                        continue
                    freed = self.backend.delete_object(obj_hash)
                    if freed:
                        objects_removed += 1
                        objects_bytes += freed

            return {
                "tmp_files_removed": tmp_removed,
                "tmp_bytes_reclaimed": tmp_bytes,
                "objects_removed": objects_removed,
                "object_bytes_reclaimed": objects_bytes,
            }

    # ==========================================
    # LOG
    # ==========================================
    
    def log(self, branch_name: Optional[str] = None, max_entries: int = 50) -> List[Tuple[str, Commit]]:
        if branch_name is None:
            head = self.get_head_commit()
        else:
            head = self.get_branch(branch_name)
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
        if branch_name is None:
            head_commit = self.get_head_commit()
            label = "HEAD"
        else:
            head_commit = self.get_branch(branch_name)
            label = f"Branch '{branch_name}'"
        if not head_commit:
            raise ValueError(f"{label} does not exist or has no commits.")
        
        visited: set = set()
        # A blob is content-addressed, so verifying it twice can only ever produce the
        # same answer. `_commit_locked` carries every untouched file forward into each
        # new tree, so without this set a frozen 14 GB anchor is re-hashed once per
        # commit in the history -- measured at 11x read amplification over 11 commits
        # (738 MB hashed for 67 MB of distinct data), growing linearly with history
        # length. It also means the reported count is distinct blobs, not references.
        verified_blobs: set = set()
        stack = [head_commit]
        commit_count = 0

        while stack:
            curr_hash = stack.pop()
            if curr_hash in visited:
                continue

            commit = self.store.load_commit(curr_hash)
            tree = self.store.load_tree(commit.tree_hash)
            commit_count += 1

            for blob_name, entry in tree.entries.items():
                # A delta is only as good as the anchor it reconstructs against, and
                # `base_commit` is not covered by the parent walk by construction --
                # only by an invariant nothing enforces. Check it explicitly.
                if entry.blob_type == "syndiff" and entry.base_commit:
                    if not self.backend.exists(entry.base_commit):
                        raise ValueError(
                            f"MISSING OBJECT: blob '{blob_name}' in commit "
                            f"{curr_hash[:12]}... is a delta against anchor commit "
                            f"{entry.base_commit[:16]}..., which is not present. The "
                            f"file cannot be reconstructed."
                        )
                if entry.hash in verified_blobs:
                    continue
                # Distinguish "gone" from "corrupt": these need opposite responses
                # (re-fetch from a peer vs. investigate local storage), and
                # verify_blob_streaming collapses both into False.
                if not self.backend.exists(entry.hash):
                    raise ValueError(
                        f"MISSING OBJECT: blob '{blob_name}' "
                        f"(hash: {entry.hash[:16]}...) referenced by commit "
                        f"{curr_hash[:12]}... is not present in the object store."
                    )
                if not self.backend.verify_blob_streaming(entry.hash):
                    raise ValueError(
                        f"CORRUPTION DETECTED: Hash mismatch for blob '{blob_name}' "
                        f"(hash: {entry.hash[:16]}...) in commit {curr_hash[:12]}..."
                    )
                verified_blobs.add(entry.hash)

            visited.add(curr_hash)
            stack.extend(commit.parents)

        return True, commit_count, len(verified_blobs)
    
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
    
    #: Conflict-resolution strategies accepted by `merge()`.
    #: - "fail"   (default) raise MergeConflictError and change nothing
    #: - "ours"   keep the current branch's version of every conflicted file
    #: - "theirs" take the source branch's version of every conflicted file
    #: See documentation.md ("Merge policy") for the full policy.
    MERGE_STRATEGIES = ("fail", "ours", "theirs")

    def merge(
        self,
        source_branch: str,
        message: Optional[str] = None,
        strategy: str = "fail",
        checkout_result: bool = False
    ) -> str:
        """
        Merge `source_branch` into the current branch.

        Conflict granularity is one whole checkpoint file: two branches that changed
        the same file differently from their common ancestor conflict, and `strategy`
        decides what happens. `checkout_result` is opt-in because merging used to
        overwrite the working directory as a side effect of computing a merge commit.

        The full policy -- including why file granularity is the right unit for
        checkpoints and why identical content on two branches never conflicts -- is
        documented in documentation.md ("Merge policy").
        """
        if strategy not in self.MERGE_STRATEGIES:
            raise ValueError(
                f"Unknown merge strategy '{strategy}'. "
                f"Choose one of: {', '.join(self.MERGE_STRATEGIES)}."
            )

        current_branch = self.get_current_branch()
        if current_branch is None:
            raise ValueError(
                "Cannot merge with a detached HEAD. Create a branch here first "
                "(`synapse branch <name>`) and check it out."
            )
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
            if strategy == "fail":
                raise MergeConflictError(
                    f"Merge conflict on {len(conflicts)} file(s): {sorted(conflicts)}. "
                    f"Both branches changed these files differently from the common "
                    f"ancestor. Re-run with strategy='ours' to keep "
                    f"'{current_branch}' versions or strategy='theirs' to take "
                    f"'{source_branch}' versions.",
                    conflicts=sorted(conflicts)
                )
            if strategy == "theirs":
                for name in conflicts:
                    if name in theirs_tree.entries:
                        merged_entries[name] = theirs_tree.entries[name]
                    else:
                        merged_entries.pop(name, None)
            # strategy == "ours": merged_entries already starts from ours_tree, so the
            # conflicted names are already the current branch's versions.
        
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
        if checkout_result:
            self.checkout(current_branch)
        
        return merge_hash
