#!/usr/bin/env python3
"""
SynapseFS CLI — Git-like version control for neural network checkpoints.

Usage:
    synapse init [path]
    synapse status
    synapse commit <files...> -m <message>
    synapse checkout <branch-or-commit> [--output-dir <dir>]
    synapse branch [name] [--from <source>]
    synapse log [--branch <name>] [--max <n>]
    synapse verify [--branch <name>]
    synapse merge <source-branch> [-m <message>] [--strategy ours|theirs] [--checkout]
    synapse gc [--prune-objects] [--min-age <seconds>]
    synapse mount <branch-or-commit> <mountpoint> [--foreground] [--allow-other]
    synapse unmount <mountpoint>
    synapse serve [--host <addr>] [--port <n>] [--allow-push]
    synapse pull <url> [--branch <name>]
    synapse push <url> [--branch <name>]
"""

import os
import sys
import glob
import json
import argparse
import time
from datetime import datetime

# Ensure the parent package is importable when run directly
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from synapsefs.vcs.vcs import SynapseVCS, MergeConflictError


def _find_repo(start_dir: str = ".") -> str:
    """Walk up the directory tree to find the .synapsefs directory."""
    current = os.path.abspath(start_dir)
    while True:
        if os.path.isdir(os.path.join(current, SynapseVCS.SYNAPSE_DIR)):
            return current
        parent = os.path.dirname(current)
        if parent == current:
            break
        current = parent
    print("Error: Not a SynapseFS repository (or any parent directory).", file=sys.stderr)
    sys.exit(1)


def _format_time(ts: float) -> str:
    return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")


def _format_bytes(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024 or unit == "TB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{n} B"
        n /= 1024.0
    return f"{n} B"


def _head_label(vcs: SynapseVCS) -> str:
    """'main' when on a branch, 'detached HEAD at <sha>' otherwise."""
    branch = vcs.get_current_branch()
    if branch is not None:
        return branch
    head = vcs.get_head_commit()
    return f"detached HEAD at {head[:12]}" if head else "detached HEAD (no commit)"


# ==========================================
# SUBCOMMANDS
# ==========================================

def cmd_init(args):
    """Initialize a new SynapseFS repository."""
    path = os.path.abspath(args.path or ".")
    SynapseVCS.init(path)
    print(f"Initialized empty SynapseFS repository in {os.path.join(path, SynapseVCS.SYNAPSE_DIR)}/")


def cmd_status(args):
    """Show the current branch, HEAD commit, and tracked files."""
    repo_dir = _find_repo()
    vcs = SynapseVCS(repo_dir)

    print(f"Repository: {repo_dir}")
    print(f"On:         {_head_label(vcs)}")

    head = vcs.get_head_commit()
    if head is None:
        print("No commits yet.")
        return

    commit = vcs.store.load_commit(head)
    tree = vcs.store.load_tree(commit.tree_hash)
    print(f"HEAD:       {head[:12]} — {commit.message}")
    print(f"Tracked:    {len(tree.entries)} file(s)")
    for name, entry in sorted(tree.entries.items()):
        detail = entry.blob_type
        if entry.blob_type == "syndiff" and entry.base_commit:
            detail += f" (anchor {entry.base_commit[:8]})"
        print(f"  {name}\t{detail}")


def cmd_commit(args):
    """Create a new commit from the given checkpoint files."""
    repo_dir = _find_repo()
    vcs = SynapseVCS(repo_dir)

    # Expand globs
    files = []
    for pattern in args.files:
        expanded = glob.glob(pattern)
        if not expanded:
            print(f"Warning: No files match '{pattern}'", file=sys.stderr)
        files.extend(expanded)

    if not files:
        print("Error: No files to commit.", file=sys.stderr)
        sys.exit(1)

    commit_hash = vcs.commit(files, args.message)
    print(f"[{_head_label(vcs)} {commit_hash[:12]}] {args.message}")
    print(f"  {len(files)} file(s) committed")


def cmd_checkout(args):
    """Checkout a branch or commit, restoring its files to disk."""
    repo_dir = _find_repo()
    vcs = SynapseVCS(repo_dir)

    output_dir = args.output_dir or repo_dir
    try:
        commit_hash = vcs.checkout(args.target, output_dir=output_dir)
    except (ValueError, FileNotFoundError) as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    # Determine if we switched branches
    branch_hash = vcs.get_branch(args.target)
    if branch_hash is not None:
        print(f"Switched to branch '{args.target}'")
    else:
        print("Note: checking out a commit detaches HEAD. Commits made here belong to "
              "no branch until you run 'synapse branch <name>'.")

    commit = vcs.store.load_commit(commit_hash)
    tree = vcs.store.load_tree(commit.tree_hash)
    # `Tree` exposes `.entries`; the old `.blobs` attribute never existed, so every
    # checkout exited 1 with an AttributeError *after* restoring the files.
    print(f"HEAD is now at {commit_hash[:12]} — {len(tree.entries)} file(s) restored to {output_dir}")


def cmd_branch(args):
    """Create or list branches."""
    repo_dir = _find_repo()
    vcs = SynapseVCS(repo_dir)

    if args.name:
        # Create a new branch
        vcs.create_branch(args.name, source_branch=args.source)
        source = args.source or _head_label(vcs)
        print(f"Branch '{args.name}' created from '{source}'")
    else:
        # List branches
        current = vcs.get_current_branch()
        branches = vcs.list_branches()
        if not branches:
            print("No branches yet. Run 'synapse commit' to create the first commit.")
            return
        if current is None:
            print(f"* ({_head_label(vcs)})")
        for b in branches:
            marker = "* " if b == current else "  "
            commit_hash = vcs.get_branch(b) or "---"
            print(f"{marker}{b}\t{commit_hash[:12]}")


def cmd_log(args):
    """Display commit history."""
    repo_dir = _find_repo()
    vcs = SynapseVCS(repo_dir)

    entries = vcs.log(branch_name=args.branch, max_entries=args.max)

    if not entries:
        print("No commits found.")
        return

    for commit_hash, commit in entries:
        parent_info = ""
        if len(commit.parents) > 1:
            short_parents = " ".join(p[:8] for p in commit.parents)
            parent_info = f"\nMerge: {short_parents}"

        print(f"\033[33mcommit {commit_hash}\033[0m{parent_info}")
        print(f"Date:   {_format_time(commit.timestamp)}")
        print(f"\n    {commit.message}\n")


def cmd_verify(args):
    """Cryptographically verify repository lineage."""
    repo_dir = _find_repo()
    vcs = SynapseVCS(repo_dir)

    label = args.branch or _head_label(vcs)
    print(f"Verifying lineage for '{label}'...")

    start = time.time()
    try:
        ok, num_commits, num_blobs = vcs.verify(branch_name=args.branch)
        elapsed = time.time() - start
        print("\033[32m✓ Verification passed\033[0m")
        print(f"  Commits verified: {num_commits}")
        print(f"  Blobs verified:   {num_blobs}")
        print(f"  Time:             {elapsed:.2f}s")
    # A *missing* tree or commit object surfaces as FileNotFoundError from
    # storage.read(), not ValueError, so it used to bypass this handler entirely and
    # dump a raw traceback -- the one failure mode `verify` could not report cleanly.
    except (ValueError, FileNotFoundError) as e:
        elapsed = time.time() - start
        print(f"\033[31m✗ Verification FAILED ({elapsed:.2f}s)\033[0m")
        print(f"  {e}", file=sys.stderr)
        sys.exit(1)


def cmd_merge(args):
    """Merge a source branch into the current branch."""
    repo_dir = _find_repo()
    vcs = SynapseVCS(repo_dir)

    current = vcs.get_current_branch()
    current_hash = vcs.get_branch(current) if current else None
    source_hash = vcs.get_branch(args.source_branch)

    if source_hash is None:
        print(f"Error: Branch '{args.source_branch}' does not exist.", file=sys.stderr)
        sys.exit(1)

    try:
        result_hash = vcs.merge(
            args.source_branch,
            message=args.message,
            strategy=args.strategy,
            checkout_result=args.checkout,
        )

        if result_hash == current_hash:
            print("Already up to date.")
        elif result_hash == source_hash:
            print(f"Fast-forward merge: {current} → {result_hash[:12]}")
        else:
            print("Merge made by the 'three-way' strategy.")
            print(f"  Merge commit: {result_hash[:12]}")
        if not args.checkout:
            print("  Working directory left untouched; pass --checkout to materialise it.")
    except MergeConflictError as e:
        print(f"Error: {e}", file=sys.stderr)
        print("  See documentation.md ('Merge policy') for the resolution policy.", file=sys.stderr)
        sys.exit(1)
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


def cmd_gc(args):
    """Reclaim staging files and, optionally, unreachable objects."""
    repo_dir = _find_repo()
    vcs = SynapseVCS(repo_dir)

    stats = vcs.gc(prune_objects=args.prune_objects, min_age_seconds=args.min_age)
    print(f"Removed {stats['tmp_files_removed']} staging file(s) "
          f"({_format_bytes(stats['tmp_bytes_reclaimed'])} reclaimed)")
    if args.prune_objects:
        print(f"Pruned  {stats['objects_removed']} unreachable object(s) "
              f"({_format_bytes(stats['object_bytes_reclaimed'])} reclaimed)")
    else:
        print("Unreachable objects left in place; pass --prune-objects to remove them.")


def cmd_mount(args):
    """Mount a commit or branch as a read-only virtual filesystem."""
    from synapsefs.mount.fuse_mount import mount_synapsefs, _FUSE_AVAILABLE

    repo_dir = _find_repo()
    if not _FUSE_AVAILABLE:
        print("Error: FUSE is unavailable. Install fusepy (`pip install fusepy`) and "
              "libfuse (`apt-get install fuse3 libfuse2`).", file=sys.stderr)
        sys.exit(1)

    mount_point = os.path.abspath(args.mountpoint)
    print(f"Mounting '{args.target}' at {mount_point} "
          f"({'foreground' if args.foreground else 'background daemon'})")
    if not args.foreground:
        print(f"Unmount with: synapse unmount {mount_point}")
    try:
        mount_synapsefs(repo_dir, args.target, mount_point,
                        foreground=args.foreground, allow_other=args.allow_other)
    except RuntimeError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


def cmd_unmount(args):
    """Unmount a SynapseFS mount point."""
    from synapsefs.mount.fuse_mount import unmount_synapsefs, is_mounted

    mount_point = os.path.abspath(args.mountpoint)
    if not is_mounted(mount_point):
        print(f"{mount_point} is not mounted.")
        return
    try:
        if unmount_synapsefs(mount_point):
            print(f"Unmounted {mount_point}")
        else:
            print(f"Error: {mount_point} is still mounted.", file=sys.stderr)
            sys.exit(1)
    except RuntimeError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


def cmd_serve(args):
    """Serve this repository to peers over HTTP."""
    from synapsefs.net.sync import SynapsePeerServer

    repo_dir = _find_repo()
    server = SynapsePeerServer((args.host, args.port), repo_dir, allow_push=args.allow_push)
    host, port = server.server_address[0], server.server_port
    mode = "read/write" if args.allow_push else "read-only"
    print(f"Serving {repo_dir} on http://{host}:{port} ({mode})")
    print(f"  Peers pull with: synapse pull http://{host}:{port} --branch <name>")
    if args.allow_push:
        print(f"  Peers push with: synapse push http://{host}:{port} --branch <name>")
    print("Press Ctrl-C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")
    finally:
        server.shutdown()
        server.server_close()


def _peer_error(e) -> str:
    """Render a transport/HTTP failure as one readable line."""
    import urllib.error
    if isinstance(e, urllib.error.HTTPError):
        detail = ""
        try:
            body = json.loads(e.read().decode("utf-8"))
            detail = f" — {body.get('error', '')}".rstrip(" —")
        except Exception:
            pass
        return f"peer rejected the request (HTTP {e.code}){detail}"
    if isinstance(e, urllib.error.URLError):
        return f"could not reach peer: {e.reason}"
    return str(e)


def cmd_pull(args):
    """Fetch a branch from a remote peer."""
    import urllib.error
    from synapsefs.net.sync import SynapseSyncClient

    repo_dir = _find_repo()
    client = SynapseSyncClient(repo_dir)
    try:
        result = client.fetch(args.url, branch=args.branch, force=args.force)
    # Only ValueError was caught, so an HTTP/transport failure (a 404 for an object the
    # peer advertised, an unreachable host) printed a traceback instead of an error.
    except (ValueError, urllib.error.URLError, OSError) as e:
        print(f"Error: {_peer_error(e)}", file=sys.stderr)
        sys.exit(1)
    print(f"Pulled '{args.branch}' from {args.url}")
    print(f"  Remote head:          {result['remote_head'][:12]}")
    print(f"  Objects reachable:    {result['total_objects']}")
    print(f"  Objects transferred:  {result['transferred_objects']} "
          f"({_format_bytes(result['transferred_bytes'])})")
    if result.get("forced"):
        print("  Note: local branch was force-updated; previous local commits are "
              "now unreferenced.")


def cmd_push(args):
    """Upload a branch to a remote peer."""
    import urllib.error
    from synapsefs.net.sync import SynapseSyncClient

    repo_dir = _find_repo()
    client = SynapseSyncClient(repo_dir)
    try:
        result = client.push(args.url, branch=args.branch)
    # A non-fast-forward rejection is a 409 HTTPError and a read-only peer can drop the
    # connection outright; neither is a ValueError, so both used to escape as a raw
    # traceback rather than a one-line explanation of what the peer said.
    except (ValueError, urllib.error.URLError, OSError) as e:
        print(f"Error: {_peer_error(e)}", file=sys.stderr)
        sys.exit(1)
    print(f"Pushed '{args.branch}' to {args.url}")
    print(f"  Local head:           {result['local_head'][:12]}")
    print(f"  Objects transferred:  {result['transferred_objects']} "
          f"({_format_bytes(result['transferred_bytes'])})")


# ==========================================
# MAIN ENTRY POINT
# ==========================================

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="synapse",
        description="SynapseFS — Version control for neural network checkpoints."
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # init
    p_init = subparsers.add_parser("init", help="Initialize a new SynapseFS repository")
    p_init.add_argument("path", nargs="?", default=".", help="Path to initialize (default: current directory)")

    # status
    subparsers.add_parser("status", help="Show the current branch, HEAD, and tracked files")

    # commit
    p_commit = subparsers.add_parser("commit", help="Create a new commit from checkpoint files")
    p_commit.add_argument("files", nargs="+", help="Checkpoint files to commit (supports globs)")
    p_commit.add_argument("-m", "--message", required=True, help="Commit message")

    # checkout
    p_checkout = subparsers.add_parser("checkout", help="Checkout a branch or commit")
    p_checkout.add_argument("target", help="Branch name or commit hash")
    p_checkout.add_argument("--output-dir", help="Directory to restore files to (default: repo root)")

    # branch
    p_branch = subparsers.add_parser("branch", help="Create or list branches")
    p_branch.add_argument("name", nargs="?", help="New branch name (omit to list all branches)")
    p_branch.add_argument("--from", dest="source", help="Source branch to fork from")

    # log
    p_log = subparsers.add_parser("log", help="Display commit history")
    p_log.add_argument("--branch", help="Branch to show (default: current HEAD)")
    p_log.add_argument("--max", type=int, default=50, help="Maximum number of entries")

    # verify
    p_verify = subparsers.add_parser("verify", help="Cryptographically verify repository lineage")
    p_verify.add_argument("--branch", help="Branch to verify (default: current HEAD)")

    # merge
    p_merge = subparsers.add_parser("merge", help="Merge a branch into the current branch")
    p_merge.add_argument("source_branch", help="Branch to merge from")
    p_merge.add_argument("-m", "--message", help="Custom merge commit message")
    p_merge.add_argument("--strategy", choices=SynapseVCS.MERGE_STRATEGIES, default="fail",
                         help="Conflict resolution: fail (default), ours, or theirs")
    p_merge.add_argument("--checkout", action="store_true",
                         help="Also restore the merged tree to the working directory")

    # gc
    p_gc = subparsers.add_parser("gc", help="Reclaim staging files and unreachable objects")
    p_gc.add_argument("--prune-objects", action="store_true",
                      help="Also delete objects unreachable from any ref")
    p_gc.add_argument("--min-age", type=float, default=0.0,
                      help="Only remove staging files older than this many seconds")

    # mount
    p_mount = subparsers.add_parser("mount", help="Mount a commit as a virtual filesystem")
    p_mount.add_argument("target", help="Branch name or commit hash to expose")
    p_mount.add_argument("mountpoint", help="Directory to mount at (created if absent)")
    p_mount.add_argument("--foreground", action="store_true",
                         help="Stay in the foreground instead of daemonising")
    p_mount.add_argument("--allow-other", action="store_true",
                         help="Let other users access the mount (needs user_allow_other in /etc/fuse.conf)")

    # unmount
    p_unmount = subparsers.add_parser("unmount", help="Unmount a SynapseFS mount point")
    p_unmount.add_argument("mountpoint", help="Mount point to release")

    # serve
    p_serve = subparsers.add_parser("serve", help="Serve this repository to peers over HTTP")
    p_serve.add_argument("--host", default="127.0.0.1",
                         help="Address to bind (default: 127.0.0.1; use 0.0.0.0 for all interfaces)")
    p_serve.add_argument("--port", type=int, default=9418,
                         help="Port to bind (default: 9418; 0 picks a free port)")
    p_serve.add_argument("--allow-push", action="store_true",
                         help="Accept pushes as well as pulls (off by default)")

    # pull
    p_pull = subparsers.add_parser("pull", help="Fetch a branch from a remote peer")
    p_pull.add_argument("url", help="Peer URL, e.g. http://host:9418")
    p_pull.add_argument("--branch", default="main", help="Branch to fetch (default: main)")
    p_pull.add_argument("--force", action="store_true",
                        help="Adopt the peer's branch even if it would discard local "
                             "commits (non-fast-forward)")

    # push
    p_push = subparsers.add_parser("push", help="Upload a branch to a remote peer")
    p_push.add_argument("url", help="Peer URL, e.g. http://host:9418")
    p_push.add_argument("--branch", default="main", help="Branch to push (default: main)")

    return parser


COMMANDS = {
    "init": cmd_init,
    "status": cmd_status,
    "commit": cmd_commit,
    "checkout": cmd_checkout,
    "branch": cmd_branch,
    "log": cmd_log,
    "verify": cmd_verify,
    "merge": cmd_merge,
    "gc": cmd_gc,
    "mount": cmd_mount,
    "unmount": cmd_unmount,
    "serve": cmd_serve,
    "pull": cmd_pull,
    "push": cmd_push,
}


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command is None:
        parser.print_help()
        sys.exit(1)

    COMMANDS[args.command](args)


if __name__ == "__main__":
    main()
