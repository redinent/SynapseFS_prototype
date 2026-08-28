#!/usr/bin/env python3
"""
SynapseFS CLI — Git-like version control for neural network checkpoints.

Usage:
    synapse init [path]
    synapse commit <files...> -m <message>
    synapse checkout <branch-or-commit> [--output-dir <dir>]
    synapse branch [name] [--from <source>]
    synapse log [--branch <name>] [--max <n>]
    synapse verify [--branch <name>]
    synapse merge <source-branch> [-m <message>]
"""

import os
import sys
import glob
import argparse
import time
from datetime import datetime

# Ensure the parent package is importable when run directly
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from synapsefs.vcs.vcs import SynapseVCS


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


# ==========================================
# SUBCOMMANDS
# ==========================================

def cmd_init(args):
    """Initialize a new SynapseFS repository."""
    path = os.path.abspath(args.path or ".")
    vcs = SynapseVCS.init(path)
    print(f"Initialized empty SynapseFS repository in {os.path.join(path, SynapseVCS.SYNAPSE_DIR)}/")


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
    branch = vcs.get_current_branch()
    print(f"[{branch} {commit_hash[:12]}] {args.message}")
    print(f"  {len(files)} file(s) committed")


def cmd_checkout(args):
    """Checkout a branch or commit, restoring its files to disk."""
    repo_dir = _find_repo()
    vcs = SynapseVCS(repo_dir)
    
    output_dir = args.output_dir or repo_dir
    commit_hash = vcs.checkout(args.target, output_dir=output_dir)
    
    # Determine if we switched branches
    branch_hash = vcs.get_branch(args.target)
    if branch_hash is not None:
        print(f"Switched to branch '{args.target}'")
    
    commit = vcs.store.load_commit(commit_hash)
    tree = vcs.store.load_tree(commit.tree_hash)
    print(f"HEAD is now at {commit_hash[:12]} — {len(tree.blobs)} file(s) restored to {output_dir}")


def cmd_branch(args):
    """Create or list branches."""
    repo_dir = _find_repo()
    vcs = SynapseVCS(repo_dir)
    
    if args.name:
        # Create a new branch
        vcs.create_branch(args.name, source_branch=args.source)
        source = args.source or vcs.get_current_branch()
        print(f"Branch '{args.name}' created from '{source}'")
    else:
        # List branches
        current = vcs.get_current_branch()
        branches = vcs.list_branches()
        if not branches:
            print("No branches yet. Run 'synapse commit' to create the first commit.")
            return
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
    
    branch = args.branch or vcs.get_current_branch()
    print(f"Verifying lineage for branch '{branch}'...")
    
    start = time.time()
    try:
        ok, num_commits, num_blobs = vcs.verify(branch_name=branch)
        elapsed = time.time() - start
        print(f"\033[32m✓ Verification passed\033[0m")
        print(f"  Commits verified: {num_commits}")
        print(f"  Blobs verified:   {num_blobs}")
        print(f"  Time:             {elapsed:.2f}s")
    except ValueError as e:
        elapsed = time.time() - start
        print(f"\033[31m✗ Verification FAILED ({elapsed:.2f}s)\033[0m")
        print(f"  {e}", file=sys.stderr)
        sys.exit(1)


def cmd_merge(args):
    """Merge a source branch into the current branch."""
    repo_dir = _find_repo()
    vcs = SynapseVCS(repo_dir)
    
    current = vcs.get_current_branch()
    current_hash = vcs.get_branch(current)
    source_hash = vcs.get_branch(args.source_branch)
    
    if source_hash is None:
        print(f"Error: Branch '{args.source_branch}' does not exist.", file=sys.stderr)
        sys.exit(1)
    
    try:
        result_hash = vcs.merge(args.source_branch, message=args.message)
        
        if result_hash == current_hash:
            print("Already up to date.")
        elif result_hash == source_hash:
            print(f"Fast-forward merge: {current} → {result_hash[:12]}")
        else:
            print(f"Merge made by the 'three-way' strategy.")
            print(f"  Merge commit: {result_hash[:12]}")
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


# ==========================================
# MAIN ENTRY POINT
# ==========================================

def main():
    parser = argparse.ArgumentParser(
        prog="synapse",
        description="SynapseFS — Version control for neural network checkpoints."
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    # init
    p_init = subparsers.add_parser("init", help="Initialize a new SynapseFS repository")
    p_init.add_argument("path", nargs="?", default=".", help="Path to initialize (default: current directory)")
    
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
    p_log.add_argument("--branch", help="Branch to show (default: current branch)")
    p_log.add_argument("--max", type=int, default=50, help="Maximum number of entries")
    
    # verify
    p_verify = subparsers.add_parser("verify", help="Cryptographically verify repository lineage")
    p_verify.add_argument("--branch", help="Branch to verify (default: current branch)")
    
    # merge
    p_merge = subparsers.add_parser("merge", help="Merge a branch into the current branch")
    p_merge.add_argument("source_branch", help="Branch to merge from")
    p_merge.add_argument("-m", "--message", help="Custom merge commit message")
    
    args = parser.parse_args()
    
    if args.command is None:
        parser.print_help()
        sys.exit(1)
    
    commands = {
        "init": cmd_init,
        "commit": cmd_commit,
        "checkout": cmd_checkout,
        "branch": cmd_branch,
        "log": cmd_log,
        "verify": cmd_verify,
        "merge": cmd_merge,
    }
    
    commands[args.command](args)


if __name__ == "__main__":
    main()
