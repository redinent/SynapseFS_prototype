import os
import pytest
import tempfile
import torch
from synapsefs.vcs.vcs import SynapseVCS
from synapsefs.io.safetensors_stream import file_sha256

def test_vcs_init_and_commit():
    with tempfile.TemporaryDirectory() as tmpdir:
        repo_dir = os.path.join(tmpdir, "repo")
        os.makedirs(repo_dir)
        
        vcs = SynapseVCS.init(repo_dir)
        assert vcs.get_current_branch() == "main"
        
        file1 = os.path.join(repo_dir, "weights1.bin")
        with open(file1, "wb") as f:
            f.write(b"checkpoint version 1")
            
        commit1 = vcs.commit([file1], "Initial commit")
        assert commit1 is not None
        assert vcs.get_head_commit() == commit1
        
        # Verify status
        status = vcs.status()
        assert status["branch"] == "main"
        assert status["head"] == commit1

def test_vcs_branch_and_checkout():
    with tempfile.TemporaryDirectory() as tmpdir:
        repo_dir = os.path.join(tmpdir, "repo")
        os.makedirs(repo_dir)
        vcs = SynapseVCS.init(repo_dir)
        
        file1 = os.path.join(repo_dir, "model.bin")
        with open(file1, "wb") as f:
            f.write(b"model v1")
        c1 = vcs.commit([file1], "c1")
        
        # Create branch experiment
        vcs.branch("experiment")
        vcs.checkout("experiment")
        assert vcs.get_current_branch() == "experiment"
        
        # Commit on experiment
        with open(file1, "wb") as f:
            f.write(b"model v2 experimental")
        c2 = vcs.commit([file1], "c2 experiment")
        
        # Checkout main
        vcs.checkout("main")
        with open(file1, "rb") as f:
            assert f.read() == b"model v1"
            
        # Checkout experiment
        vcs.checkout("experiment")
        with open(file1, "rb") as f:
            assert f.read() == b"model v2 experimental"

def test_vcs_three_way_merge_and_conflict():
    with tempfile.TemporaryDirectory() as tmpdir:
        repo_dir = os.path.join(tmpdir, "repo")
        os.makedirs(repo_dir)
        vcs = SynapseVCS.init(repo_dir)
        
        # Base commit with layer_a.bin and layer_b.bin
        f_a = os.path.join(repo_dir, "layer_a.bin")
        f_b = os.path.join(repo_dir, "layer_b.bin")
        with open(f_a, "wb") as f: f.write(b"base A")
        with open(f_b, "wb") as f: f.write(b"base B")
        vcs.commit([f_a, f_b], "base commit")
        
        # Branch 1: modifies layer_a
        vcs.branch("feature_a")
        vcs.checkout("feature_a")
        with open(f_a, "wb") as f: f.write(b"modified A")
        vcs.commit([f_a, f_b], "mod A")
        
        # Branch 2: modifies layer_b
        vcs.checkout("main")
        vcs.branch("feature_b")
        vcs.checkout("feature_b")
        with open(f_b, "wb") as f: f.write(b"modified B")
        vcs.commit([f_a, f_b], "mod B")
        
        # 3-way merge feature_a into feature_b
        merge_commit = vcs.merge("feature_a", "merge feature_a into feature_b")
        assert merge_commit is not None

        # merge() no longer touches the working directory as a side effect; the
        # merged tree only reaches disk when the caller asks for it.
        merged_tree = vcs.store.load_tree(vcs.store.load_commit(merge_commit).tree_hash)
        assert set(merged_tree.entries) == {"layer_a.bin", "layer_b.bin"}

        vcs.checkout("feature_b")

        # Verify both files have their branch changes reconciled
        with open(f_a, "rb") as f: assert f.read() == b"modified A"
        with open(f_b, "rb") as f: assert f.read() == b"modified B"
        
        # Test conflict: both modify layer_a differently
        vcs.checkout("main")
        vcs.branch("conflict_branch")
        vcs.checkout("conflict_branch")
        with open(f_a, "wb") as f: f.write(b"conflicting A modification")
        vcs.commit([f_a, f_b], "conflict A")
        
        with pytest.raises(ValueError, match="Merge conflict"):
            vcs.merge("feature_a")
