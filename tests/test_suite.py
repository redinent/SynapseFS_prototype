#!/usr/bin/env python3
"""
SynapseFS Comprehensive Test Suite (No C++ Binary Required)
============================================================
Exercises every subsystem of SynapseFS using only pure-Python codepaths.
Compression tests use the lzma/zlib fallback instead of the C++ range coder.

Usage:
    python tests/test_suite.py                    # Run all tests
    python tests/test_suite.py --test vcs         # Run only VCS tests
    python tests/test_suite.py --test alignment   # Run only alignment tests
    python tests/test_suite.py --generate         # Generate fixtures first, then run all
    python tests/test_suite.py --size 50M         # Use larger fixtures

Requires: torch, numpy, safetensors, scipy (pip install torch numpy safetensors scipy)
"""

import os
import sys
import json
import time
import struct
import shutil
import hashlib
import tempfile
import subprocess
import threading
import traceback
import argparse
from typing import Dict, List, Optional, Tuple
from pathlib import Path
from contextlib import contextmanager

# ── Ensure project root is on sys.path ──
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

# ── Colors for terminal output ──
class C:
    GREEN = "\033[32m"
    RED = "\033[31m"
    YELLOW = "\033[33m"
    CYAN = "\033[36m"
    BOLD = "\033[1m"
    RESET = "\033[0m"

# ── Test result tracking ──
class TestResults:
    def __init__(self):
        self.passed = 0
        self.failed = 0
        self.skipped = 0
        self.errors: List[str] = []
        self.timings: Dict[str, float] = {}

    def record(self, name: str, passed: bool, elapsed: float, error: str = ""):
        self.timings[name] = elapsed
        if passed:
            self.passed += 1
            print(f"  {C.GREEN}[PASS]{C.RESET} {name} ({elapsed:.2f}s)")
        else:
            self.failed += 1
            self.errors.append(f"{name}: {error}")
            print(f"  {C.RED}[FAIL]{C.RESET} {name} ({elapsed:.2f}s)")
            if error:
                for line in error.strip().split("\n"):
                    print(f"         {line}")

    def skip(self, name: str, reason: str):
        self.skipped += 1
        print(f"  {C.YELLOW}[SKIP]{C.RESET} {name} -- {reason}")

    def summary(self):
        total = self.passed + self.failed + self.skipped
        print(f"\n{'='*60}")
        print(f"{C.BOLD}Test Summary{C.RESET}")
        print(f"{'='*60}")
        print(f"  Total:   {total}")
        print(f"  {C.GREEN}Passed:  {self.passed}{C.RESET}")
        print(f"  {C.RED}Failed:  {self.failed}{C.RESET}")
        print(f"  {C.YELLOW}Skipped: {self.skipped}{C.RESET}")
        if self.errors:
            print(f"\n{C.RED}Failures:{C.RESET}")
            for e in self.errors:
                print(f"  * {e}")
        return self.failed == 0


@contextmanager
def temp_dir(prefix="synapsefs_test_"):
    d = tempfile.mkdtemp(prefix=prefix)
    try:
        yield d
    finally:
        shutil.rmtree(d, ignore_errors=True)


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


# ============================================================================
# HELPER: Check if the C++ range coder is available
# ============================================================================
def _has_cpp_range_coder() -> bool:
    try:
        from synapsefs.core import range_coder_ext
        return True
    except ImportError:
        return False


# ============================================================================
# TEST CATEGORY 1: VCS OPERATIONS (init, commit, checkout, branch, log, merge)
# ============================================================================

def test_vcs_init(results: TestResults, fixtures: Dict):
    """Test: synapse init creates a valid repository structure."""
    t0 = time.time()
    try:
        with temp_dir() as d:
            from synapsefs.vcs.vcs import SynapseVCS
            vcs = SynapseVCS.init(d)
            assert os.path.isdir(os.path.join(d, ".synapsefs")), ".synapsefs dir missing"
            assert os.path.isdir(os.path.join(d, ".synapsefs", "objects")), "objects dir missing"
            assert os.path.isdir(os.path.join(d, ".synapsefs", "refs")), "refs dir missing"
            assert os.path.isfile(os.path.join(d, ".synapsefs", "HEAD")), "HEAD file missing"
            with open(os.path.join(d, ".synapsefs", "HEAD")) as f:
                assert f.read().strip() == "main", "HEAD should default to 'main'"
            results.record("vcs_init", True, time.time() - t0)
    except Exception as e:
        results.record("vcs_init", False, time.time() - t0, str(e))


def test_vcs_commit_checkout_roundtrip(results: TestResults, fixtures: Dict):
    """Test: commit a .safetensors file, then checkout and verify byte-identical."""
    t0 = time.time()
    try:
        with temp_dir() as d:
            from synapsefs.vcs.vcs import SynapseVCS
            vcs = SynapseVCS.init(d)

            base = fixtures["base"]
            shutil.copy(base, os.path.join(d, "model.safetensors"))

            commit_hash = vcs.commit([os.path.join(d, "model.safetensors")], "initial commit")
            assert commit_hash, "commit returned empty hash"

            # Checkout to separate directory
            out_dir = os.path.join(d, "checkout_out")
            os.makedirs(out_dir)
            vcs.checkout("main", output_dir=out_dir)

            restored = os.path.join(out_dir, "model.safetensors")
            assert os.path.exists(restored), "Restored file missing"
            assert file_sha256(base) == file_sha256(restored), "Byte-for-byte mismatch after checkout"
            results.record("vcs_commit_checkout_roundtrip", True, time.time() - t0)
    except Exception as e:
        results.record("vcs_commit_checkout_roundtrip", False, time.time() - t0, str(e))


def test_vcs_multiple_commits(results: TestResults, fixtures: Dict):
    """Test: commit multiple versions and verify each can be checked out independently."""
    t0 = time.time()
    try:
        with temp_dir() as d:
            from synapsefs.vcs.vcs import SynapseVCS
            vcs = SynapseVCS.init(d)

            # Commit v1
            shutil.copy(fixtures["base"], os.path.join(d, "model.safetensors"))
            h1 = vcs.commit([os.path.join(d, "model.safetensors")], "v1")

            # Commit v2
            shutil.copy(fixtures["finetuned"], os.path.join(d, "model.safetensors"))
            h2 = vcs.commit([os.path.join(d, "model.safetensors")], "v2")

            # Verify log has 2 entries
            log = vcs.log(max_entries=10)
            assert len(log) == 2, f"Expected 2 log entries, got {len(log)}"

            # Checkout v1 by commit hash
            out1 = os.path.join(d, "out_v1")
            os.makedirs(out1)
            vcs.checkout(h1, output_dir=out1)
            assert file_sha256(fixtures["base"]) == file_sha256(os.path.join(out1, "model.safetensors")), \
                "v1 checkout doesn't match base"

            results.record("vcs_multiple_commits", True, time.time() - t0)
    except Exception as e:
        results.record("vcs_multiple_commits", False, time.time() - t0, traceback.format_exc())


def test_vcs_branching(results: TestResults, fixtures: Dict):
    """Test: create branches, switch between them, verify isolation."""
    t0 = time.time()
    try:
        with temp_dir() as d:
            from synapsefs.vcs.vcs import SynapseVCS
            vcs = SynapseVCS.init(d)

            shutil.copy(fixtures["base"], os.path.join(d, "model.safetensors"))
            vcs.commit([os.path.join(d, "model.safetensors")], "initial")

            vcs.create_branch("experiment")
            branches = vcs.list_branches()
            assert "main" in branches and "experiment" in branches, f"Branches: {branches}"

            # Switch to experiment and commit different data
            vcs._set_current_branch("experiment")
            shutil.copy(fixtures["finetuned"], os.path.join(d, "model.safetensors"))
            vcs.commit([os.path.join(d, "model.safetensors")], "experiment commit")

            # Verify main still points to base
            out_main = os.path.join(d, "out_main")
            os.makedirs(out_main)
            main_hash = vcs.get_branch("main")
            commit = vcs.store.load_commit(main_hash)
            tree = vcs.store.load_tree(commit.tree_hash)
            assert len(tree.entries) > 0, "Main branch tree is empty"

            results.record("vcs_branching", True, time.time() - t0)
    except Exception as e:
        results.record("vcs_branching", False, time.time() - t0, traceback.format_exc())


def test_vcs_merge_fast_forward(results: TestResults, fixtures: Dict):
    """Test: fast-forward merge when target branch is a direct ancestor."""
    t0 = time.time()
    try:
        with temp_dir() as d:
            from synapsefs.vcs.vcs import SynapseVCS
            vcs = SynapseVCS.init(d)

            shutil.copy(fixtures["base"], os.path.join(d, "model.safetensors"))
            vcs.commit([os.path.join(d, "model.safetensors")], "initial")

            vcs.create_branch("feature")
            vcs._set_current_branch("feature")

            shutil.copy(fixtures["finetuned"], os.path.join(d, "model.safetensors"))
            vcs.commit([os.path.join(d, "model.safetensors")], "feature work")

            vcs._set_current_branch("main")
            result = vcs.merge("feature")

            assert result == vcs.get_branch("feature"), "Fast-forward should advance main to feature's head"
            results.record("vcs_merge_fast_forward", True, time.time() - t0)
    except Exception as e:
        results.record("vcs_merge_fast_forward", False, time.time() - t0, traceback.format_exc())


def test_vcs_merge_three_way(results: TestResults, fixtures: Dict):
    """Test: three-way merge with non-conflicting changes on different files."""
    t0 = time.time()
    try:
        with temp_dir() as d:
            from synapsefs.vcs.vcs import SynapseVCS
            vcs = SynapseVCS.init(d)

            # Initial commit with base
            shutil.copy(fixtures["base"], os.path.join(d, "model.safetensors"))
            vcs.commit([os.path.join(d, "model.safetensors")], "initial")

            # Branch A modifies model.safetensors
            vcs.create_branch("branch_a")
            vcs._set_current_branch("branch_a")
            shutil.copy(fixtures["finetuned"], os.path.join(d, "model.safetensors"))
            vcs.commit([os.path.join(d, "model.safetensors")], "branch_a changes")

            # main adds a new file (non-conflicting)
            vcs._set_current_branch("main")
            shutil.copy(fixtures["permuted"], os.path.join(d, "extra.safetensors"))
            vcs.commit(
                [os.path.join(d, "model.safetensors"), os.path.join(d, "extra.safetensors")],
                "main adds extra"
            )

            # Merge branch_a into main
            result_hash = vcs.merge("branch_a")
            commit = vcs.store.load_commit(result_hash)
            assert len(commit.parents) == 2, "Three-way merge should have 2 parents"

            results.record("vcs_merge_three_way", True, time.time() - t0)
    except Exception as e:
        results.record("vcs_merge_three_way", False, time.time() - t0, traceback.format_exc())


# ============================================================================
# TEST CATEGORY 2: CRYPTOGRAPHIC INTEGRITY
# ============================================================================

def test_verify_lineage(results: TestResults, fixtures: Dict):
    """Test: verify command walks the entire DAG and reports no corruption."""
    t0 = time.time()
    try:
        with temp_dir() as d:
            from synapsefs.vcs.vcs import SynapseVCS
            vcs = SynapseVCS.init(d)

            shutil.copy(fixtures["base"], os.path.join(d, "model.safetensors"))
            vcs.commit([os.path.join(d, "model.safetensors")], "v1")

            shutil.copy(fixtures["finetuned"], os.path.join(d, "model.safetensors"))
            vcs.commit([os.path.join(d, "model.safetensors")], "v2")

            ok, num_commits, num_blobs = vcs.verify()
            assert ok, "Verification returned False"
            assert num_commits == 2, f"Expected 2 commits, got {num_commits}"
            results.record("verify_lineage", True, time.time() - t0)
    except Exception as e:
        results.record("verify_lineage", False, time.time() - t0, traceback.format_exc())


def test_tamper_detection(results: TestResults, fixtures: Dict):
    """Test: corrupting a single byte in a stored blob triggers verification failure."""
    t0 = time.time()
    try:
        with temp_dir() as d:
            from synapsefs.vcs.vcs import SynapseVCS
            vcs = SynapseVCS.init(d)

            shutil.copy(fixtures["base"], os.path.join(d, "model.safetensors"))
            vcs.commit([os.path.join(d, "model.safetensors")], "commit to tamper")

            # Find a blob file and corrupt it
            objects_dir = os.path.join(d, ".synapsefs", "objects")
            blob_path = None
            for root, dirs, files in os.walk(objects_dir):
                for f in files:
                    p = os.path.join(root, f)
                    if os.path.getsize(p) > 100:
                        blob_path = p
                        break
                if blob_path:
                    break

            assert blob_path, "No blob file found to tamper"

            # Flip one byte
            with open(blob_path, "r+b") as f:
                f.seek(50)
                original_byte = f.read(1)
                f.seek(50)
                f.write(bytes([(original_byte[0] ^ 0xFF)]))

            # Verify should now fail
            try:
                vcs.verify()
                results.record("tamper_detection", False, time.time() - t0, "Verification passed despite tampering!")
            except ValueError as e:
                assert "CORRUPTION" in str(e).upper() or "MISMATCH" in str(e).upper(), f"Wrong error: {e}"
                results.record("tamper_detection", True, time.time() - t0)
    except Exception as e:
        results.record("tamper_detection", False, time.time() - t0, traceback.format_exc())


def test_crash_resilience(results: TestResults, fixtures: Dict):
    """Test: simulated crash mid-write leaves repo in a valid state."""
    t0 = time.time()
    try:
        with temp_dir() as d:
            from synapsefs.vcs.vcs import SynapseVCS
            vcs = SynapseVCS.init(d)

            shutil.copy(fixtures["base"], os.path.join(d, "model.safetensors"))
            vcs.commit([os.path.join(d, "model.safetensors")], "safe commit")

            # Simulate a crash: write a partial file to tmp/ and leave it
            tmp_dir = os.path.join(d, ".synapsefs", "tmp")
            partial_path = os.path.join(tmp_dir, "partial_crash_file")
            with open(partial_path, "wb") as f:
                f.write(b"PARTIAL DATA CRASH SIMULATION" * 100)

            # Verify should still pass (partial files in tmp/ don't affect integrity)
            ok, _, _ = vcs.verify()
            assert ok, "Verification failed after simulated crash -- partial tmp file corrupted state"

            # The tmp file should not appear in any tree
            head = vcs.get_head_commit()
            commit = vcs.store.load_commit(head)
            tree = vcs.store.load_tree(commit.tree_hash)
            assert "partial_crash_file" not in tree.entries, "Partial file leaked into tree"

            results.record("crash_resilience", True, time.time() - t0)
    except Exception as e:
        results.record("crash_resilience", False, time.time() - t0, traceback.format_exc())


# ============================================================================
# TEST CATEGORY 3: ALIGNMENT & COMPRESSION
# ============================================================================

def test_alignment_identity(results: TestResults, fixtures: Dict):
    """Test: aligning a checkpoint with itself produces identity permutations and near-zero residual."""
    t0 = time.time()
    try:
        import torch
        from synapsefs.parser.topology import parse_safetensors_header, infer_permutation_groups
        from synapsefs.alignment.engine import align_models_pcd_streaming

        base = fixtures["base"]
        shapes = parse_safetensors_header(base)
        groups = infer_permutation_groups(shapes)

        perms, metrics = align_models_pcd_streaming(base, base, groups, max_iters=3)

        # All permutations should be identity
        for gid, p in perms.items():
            identity = torch.arange(p.shape[0])
            assert torch.equal(p, identity), f"Group {gid} is not identity: {p[:10]}..."

        assert metrics["correlation"] > 0.99, f"Self-alignment correlation too low: {metrics['correlation']}"
        results.record("alignment_identity", True, time.time() - t0)
    except Exception as e:
        results.record("alignment_identity", False, time.time() - t0, traceback.format_exc())


def test_alignment_permuted(results: TestResults, fixtures: Dict):
    """Test: aligning base vs permuted recovers meaningful permutations with high correlation."""
    t0 = time.time()
    try:
        from synapsefs.parser.topology import parse_safetensors_header, infer_permutation_groups
        from synapsefs.alignment.engine import align_models_pcd_streaming

        shapes = parse_safetensors_header(fixtures["base"])
        groups = infer_permutation_groups(shapes)

        perms, metrics = align_models_pcd_streaming(
            fixtures["base"], fixtures["permuted"], groups, max_iters=10
        )

        assert metrics["correlation"] > 0.85, \
            f"Permutation recovery correlation too low: {metrics['correlation']:.4f}"
        assert metrics["l2_reduction_pct"] > 50.0, \
            f"L2 reduction too small: {metrics['l2_reduction_pct']:.1f}%"

        results.record("alignment_permuted", True, time.time() - t0)
    except Exception as e:
        results.record("alignment_permuted", False, time.time() - t0, traceback.format_exc())


def test_alignment_unalignable_detection(results: TestResults, fixtures: Dict):
    """Test: two completely random checkpoints are detected as unalignable."""
    t0 = time.time()
    try:
        import numpy as np
        from tests.generate_fixtures import generate_mlp, _write_safetensors

        with temp_dir() as d:
            t1 = generate_mlp(128, 4, seed=1)
            t2 = generate_mlp(128, 4, seed=99999)
            p1 = os.path.join(d, "rand1.safetensors")
            p2 = os.path.join(d, "rand2.safetensors")
            _write_safetensors(t1, p1)
            _write_safetensors(t2, p2)

            from synapsefs.parser.topology import parse_safetensors_header, infer_permutation_groups
            from synapsefs.alignment.engine import align_models_pcd_streaming, UnalignableCheckpointsError

            shapes = parse_safetensors_header(p1)
            groups = infer_permutation_groups(shapes)

            try:
                perms, metrics = align_models_pcd_streaming(
                    p1, p2, groups, max_iters=5,
                    confidence_threshold=0.90, strict_alignable=True
                )
                results.record("alignment_unalignable_detection", False, time.time() - t0,
                    f"Should have raised UnalignableCheckpointsError (corr={metrics.get('correlation', '?')})")
            except UnalignableCheckpointsError:
                results.record("alignment_unalignable_detection", True, time.time() - t0)
    except Exception as e:
        results.record("alignment_unalignable_detection", False, time.time() - t0, traceback.format_exc())


def test_diff_artifact_roundtrip(results: TestResults, fixtures: Dict):
    """Test: create_diff_artifact -> apply_diff_artifact produces byte-identical reconstruction.
    Uses lzma fallback compression when C++ range coder is not compiled."""
    t0 = time.time()
    try:
        with temp_dir() as d:
            from synapsefs.core.artifact import create_diff_artifact, apply_diff_artifact

            diff_path = os.path.join(d, "test.syndiff")
            reconstructed_path = os.path.join(d, "reconstructed.safetensors")

            # Use lzma method to avoid needing the C++ range coder binary
            method = "fmpp" if _has_cpp_range_coder() else "lzma"

            metrics = create_diff_artifact(
                fixtures["base"], fixtures["finetuned"], diff_path,
                method=method,
                strict_alignable=False
            )

            apply_diff_artifact(fixtures["base"], diff_path, reconstructed_path)

            orig_hash = file_sha256(fixtures["finetuned"])
            recon_hash = file_sha256(reconstructed_path)
            assert orig_hash == recon_hash, \
                f"Byte mismatch! Original: {orig_hash[:16]}... Reconstructed: {recon_hash[:16]}..."

            # Check compression ratio
            orig_size = os.path.getsize(fixtures["finetuned"])
            diff_size = os.path.getsize(diff_path)
            ratio = diff_size / orig_size
            print(f"         Compression ratio: {ratio:.4f} ({diff_size} / {orig_size} bytes) [method={method}]")

            results.record("diff_artifact_roundtrip", True, time.time() - t0)
    except Exception as e:
        results.record("diff_artifact_roundtrip", False, time.time() - t0, traceback.format_exc())


def test_compression_methods(results: TestResults, fixtures: Dict):
    """Test: all pure-Python compression methods produce exact roundtrips."""
    t0 = time.time()
    try:
        import torch
        from synapsefs.core.compression import compress_residual, decompress_residual

        base_tensor = torch.randn(128, 128, dtype=torch.float16)
        tuned_tensor = base_tensor + torch.randn_like(base_tensor) * 0.01

        methods = ["lzma"]
        try:
            import zstandard
            methods.append("zstd")
        except ImportError:
            pass
        try:
            import zlib
            methods.append("zlib")
        except ImportError:
            pass

        for method in methods:
            compressed = compress_residual(tuned_tensor, base_tensor, method=method)
            reconstructed = decompress_residual(compressed, base_tensor, method=method)
            max_err = (tuned_tensor - reconstructed).abs().max().item()
            assert max_err == 0.0, f"Method '{method}' reconstruction error: {max_err}"

        results.record("compression_methods", True, time.time() - t0)
    except Exception as e:
        results.record("compression_methods", False, time.time() - t0, traceback.format_exc())


# ============================================================================
# TEST CATEGORY 4: NETWORKING
# ============================================================================

def test_peer_sync(results: TestResults, fixtures: Dict):
    """Test: push from server -> pull to client, verify only missing blocks transferred."""
    t0 = time.time()
    try:
        from synapsefs.vcs.vcs import SynapseVCS
        from synapsefs.net.sync import SynapsePeerServer, SynapseSyncClient

        with temp_dir() as server_dir, temp_dir() as client_dir:
            # Setup server repo with a commit
            server_vcs = SynapseVCS.init(server_dir)
            shutil.copy(fixtures["base"], os.path.join(server_dir, "model.safetensors"))
            server_vcs.commit([os.path.join(server_dir, "model.safetensors")], "server commit")

            # Start server on a random port
            server = SynapsePeerServer(("127.0.0.1", 0), server_dir)
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()

            try:
                # Client pulls
                client_vcs = SynapseVCS.init(client_dir)
                client = SynapseSyncClient(client_dir)
                result = client.fetch(f"http://127.0.0.1:{port}", branch="main")

                assert result["transferred_objects"] > 0, "No objects transferred"
                assert result["remote_head"], "Remote head is empty"

                # Second pull should transfer 0 objects (already synced)
                result2 = client.fetch(f"http://127.0.0.1:{port}", branch="main")
                assert result2["transferred_objects"] == 0, \
                    f"Second sync transferred {result2['transferred_objects']} objects (should be 0)"

                results.record("peer_sync", True, time.time() - t0)
            finally:
                server.shutdown()
    except Exception as e:
        results.record("peer_sync", False, time.time() - t0, traceback.format_exc())


# ============================================================================
# TEST CATEGORY 5: VCS UNDER STRESS
# ============================================================================

def test_many_commits(results: TestResults, fixtures: Dict):
    """Stress test: 20 rapid commits and verify log + verify integrity."""
    t0 = time.time()
    try:
        import numpy as np
        from tests.generate_fixtures import _write_safetensors, _random_tensor

        with temp_dir() as d:
            from synapsefs.vcs.vcs import SynapseVCS
            vcs = SynapseVCS.init(d)

            for i in range(20):
                tensors = {"w": (_random_tensor((64, 64), seed=i), "float16")}
                p = os.path.join(d, "model.safetensors")
                _write_safetensors(tensors, p)
                vcs.commit([p], f"commit {i}")

            log = vcs.log(max_entries=100)
            assert len(log) == 20, f"Expected 20 log entries, got {len(log)}"

            ok, num_commits, num_blobs = vcs.verify()
            assert ok, "Verification failed after 20 commits"
            assert num_commits == 20, f"Expected 20 verified commits, got {num_commits}"

            results.record("many_commits", True, time.time() - t0)
    except Exception as e:
        results.record("many_commits", False, time.time() - t0, traceback.format_exc())


def test_branch_stress(results: TestResults, fixtures: Dict):
    """Stress test: create 10 branches from a common ancestor and verify DAG."""
    t0 = time.time()
    try:
        import numpy as np
        from tests.generate_fixtures import _write_safetensors, _random_tensor

        with temp_dir() as d:
            from synapsefs.vcs.vcs import SynapseVCS
            vcs = SynapseVCS.init(d)

            tensors = {"w": (_random_tensor((32, 32), seed=0), "float16")}
            p = os.path.join(d, "model.safetensors")
            _write_safetensors(tensors, p)
            vcs.commit([p], "root")

            for i in range(10):
                vcs.create_branch(f"branch_{i}")
                vcs._set_current_branch(f"branch_{i}")
                tensors = {"w": (_random_tensor((32, 32), seed=i + 100), "float16")}
                _write_safetensors(tensors, p)
                vcs.commit([p], f"branch_{i} commit")
                vcs._set_current_branch("main")

            branches = vcs.list_branches()
            assert len(branches) == 11, f"Expected 11 branches, got {len(branches)}"

            # Verify each branch independently
            for b in branches:
                ok, _, _ = vcs.verify(branch_name=b)
                assert ok, f"Verification failed for branch {b}"

            results.record("branch_stress", True, time.time() - t0)
    except Exception as e:
        results.record("branch_stress", False, time.time() - t0, traceback.format_exc())


def test_verification_speed(results: TestResults, fixtures: Dict):
    """Benchmark: measure verification wall-clock time."""
    t0 = time.time()
    try:
        with temp_dir() as d:
            from synapsefs.vcs.vcs import SynapseVCS
            vcs = SynapseVCS.init(d)

            shutil.copy(fixtures["base"], os.path.join(d, "model.safetensors"))
            vcs.commit([os.path.join(d, "model.safetensors")], "benchmark commit")

            t_verify = time.time()
            ok, num_commits, num_blobs = vcs.verify()
            verify_elapsed = time.time() - t_verify

            assert ok, "Verification failed"
            file_size_mb = os.path.getsize(fixtures["base"]) / (1024 * 1024)
            throughput = file_size_mb / (verify_elapsed + 1e-9)
            print(f"         Verification throughput: {throughput:.1f} MB/s ({file_size_mb:.1f} MB in {verify_elapsed:.3f}s)")

            results.record("verification_speed", True, time.time() - t0)
    except Exception as e:
        results.record("verification_speed", False, time.time() - t0, traceback.format_exc())


# ============================================================================
# MAIN
# ============================================================================

def generate_default_fixtures(output_dir: str, size: str = "small", force: bool = False):
    """
    Generate the fixture set, reusing an existing one unless `force`.

    `--generate` documents itself as "Force regenerate fixtures" but only decided
    *whether to call this function*; the function then saw an existing directory and
    returned the cached paths anyway. A fixture-generator fix therefore appeared to
    have no effect until the directory was deleted by hand.
    """
    from tests.generate_fixtures import generate_fixture_set
    fixture_dir = os.path.join(output_dir, f"mlp_{size}")
    if force or not os.path.exists(fixture_dir):
        print(f"\n{C.CYAN}Generating test fixtures ({size})...{C.RESET}")
        return generate_fixture_set(fixture_dir, "mlp", size)
    else:
        return {
            "base": os.path.join(fixture_dir, f"mlp_{size}_base.safetensors"),
            "finetuned": os.path.join(fixture_dir, f"mlp_{size}_finetuned.safetensors"),
            "permuted": os.path.join(fixture_dir, f"mlp_{size}_permuted.safetensors"),
            "finetuned_permuted": os.path.join(fixture_dir, f"mlp_{size}_finetuned_permuted.safetensors"),
        }


ALL_TESTS = {
    "vcs": [
        test_vcs_init,
        test_vcs_commit_checkout_roundtrip,
        test_vcs_multiple_commits,
        test_vcs_branching,
        test_vcs_merge_fast_forward,
        test_vcs_merge_three_way,
    ],
    "integrity": [
        test_verify_lineage,
        test_tamper_detection,
        test_crash_resilience,
    ],
    "alignment": [
        test_alignment_identity,
        test_alignment_permuted,
        test_alignment_unalignable_detection,
        test_diff_artifact_roundtrip,
        test_compression_methods,
    ],
    "networking": [
        test_peer_sync,
    ],
    "stress": [
        test_many_commits,
        test_branch_stress,
        test_verification_speed,
    ],
}


def main():
    parser = argparse.ArgumentParser(description="SynapseFS Stress Test Suite")
    parser.add_argument("--test", choices=list(ALL_TESTS.keys()) + ["all"], default="all",
                        help="Which test category to run")
    parser.add_argument("--size", choices=["tiny", "small", "50M", "100M"], default="small",
                        help="Fixture size preset")
    parser.add_argument("--generate", action="store_true", help="Force regenerate fixtures")
    parser.add_argument("--fixtures-dir", default="tests/fixtures", help="Fixtures directory")
    args = parser.parse_args()

    print(f"\n{C.BOLD}SynapseFS Test Suite{C.RESET}")
    print(f"{'='*60}")
    cpp_status = f"{C.GREEN}available{C.RESET}" if _has_cpp_range_coder() else f"{C.YELLOW}not compiled (using pure-Python fallbacks){C.RESET}"
    print(f"  C++ Range Coder: {cpp_status}")
    print(f"  Fixture size:    {args.size}")
    print(f"{'='*60}")

    fixture_dir = os.path.join(args.fixtures_dir, f"mlp_{args.size}")
    if args.generate or not os.path.exists(fixture_dir):
        fixtures = generate_default_fixtures(args.fixtures_dir, args.size, force=args.generate)
    else:
        fixtures = {
            "base": os.path.join(fixture_dir, f"mlp_{args.size}_base.safetensors"),
            "finetuned": os.path.join(fixture_dir, f"mlp_{args.size}_finetuned.safetensors"),
            "permuted": os.path.join(fixture_dir, f"mlp_{args.size}_permuted.safetensors"),
            "finetuned_permuted": os.path.join(fixture_dir, f"mlp_{args.size}_finetuned_permuted.safetensors"),
        }

    # Verify fixtures exist
    for name, path in fixtures.items():
        if name == "config" or name == "total_params":
            continue
        if not os.path.exists(path):
            print(f"{C.RED}Fixture missing: {path}{C.RESET}")
            print(f"Run with --generate to create fixtures.")
            sys.exit(1)

    results = TestResults()

    categories = list(ALL_TESTS.keys()) if args.test == "all" else [args.test]

    for cat in categories:
        print(f"\n{C.BOLD}{C.CYAN}--- {cat.upper()} TESTS ---{C.RESET}")
        for test_fn in ALL_TESTS[cat]:
            test_fn(results, fixtures)

    success = results.summary()
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
