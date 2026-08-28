import os
import pytest
import tempfile
import hashlib
import threading
import torch
from synapsefs.core.artifact import create_diff_artifact
from synapsefs.mount.virtual_reader import VirtualSafetensorsReader
from synapsefs.vcs.vcs import SynapseVCS
from synapsefs.mount.fuse_mount import SynapseFuseOperations

def test_virtual_reader_exact_reconstruction():
    with tempfile.TemporaryDirectory() as tmpdir:
        base_path = "References/mlp_sample.safetensors"
        if not os.path.exists(base_path):
            pytest.skip("Reference mlp_sample.safetensors not found")
            
        diff_path = os.path.join(tmpdir, "mlp.syndiff")
        target_path = base_path # self-diff / target
        
        # Create diff artifact
        create_diff_artifact(base_path, target_path, diff_path)
        
        # Read diff container
        with open(diff_path, "rb") as f:
            diff_data = f.read()
            
        import struct, json
        magic = diff_data[:8]
        header_len = struct.unpack('<Q', diff_data[8:16])[0]
        diff_meta = json.loads(diff_data[16:16 + header_len].decode('utf-8'))
        
        diff_payload_map = {}
        cur_offset = 16 + header_len
        for entry in diff_meta["tensor_entries"]:
            name = entry["name"]
            comp_len = entry["comp_len"]
            diff_payload_map[name] = diff_data[cur_offset:cur_offset + comp_len]
            cur_offset += comp_len
            
        reader = VirtualSafetensorsReader(
            target_schema_raw=diff_meta["target_header_raw"],
            base_file_path=base_path,
            diff_payload_map=diff_payload_map,
            permutations=diff_meta.get("permutations", {})
        )
        
        # Read in 64KB chunks
        chunk_size = 65536
        reconstructed = bytearray()
        offset = 0
        while offset < reader.total_size:
            chunk = reader.read(offset, chunk_size)
            if not chunk:
                break
            reconstructed.extend(chunk)
            offset += len(chunk)
            
        with open(target_path, "rb") as f:
            orig_bytes = f.read()
            
        assert len(reconstructed) == len(orig_bytes)
        assert hashlib.sha256(reconstructed).hexdigest() == hashlib.sha256(orig_bytes).hexdigest()

def test_virtual_reader_concurrent_reads():
    with tempfile.TemporaryDirectory() as tmpdir:
        base_path = "References/mlp_sample.safetensors"
        diff_path = os.path.join(tmpdir, "mlp.syndiff")
        create_diff_artifact(base_path, base_path, diff_path)
        
        with open(diff_path, "rb") as f:
            diff_data = f.read()
            
        import struct, json
        header_len = struct.unpack('<Q', diff_data[8:16])[0]
        diff_meta = json.loads(diff_data[16:16 + header_len].decode('utf-8'))
        
        diff_payload_map = {}
        cur_offset = 16 + header_len
        for entry in diff_meta["tensor_entries"]:
            name = entry["name"]
            comp_len = entry["comp_len"]
            diff_payload_map[name] = diff_data[cur_offset:cur_offset + comp_len]
            cur_offset += comp_len
            
        reader = VirtualSafetensorsReader(
            target_schema_raw=diff_meta["target_header_raw"],
            base_file_path=base_path,
            diff_payload_map=diff_payload_map,
            permutations=diff_meta.get("permutations", {})
        )
        
        with open(base_path, "rb") as f:
            expected_bytes = f.read()
            
        errors = []
        def worker(thread_id):
            try:
                # Read different slices concurrently
                for offset in [0, 100, 1024, 65536, 120000]:
                    if offset < reader.total_size:
                        size = 8192
                        slice_read = reader.read(offset, size)
                        slice_expected = expected_bytes[offset:min(offset + size, len(expected_bytes))]
                        assert slice_read == slice_expected
            except Exception as e:
                errors.append(e)
                
        threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
        for t in threads: t.start()
        for t in threads: t.join()
        
        assert len(errors) == 0

def test_fuse_operations():
    with tempfile.TemporaryDirectory() as tmpdir:
        repo_dir = os.path.join(tmpdir, "repo")
        os.makedirs(repo_dir)
        vcs = SynapseVCS.init(repo_dir)
        
        f1 = os.path.join(repo_dir, "weights.safetensors")
        with open(f1, "wb") as f:
            f.write(b"mock safetensors content")
        vcs.commit([f1], "initial commit")
        
        ops = SynapseFuseOperations(vcs, "main")
        root_attr = ops.getattr("/")
        assert root_attr["st_size"] == 4096
        
        listing = ops.readdir("/", None)
        assert "weights.safetensors" in listing
        
        file_attr = ops.getattr("/weights.safetensors")
        assert file_attr["st_size"] == len(b"mock safetensors content")
        
        read_bytes = ops.read("/weights.safetensors", 100, 0, 0)
        assert read_bytes == b"mock safetensors content"
