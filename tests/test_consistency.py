import os
import pytest
import tempfile
import hashlib
from synapsefs.vcs.vcs import SynapseVCS
from synapsefs.mount.fuse_mount import SynapseFuseOperations

def test_checkout_vs_mount_byte_identity():
    """
    Validates PS Consistency Requirement (Clauses 53-54):
    A checkpoint restored through checkout/restore and the same checkpoint
    read through the virtual mount must be byte-for-byte identical.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        repo_dir = os.path.join(tmpdir, "repo")
        os.makedirs(repo_dir)
        vcs = SynapseVCS.init(repo_dir)
        
        base_src = "References/mlp_sample.safetensors"
        if not os.path.exists(base_src):
            pytest.skip("Reference mlp_sample.safetensors not found")
            
        repo_base = os.path.join(repo_dir, "mlp_sample.safetensors")
        with open(base_src, "rb") as f_in, open(repo_base, "wb") as f_out:
            f_out.write(f_in.read())
            
        # Commit v1
        c1 = vcs.commit([repo_base], "v1 commit")
        
        # Modify with small delta and commit v2 (generates syndiff)
        with open(repo_base, "rb") as f:
            v1_bytes = bytearray(f.read())
        # Tweak some bytes in data section
        if len(v1_bytes) > 2000:
            v1_bytes[1500] = (v1_bytes[1500] + 1) % 256
        with open(repo_base, "wb") as f:
            f.write(v1_bytes)
        c2 = vcs.commit([repo_base], "v2 commit with delta")
        
        # 1. Restore via checkout in clean directory
        checkout_dir = os.path.join(tmpdir, "checkout_out")
        vcs.checkout(c2, output_dir=checkout_dir)
        restored_file = os.path.join(checkout_dir, "mlp_sample.safetensors")
        with open(restored_file, "rb") as f:
            checkout_bytes = f.read()
        checkout_sha = hashlib.sha256(checkout_bytes).hexdigest()
        
        # 2. Read via Virtual Mount Operations
        ops = SynapseFuseOperations(vcs, c2)
        mount_size = ops.getattr("/mlp_sample.safetensors")["st_size"]
        mount_bytes = ops.read("/mlp_sample.safetensors", mount_size, 0, 0)
        mount_sha = hashlib.sha256(mount_bytes).hexdigest()
        
        # 3. Assert 100% Byte Identity
        assert len(checkout_bytes) == len(mount_bytes)
        assert checkout_sha == mount_sha
