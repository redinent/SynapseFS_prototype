import os
import pytest
import tempfile
import shutil
from synapsefs.vcs.storage import LocalAtomicStorage
from synapsefs.vcs.object_store import ObjectStore

def test_atomic_write_and_read():
    with tempfile.TemporaryDirectory() as tmpdir:
        storage = LocalAtomicStorage(tmpdir)
        store = ObjectStore(storage)
        
        data = b"hello synapsefs verifiable storage"
        obj_hash = store.save_blob(data)
        
        # Verify object can be read back and verified
        read_data = storage.read(obj_hash)
        assert read_data == data
        assert store.exists(obj_hash)

def test_tampering_detection():
    with tempfile.TemporaryDirectory() as tmpdir:
        storage = LocalAtomicStorage(tmpdir)
        store = ObjectStore(storage)
        
        data = b"critical weight block payload"
        obj_hash = store.save_blob(data)
        
        # Intentionally tamper with the stored file on disk
        obj_path = storage.get_path(obj_hash)
        with open(obj_path, "wb") as f:
            f.write(b"tampered corrupt payload")
            
        with pytest.raises(ValueError, match="CORRUPTION DETECTED"):
            store.load_blob(obj_hash)

def test_crash_recovery_tmp_isolation():
    with tempfile.TemporaryDirectory() as tmpdir:
        storage = LocalAtomicStorage(tmpdir)
        
        # Simulate a crash leaving an orphaned temp file in tmp/
        orphan_path = os.path.join(storage.tmp_dir, "orphan_partial_write.tmp")
        with open(orphan_path, "wb") as f:
            f.write(b"half written corrupted data")
            
        # Verify that corrupt tmp file does NOT appear in objects
        assert os.path.exists(orphan_path)
        # Attempting to read by non-existent hash should raise FileNotFoundError
        with pytest.raises(FileNotFoundError):
            storage.read("00" * 32)
