import os
import pytest
import tempfile
import threading
import time
from synapsefs.vcs.vcs import SynapseVCS
from synapsefs.net.sync import SynapsePeerServer, SynapseSyncClient

def test_peer_sync_and_delta_transfer():
    with tempfile.TemporaryDirectory() as tmp_server, tempfile.TemporaryDirectory() as tmp_client:
        # Setup Server Repo
        server_repo = os.path.join(tmp_server, "server_repo")
        server_vcs = SynapseVCS.init(server_repo)
        
        f1 = os.path.join(server_repo, "weights_v1.safetensors")
        with open(f1, "wb") as f: f.write(b"layer1 weights v1 payload")
        server_vcs.commit([f1], "initial commit")
        
        # Start server in background thread on ephemeral port
        server = SynapsePeerServer(("127.0.0.1", 0), server_repo)
        port = server.server_port
        server_thread = threading.Thread(target=server.serve_forever)
        server_thread.daemon = True
        server_thread.start()
        
        try:
            # Client repo
            client_repo = os.path.join(tmp_client, "client_repo")
            client_vcs = SynapseVCS.init(client_repo)
            client = SynapseSyncClient(client_repo)
            
            # First sync: pulls missing objects
            res1 = client.fetch(f"http://127.0.0.1:{port}", branch="main")
            assert res1["transferred_objects"] > 0
            assert client_vcs.get_branch("main") == server_vcs.get_branch("main")
            
            # Second sync: should transfer 0 objects (delta diffing)
            res2 = client.fetch(f"http://127.0.0.1:{port}", branch="main")
            assert res2["transferred_objects"] == 0
            assert res2["transferred_bytes"] == 0
            
            # Server adds new commit
            with open(f1, "wb") as f: f.write(b"layer1 weights v2 payload")
            server_vcs.commit([f1], "update commit")
            
            # Third sync: pulls only the new commit and blob delta
            res3 = client.fetch(f"http://127.0.0.1:{port}", branch="main")
            assert res3["transferred_objects"] > 0
            assert client_vcs.get_branch("main") == server_vcs.get_branch("main")
            
            # Verify client checkout matches server state
            client_vcs.checkout("main")
            with open(os.path.join(client_repo, "weights_v1.safetensors"), "rb") as f:
                assert f.read() == b"layer1 weights v2 payload"
                
        finally:
            server.shutdown()
            server.server_close()
