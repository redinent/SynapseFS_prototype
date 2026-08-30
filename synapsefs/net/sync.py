import os
import json
import hashlib
import urllib.request
import urllib.parse
from http.server import HTTPServer, BaseHTTPRequestHandler
import threading
import time
from typing import Dict, List, Optional
from synapsefs.vcs.vcs import SynapseVCS
from synapsefs.net.protocol import collect_reachable_objects, compute_missing_objects

class SynapsePeerServer(HTTPServer):
    def __init__(self, server_address, repo_dir: str):
        self.vcs = SynapseVCS(repo_dir)
        super().__init__(server_address, SynapsePeerHandler)

class SynapsePeerHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass # Suppress noisy console logs during tests

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        query = urllib.parse.parse_qs(parsed.query)
        vcs: SynapseVCS = self.server.vcs

        if path == "/refs":
            refs = {}
            for b in vcs.list_branches():
                refs[b] = vcs.get_branch(b)
            data = json.dumps(refs).encode('utf-8')
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        elif path == "/manifest":
            head = query.get("head", [None])[0]
            if not head:
                self.send_response(400)
                self.end_headers()
                return
            reachable = list(collect_reachable_objects(vcs.store, head))
            data = json.dumps(reachable).encode('utf-8')
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        elif path.startswith("/objects/"):
            obj_hash = path.split("/objects/")[1]
            try:
                data = vcs.backend.read(obj_hash)
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            except FileNotFoundError:
                self.send_response(404)
                self.end_headers()
            return

        self.send_response(404)
        self.end_headers()

class SynapseSyncClient:
    """
    Client for pulling and synchronizing checkpoints from a remote SynapseFS peer.
    Transfers only missing Merkle objects with atomic chunk staging.
    """
    def __init__(self, local_repo_dir: str):
        self.vcs = SynapseVCS(local_repo_dir)

    def fetch(self, remote_url: str, branch: str = "main") -> Dict[str, any]:
        remote_url = remote_url.rstrip("/")
        
        # 1. Query remote branch refs
        with urllib.request.urlopen(f"{remote_url}/refs") as resp:
            remote_refs = json.loads(resp.read().decode('utf-8'))
            
        if branch not in remote_refs or not remote_refs[branch]:
            raise ValueError(f"Remote branch '{branch}' not found.")
            
        remote_head = remote_refs[branch]
        
        # 2. Get remote reachable objects manifest
        with urllib.request.urlopen(f"{remote_url}/manifest?head={remote_head}") as resp:
            remote_hashes = json.loads(resp.read().decode('utf-8'))
            
        # 3. Compute delta (missing blocks only)
        missing_hashes = compute_missing_objects(self.vcs.store, remote_hashes)
        
        transferred_bytes = 0
        # 4. Stream only missing objects
        for obj_hash in missing_hashes:
            req = urllib.request.Request(f"{remote_url}/objects/{obj_hash}")
            with urllib.request.urlopen(req) as resp:
                blob_data = resp.read()
                # Verify SHA256 matches content address
                actual_hash = hashlib.sha256(blob_data).hexdigest()
                if actual_hash != obj_hash:
                    raise ValueError(f"Hash mismatch on sync: expected {obj_hash}, got {actual_hash}")
                self.vcs.backend.write(blob_data)
                transferred_bytes += len(blob_data)
                
        # 5. Update local remote ref
        self.vcs.update_branch(branch, remote_head)
        
        return {
            "remote_head": remote_head,
            "total_objects": len(remote_hashes),
            "transferred_objects": len(missing_hashes),
            "transferred_bytes": transferred_bytes
        }
