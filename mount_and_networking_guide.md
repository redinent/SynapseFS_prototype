# SynapseFS: Mount & Networking — A Beginner's Guide

> This document explains **Part 3 (Transparent Filesystem Access Layer)** and **Part 4 (Distributed Networking)** of the SynapseFS problem statement, how our implementation addresses each requirement, and the systems concepts behind them — written for someone with no prior systems programming experience.

---

## Table of Contents

1. [Background Concepts](#1-background-concepts)
2. [Part 3: Transparent Filesystem Access Layer (The Mount)](#2-part-3-transparent-filesystem-access-layer-the-mount)
3. [Part 4: Distributed Networking (Peer Sync)](#3-part-4-distributed-networking-peer-sync)
4. [How They Fit Together](#4-how-they-fit-together)
5. [File-by-File Reference](#5-file-by-file-reference)

---

## 1. Background Concepts

Before diving in, let's define some terms you'll encounter throughout.

### What is a Filesystem?

A **filesystem** is the software layer that lets you think of data on a disk as "files" and "folders." When you run `open("model.safetensors")` in Python, the filesystem is what translates that into finding the right bytes on disk.

### What is FUSE?

**FUSE** stands for **Filesystem in Userspace**. Normally, only the operating system kernel can implement a filesystem. FUSE is a special bridge that lets *your own program* pretend to be a filesystem. When any application opens a file in a FUSE-mounted directory, the OS forwards that `open()` / `read()` / `mmap()` call to *your* Python code, and you send back whatever bytes you want.

```
┌─────────────────────────────────────────────────┐
│  ML Application (e.g. PyTorch load_file())      │
│  calls: open("/mnt/synapse/model.safetensors")  │
└───────────────────┬─────────────────────────────┘
                    │  system call
                    ▼
┌───────────────────────────────────────┐
│  Linux Kernel (VFS layer)             │
│  sees this path is a FUSE mount       │
└───────────────────┬───────────────────┘
                    │  forwards to userspace
                    ▼
┌───────────────────────────────────────┐
│  SynapseFS FUSE Daemon                │
│  (our Python code in fuse_mount.py)   │
│  Dynamically reconstructs tensor data │
└───────────────────────────────────────┘
```

### What is mmap?

**mmap** (memory-mapped I/O) is a technique where a file's contents appear directly in a program's memory address space. Instead of calling `read()` to copy bytes from the file into a buffer, the program accesses the file as if it were already in RAM. When the program touches a byte it hasn't read yet, the OS triggers a **page fault**, which loads that page from disk (or, in our case, from our FUSE daemon).

### What is Content-Addressable Storage (CAS)?

In CAS, data is identified by its **hash** (a cryptographic fingerprint). If two chunks of data are identical, they have the same hash and are stored only once. This is the same idea behind Git's object store.

### What is a Merkle DAG?

A **Merkle DAG** (Directed Acyclic Graph) is a data structure where every node includes the cryptographic hash of its children. If anyone tampers with any node, the hash of its parent changes, which changes the hash of *its* parent, and so on all the way up to the root. This gives you tamper detection "for free."

### What is HTTP?

**HTTP** (HyperText Transfer Protocol) is the protocol your browser uses to load web pages. We use it as a simple transport layer between two SynapseFS peers because it's universally available, easy to debug, and well-understood.

---

## 2. Part 3: Transparent Filesystem Access Layer (The Mount)

### The "Time Machine" Problem: Why do we even need FUSE?

If you just want to access the model you are actively training today, you don't need FUSE. Your active files sit in your normal folder (the "working directory") as full, uncompressed 10GB `.safetensors` files, ready for PyTorch to read. 

However, when you run `synapse commit`, SynapseFS stores the history in a hidden database (the `.synapsefs/objects` folder). To save space, it stores the oldest Base Model in full, and all subsequent fine-tuned versions as **tiny forward-diffs**. 

If you want to evaluate a model you committed three weeks ago, you have two choices:
1. **Without FUSE (`synapse checkout`)**: You tell SynapseFS to extract the old version. It grabs the base model, adds the diffs, and **overwrites** your current active 10GB file with the old 10GB file. This is slow and destroys your current workspace.
2. **With FUSE (`synapse mount`)**: You tell FUSE to mount the old commit to a completely separate, empty folder (e.g., `/mnt/old_model`). FUSE creates a virtual projection. When PyTorch reads `/mnt/old_model/model.safetensors`, FUSE grabs the pieces from the hidden database and stitches them together dynamically in RAM.

**FUSE acts as a time machine.** It lets you run an evaluation script against `version_1`, `version_2`, and `version_3` simultaneously by mounting them to three different virtual folders, without writing *any* 10GB files to your hard drive, and without disturbing your active workspace.

### What the Problem Statement Requires

| Requirement | What it means in plain English |
|---|---|
| **3a.** Linux-only FUSE mount | Expose files via a virtual directory on Linux |
| **3b.** POSIX-compliant reads/mmap | `safetensors.torch.load_file()` must work unmodified against the mount |
| **3c.** Read-only scope | We only need `open`, `read`, `mmap`, `lseek`, `stat`, `close` |
| **3d.** On-the-fly reconstruction | Tensor bytes are rebuilt from base + compressed residual when read |
| **3e.** Strictly no pre-materialization | You cannot dump the whole checkpoint to a temp file and serve from that |
| **3f.** Concurrent readers | Multiple threads/processes reading the mount must all get correct data |

### Our Architecture

The mount system is split into two files:

#### `fuse_mount.py` — The FUSE Glue

This file implements the POSIX operations that the Linux kernel calls when a program accesses our mount. Think of it as the "receptionist" — it doesn't know how to reconstruct tensors, it just dispatches requests to the right `VirtualSafetensorsReader`.

```python
# Simplified flow inside fuse_mount.py

class SynapseFuseOperations:
    def __init__(self, vcs, commit_or_branch):
        # 1. Load the commit's tree (list of files)
        # 2. For each file, create a VirtualSafetensorsReader
        #    - "full" blobs → serve raw bytes directly
        #    - "syndiff" blobs → set up base + residual reconstruction
        ...

    def getattr(self, path):
        # OS asks: "does this file exist? how big is it?"
        # We return size, permissions, timestamps
        ...

    def readdir(self, path):
        # OS asks: "what files are in this directory?"
        # We return the list of .safetensors files in the commit
        ...

    def open(self, path, flags):
        # OS says: "a program wants to open this file"
        # We check it's read-only and return success
        ...

    def read(self, path, size, offset):
        # OS says: "give me {size} bytes starting at {offset}"
        # We delegate to VirtualSafetensorsReader.read()
        ...
```

**Key design decisions:**
- **Read-only enforcement**: `open()` rejects any flags other than `O_RDONLY`.
- **Permissions**: Files are `0o444` (read-only for everyone), directories are `0o555`.
- **Threading**: FUSE runs with `nothreads=False`, meaning the kernel can issue concurrent reads.

#### `virtual_reader.py` — The On-Demand Reconstructor

This is the heart of Part 3. Each `.safetensors` file in the commit gets its own `VirtualSafetensorsReader`, which knows how to synthesize *any byte range* of the file on the fly.

A `.safetensors` file has this layout:

```
┌──────────────────────────────────────────────┐
│  8 bytes: header length (uint64, little-endian)  │
├──────────────────────────────────────────────┤
│  JSON header: tensor names, shapes, dtypes,  │
│  byte offsets for each tensor's data          │
├──────────────────────────────────────────────┤
│  Raw tensor data (concatenated binary blobs)  │
│  ┌──────────┐┌──────────┐┌──────────┐       │
│  │ tensor 0  ││ tensor 1  ││ tensor 2  │ ...  │
│  └──────────┘└──────────┘└──────────┘       │
└──────────────────────────────────────────────┘
```

The `VirtualSafetensorsReader` doesn't store this file anywhere. Instead, it:
1. **Precomputes the exact header bytes** (8-byte length prefix + JSON) from the stored metadata.
2. **Reconstructs individual tensors on demand** when a read touches their byte range.
3. **Caches recently-reconstructed tensors** in an LRU cache — an earlier version capped
   this at the last 8 tensors reconstructed, which is dangerous because a handful of
   large tensors could still blow the RAM budget; it's now a hard **256 MB total byte
   budget** regardless of how many tensors that holds.

Here's how `read(offset, size)` works step by step:

```
read(offset=0, size=4096)  ← "Give me the first 4 KB of the file"

Step 1: Does the read touch the header region?
        YES → copy header bytes into output buffer

Step 2: Does the read touch any tensor's data region?
        For each tensor whose [begin, end) overlaps [data_start, data_end):
            → Decompress that tensor from base + residual
            → Invert the permutation to restore original byte ordering
            → Copy the overlapping slice into the output buffer

Step 3: Return the assembled bytes
```

**The "no pre-materialization" rule** is satisfied because we never reconstruct the entire file at once. Each tensor is reconstructed individually, only when its byte range is actually requested. If PyTorch only reads tensor #5, tensors #0–4 are never decompressed. One caveat: this holds for repositories where the base is stored as a full blob (true for every commit made under the current, anchored storage policy — see `docs/storage_and_mount_design.md`). A "legacy" repository written before that policy existed can still have an intermediate base that is itself a chained diff; mounting a file at depth ≥ 2 in such a repository does still reconstruct that intermediate base to a temp file, with a warning. Re-committing the file re-anchors it and removes the exception.

#### Thread Safety

Multiple ML processes might `mmap()` the same file simultaneously. The reader uses **double-checked locking** per tensor:

```
Thread A wants tensor "layers.3.weight"
Thread B wants tensor "layers.3.weight" at the same time

1. Both check the cache → miss
2. Both try to acquire tensor-specific lock
3. Thread A wins, decompresses, caches the result, releases lock
4. Thread B acquires lock, checks cache again → hit! Returns cached bytes.
```

This design means:
- Different tensors can be reconstructed in parallel (no global lock during decompression).
- The same tensor is never decompressed twice (the LRU cache prevents redundant work).

#### The Reconstruction Pipeline

When a tensor needs to be reconstructed from a syndiff, the process is:

```
┌────────────────┐
│ Base checkpoint │  (on disk, read via mmap)
│ tensor "W"      │
└───────┬────────┘
        │
        ▼
┌──────────────────────┐
│ Decompress residual   │  compressed_bytes → int_delta tensor
│ (lzma / zstd / fmpp)  │
└───────┬──────────────┘
        │
        ▼
┌──────────────────────┐
│ Integer addition      │  u_base + int_delta → u_target
│ + FM-Delta inverse    │  (float-monotonic mapping back to floats)
└───────┬──────────────┘
        │
        ▼
┌────────────────────────────┐
│ Invert permutation         │  undo the alignment engine's reordering
│ so bytes match the target  │  (axis 1 first, then axis 0)
└───────┬────────────────────┘
        │
        ▼
┌────────────────────────────┐
│ .contiguous().numpy()       │  exact bytes ready for the reader
│ .tobytes()                  │
└────────────────────────────┘
```

---

## 3. Part 4: Distributed Networking (Peer Sync)

### What the Problem Statement Requires

| Requirement | What it means in plain English |
|---|---|
| **4a.** Two peers sync, transferring only missing blocks | Don't re-send the entire checkpoint every time |
| **4b.** Interrupted sync is resumable and non-corrupting | Pulling half the data and crashing must not break either side |
| **4c.** Transport is ungraded, but block-diffing must be custom | Can't just shell out to `rsync` — we must implement the "which blocks are missing?" logic ourselves |

### Our Architecture

The networking layer has three components:

#### `protocol.py` — The "What's Missing?" Logic

This file contains the two functions that implement content-addressed block diffing:

```python
def collect_reachable_objects(store, head_commit_hash) -> Set[str]:
    """Walk the Merkle DAG backwards from HEAD,
       collecting every commit/tree/blob hash."""
    
def compute_missing_objects(store, remote_hashes) -> List[str]:
    """Given a list of remote hashes, return only the ones
       we don't have locally."""
```

**How `collect_reachable_objects` works:**

Starting from the HEAD commit, it traverses the DAG like a breadth-first search:

```
HEAD commit (hash: abc123)
  ├── tree (hash: def456)
  │     ├── blob "model.safetensors" (hash: 789aaa)
  │     └── blob "extra.safetensors" (hash: bbb222)
  └── parent commit (hash: ccc333)
        ├── tree (hash: ddd444)
        │     └── blob "model.safetensors" (hash: eee555)
        └── (no more parents — this is the root)

Reachable set: {abc123, def456, 789aaa, bbb222, ccc333, ddd444, eee555}
```

**How `compute_missing_objects` works:**

Simply filters the remote's reachable set against our local object store:

```python
missing = [h for h in remote_hashes if not store.exists(h)]
```

If we already have blob `eee555` locally (from a previous sync), we don't download it again.

#### `sync.py` — The Server and Client

**The Server (`SynapsePeerServer` / `SynapsePeerHandler`):**

A lightweight HTTP server exposing three endpoints:

| Endpoint | Method | What it returns |
|---|---|---|
| `/refs` | GET | JSON map of `{branch_name: commit_hash}` |
| `/manifest?head=<hash>` | GET | JSON list of all reachable object hashes from that commit |
| `/objects/<hash>` | GET | Raw binary bytes of the content-addressed object |

**The Client (`SynapseSyncClient`):**

The `fetch()` method implements a 5-step sync protocol:

```
Step 1: GET /refs
        → Learn what commit the remote's "main" branch points to

Step 2: GET /manifest?head=<remote_head>
        → Get the full list of all object hashes reachable from that commit

Step 3: compute_missing_objects(local_store, remote_hashes)
        → Filter down to just the hashes we don't already have

Step 4: For each missing hash:
            GET /objects/<hash>
            → Download the raw bytes
            → Write to local object store (content-addressed, so hash is verified)

Step 5: Update local branch ref to point to the remote's HEAD
```

#### Visual: A Complete Sync

```
┌─────────────┐                        ┌─────────────┐
│  Client      │                        │  Server      │
│  (wants to   │                        │  (has 3      │
│   catch up)  │                        │   commits)   │
└──────┬──────┘                        └──────┬──────┘
       │                                       │
       │  1. GET /refs                         │
       │──────────────────────────────────────▶│
       │  {"main": "abc123"}                   │
       │◀──────────────────────────────────────│
       │                                       │
       │  2. GET /manifest?head=abc123         │
       │──────────────────────────────────────▶│
       │  ["abc123","def456","789aaa",         │
       │   "ccc333","ddd444","eee555"]         │
       │◀──────────────────────────────────────│
       │                                       │
       │  3. (Client checks local store)       │
       │     I already have: eee555, ddd444,   │
       │                     ccc333            │
       │     I'm missing:   abc123, def456,    │
       │                    789aaa             │
       │                                       │
       │  4. GET /objects/abc123               │
       │──────────────────────────────────────▶│
       │  (raw commit bytes)                   │
       │◀──────────────────────────────────────│
       │                                       │
       │  GET /objects/def456                  │
       │──────────────────────────────────────▶│
       │  (raw tree bytes)                     │
       │◀──────────────────────────────────────│
       │                                       │
       │  GET /objects/789aaa                  │
       │──────────────────────────────────────▶│
       │  (raw blob bytes — the big one!)      │
       │◀──────────────────────────────────────│
       │                                       │
       │  5. Update local ref:                 │
       │     main → abc123                     │
       │                                       │
       ▼                                       ▼
  ✓ Client is now synced. 
  Only 3 objects transferred instead of 6.
```

### Crash Safety During Sync

The problem statement requires that an interrupted sync must leave both peers in a recoverable state. Our design achieves this through two properties:

1. **Content-addressed writes are idempotent**: Writing the same object twice is a no-op (the hash already exists). So if the sync crashes after downloading 2 of 3 objects, those 2 are safely stored. On resume, `compute_missing_objects` will report only 1 remaining.

2. **Atomic writes via `os.replace()`**: Each object is first written to a temporary file, flushed to disk with `fsync`, then atomically renamed into place via `os.replace()`. If the process crashes mid-write, the temp file is simply abandoned — it never corrupts the object store.

3. **Ref update is last**: The local branch ref is only updated *after* all objects are successfully transferred. If the sync crashes before step 5, the local ref still points to the old (valid) commit. The repo is always in a consistent state.

---

## 4. How They Fit Together

Here's how all four modules of SynapseFS form a complete pipeline:

```
┌─────────────────────────────────────────────────────────┐
│                    SynapseFS Pipeline                    │
│                                                          │
│  ┌──────────────┐   ┌───────────────┐   ┌────────────┐ │
│  │ 1. Alignment  │──▶│ 2. VCS Store  │──▶│ 3. Mount   │ │
│  │    Engine     │   │ (Merkle DAG)  │   │  (FUSE)    │ │
│  │               │   │               │   │            │ │
│  │ Finds neuron  │   │ Stores diffs  │   │ Serves     │ │
│  │ correspondence│   │ as content-   │   │ tensors    │ │
│  │ & compresses  │   │ addressed     │   │ on demand  │ │
│  │ residuals     │   │ blobs         │   │ to PyTorch │ │
│  └──────────────┘   └───────┬───────┘   └────────────┘ │
│                              │                           │
│                              ▼                           │
│                     ┌───────────────┐                    │
│                     │ 4. Networking │                    │
│                     │ (Peer Sync)   │                    │
│                     │               │                    │
│                     │ Transfers only│                    │
│                     │ missing blocks│                    │
│                     │ between peers │                    │
│                     └───────────────┘                    │
└─────────────────────────────────────────────────────────┘
```

**A typical workflow:**

1. **Researcher A** fine-tunes a model and runs `synapse commit`. The alignment engine compresses the checkpoint down to a tiny diff. The VCS stores it as a content-addressed blob in the Merkle DAG.

2. **Researcher B** runs `synapse pull` from A's server. The networking layer identifies that B already has the base checkpoint and only transfers the small diff blob.

3. **Researcher B** runs `synapse mount main /mnt/model`. The FUSE daemon reconstructs the checkpoint on-the-fly. PyTorch's `load_file("/mnt/model/model.safetensors")` works as if the full file existed — but it's being synthesized from base + diff in real time.

---

## 5. File-by-File Reference

| File | Module | Purpose |
|---|---|---|
| [`fuse_mount.py`](file:///c:/Users/aryam/OneDrive/Documents/SynapseFS_prototype/synapsefs/mount/fuse_mount.py) | Mount | FUSE operations: `getattr`, `readdir`, `open`, `read`, `release` |
| [`virtual_reader.py`](file:///c:/Users/aryam/OneDrive/Documents/SynapseFS_prototype/synapsefs/mount/virtual_reader.py) | Mount | On-demand tensor reconstruction with LRU cache and per-tensor locking |
| [`sync.py`](file:///c:/Users/aryam/OneDrive/Documents/SynapseFS_prototype/synapsefs/net/sync.py) | Network | HTTP server (3 endpoints) + client (`fetch()` with 5-step protocol) |
| [`protocol.py`](file:///c:/Users/aryam/OneDrive/Documents/SynapseFS_prototype/synapsefs/net/protocol.py) | Network | DAG traversal (`collect_reachable_objects`) + diff logic (`compute_missing_objects`) |
| [`storage.py`](file:///c:/Users/aryam/OneDrive/Documents/SynapseFS_prototype/synapsefs/vcs/storage.py) | VCS | Atomic, crash-safe content-addressed writes with `fsync` + `os.replace()` |
| [`safetensors_stream.py`](file:///c:/Users/aryam/OneDrive/Documents/SynapseFS_prototype/synapsefs/io/safetensors_stream.py) | IO | Memory-mapped lazy reader for `.safetensors` files |

---

> **Key takeaway:** The mount layer makes stored diffs *invisible* to ML tools — they see normal files. The networking layer makes sync *efficient* — only missing pieces are transferred. Together, they close the loop on a version control system where multi-gigabyte checkpoints feel lightweight.

---

## 6. Practical Examples: The Mount (FUSE)

### Example 1: Mounting a Checkpoint and Loading with PyTorch

This is the intended user experience — the FUSE mount runs as a background daemon, and PyTorch's standard loading functions work against it with zero modifications.

```python
# ── Terminal 1: Start the mount daemon ──
# This blocks the terminal (runs in the foreground for debugging).
# In production you'd run it as a background process.

from synapsefs.mount.fuse_mount import mount_synapsefs

# Arguments:
#   repo_dir         = path to your SynapseFS repository
#   commit_or_branch = which version to expose ("main", or a commit hash)
#   mount_point      = empty directory where virtual files will appear
mount_synapsefs(
    repo_dir="/home/user/my_model_repo",
    commit_or_branch="main",
    mount_point="/mnt/synapse_model",
    foreground=True   # set False to daemonize
)
```

```python
# ── Terminal 2: Load the model with standard PyTorch ──
# PyTorch has NO IDEA it's reading from a virtual filesystem.
# It thinks /mnt/synapse_model/model.safetensors is a normal file.

from safetensors.torch import load_file

# This triggers FUSE read() calls under the hood:
#   1. PyTorch opens the file → FUSE calls our open()
#   2. PyTorch reads the header → FUSE calls our read(offset=0, size=...)
#      → VirtualSafetensorsReader returns the precomputed header bytes
#   3. PyTorch mmaps tensor data → FUSE calls our read(offset=..., size=...)
#      → VirtualSafetensorsReader decompresses the tensor on the fly
state_dict = load_file("/mnt/synapse_model/model.safetensors")

# Use it exactly like any other state dict
print(state_dict.keys())
print(state_dict["layers.0.weight"].shape)
print(state_dict["layers.0.weight"].dtype)  # torch.float16
```

### Example 2: Using the VirtualSafetensorsReader Directly (No FUSE Needed)

If you're on Windows or don't have FUSE installed, you can use the `VirtualSafetensorsReader` directly in Python. This is what the FUSE layer calls internally.

```python
import struct
import json
from synapsefs.vcs.vcs import SynapseVCS
from synapsefs.mount.virtual_reader import VirtualSafetensorsReader

# Open a SynapseFS repository
vcs = SynapseVCS("/path/to/repo")

# Get the commit we want to read
commit_hash = vcs.get_branch("main")
commit = vcs.store.load_commit(commit_hash)
tree = vcs.store.load_tree(commit.tree_hash)

# Pick a file from the tree
filename = "model.safetensors"
entry = tree.entries[filename]

if entry.blob_type == "full":
    # Simple case: the blob IS the full .safetensors file
    blob_data = vcs.backend.read(entry.hash)
    reader = VirtualSafetensorsReader("", full_blob_bytes=blob_data)
else:
    # Diff case: we need to reconstruct from base + syndiff
    # (The FUSE layer does this automatically in _init_virtual_readers)
    print("This entry is a syndiff — see fuse_mount.py for reconstruction setup")

# Now we can read arbitrary byte ranges, exactly like a file:
header_bytes = reader.read(offset=0, size=1024)     # read first 1 KB (header)
middle_bytes = reader.read(offset=50000, size=4096)  # read 4 KB from the middle
total_size = reader.total_size                        # the virtual file's total size

print(f"Virtual file size: {total_size:,} bytes")
print(f"First 8 bytes (header length): {header_bytes[:8].hex()}")
```

### Example 3: Checking What Files a Commit Contains

```python
from synapsefs.vcs.vcs import SynapseVCS

vcs = SynapseVCS("/path/to/repo")

# List all files in the latest commit on "main"
commit_hash = vcs.get_branch("main")
commit = vcs.store.load_commit(commit_hash)
tree = vcs.store.load_tree(commit.tree_hash)

print("Files in this commit:")
for filename, entry in tree.entries.items():
    blob_size = len(vcs.backend.read(entry.hash))
    print(f"  {filename}")
    print(f"    blob type: {entry.blob_type}")  # "full" or "syndiff"
    print(f"    hash:      {entry.hash[:16]}...")
    print(f"    stored as: {blob_size:,} bytes")
```

---

## 7. Practical Examples: Networking (Peer Sync)

### Example 1: Starting a Sync Server

```python
import threading
from synapsefs.net.sync import SynapsePeerServer

# Create a server that serves objects from your local repository.
# Any other SynapseFS client can connect and pull missing objects.
server = SynapsePeerServer(
    server_address=("0.0.0.0", 8765),  # listen on all interfaces, port 8765
    repo_dir="/home/user/my_model_repo"
)

print(f"SynapseFS peer server listening on port 8765...")
print(f"Other peers can sync with: synapse pull http://<your-ip>:8765")

# This blocks forever (serves requests until you Ctrl+C):
server.serve_forever()

# Or run it in a background thread:
# t = threading.Thread(target=server.serve_forever, daemon=True)
# t.start()
```

### Example 2: Pulling from a Remote Peer

```python
from synapsefs.net.sync import SynapseSyncClient

# Point the client at your LOCAL repository (where data will be stored)
client = SynapseSyncClient(local_repo_dir="/home/user/local_repo")

# Pull the "main" branch from a remote peer
result = client.fetch(
    remote_url="http://192.168.1.42:8765",  # the server from Example 1
    branch="main"
)

# The result dict tells you exactly what happened:
print(f"Remote HEAD commit: {result['remote_head'][:16]}...")
print(f"Total objects in remote history: {result['total_objects']}")
print(f"Objects we downloaded (missing locally): {result['transferred_objects']}")
print(f"Bytes transferred: {result['transferred_bytes']:,}")

# If you pull again immediately, nothing is transferred:
result2 = client.fetch("http://192.168.1.42:8765", branch="main")
assert result2["transferred_objects"] == 0  # already synced!
print("Second pull: 0 objects transferred (already up to date)")
```

### Example 3: Full Two-Peer Sync Script

This is a self-contained script that creates two repos, commits to one, syncs to the other, and verifies the result. Useful for testing.

```python
"""
Complete peer sync demo.
Creates server + client repos, commits a checkpoint on the server,
syncs to the client, and verifies the data arrived intact.
"""
import os
import shutil
import tempfile
import threading
from synapsefs.vcs.vcs import SynapseVCS
from synapsefs.net.sync import SynapsePeerServer, SynapseSyncClient

# ── Setup: create two temporary repositories ──
server_dir = tempfile.mkdtemp(prefix="synapse_server_")
client_dir = tempfile.mkdtemp(prefix="synapse_client_")

try:
    # 1. Initialize server repo and commit a checkpoint
    server_vcs = SynapseVCS.init(server_dir)
    checkpoint_path = os.path.join(server_dir, "model.safetensors")

    # (In real usage, this would be your actual model checkpoint)
    shutil.copy("tests/fixtures/mlp_small/mlp_small_base.safetensors", checkpoint_path)
    commit_hash = server_vcs.commit([checkpoint_path], "initial model v1.0")
    print(f"[Server] Committed: {commit_hash[:16]}...")

    # 2. Start the server on a random port
    server = SynapsePeerServer(("127.0.0.1", 0), server_dir)
    port = server.server_address[1]
    print(f"[Server] Listening on port {port}")

    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()

    # 3. Initialize client repo and pull
    client_vcs = SynapseVCS.init(client_dir)
    client = SynapseSyncClient(client_dir)

    result = client.fetch(f"http://127.0.0.1:{port}", branch="main")
    print(f"[Client] Fetched {result['transferred_objects']} objects "
          f"({result['transferred_bytes']:,} bytes)")

    # 4. Verify: client's main branch should point to same commit
    client_head = client_vcs.get_branch("main")
    assert client_head == commit_hash, "Heads don't match!"
    print(f"[Client] HEAD matches server: {client_head[:16]}...")

    # 5. Verify: checkout the model and compare hashes
    import hashlib
    def sha256(path):
        h = hashlib.sha256()
        with open(path, "rb") as f:
            while chunk := f.read(65536):
                h.update(chunk)
        return h.hexdigest()

    out_dir = os.path.join(client_dir, "checkout")
    os.makedirs(out_dir)
    client_vcs.checkout("main", output_dir=out_dir)

    original_hash = sha256(checkpoint_path)
    restored_hash = sha256(os.path.join(out_dir, "model.safetensors"))
    assert original_hash == restored_hash, "Checkpoint corrupted during sync!"
    print(f"[Verify] Byte-identical! SHA256: {original_hash[:16]}...")

    # 6. Second sync should transfer nothing
    result2 = client.fetch(f"http://127.0.0.1:{port}", branch="main")
    print(f"[Client] Second fetch: {result2['transferred_objects']} objects (expected 0)")

    server.shutdown()
    print("\n✓ Full peer sync test passed!")

finally:
    shutil.rmtree(server_dir, ignore_errors=True)
    shutil.rmtree(client_dir, ignore_errors=True)
```

### Example 4: Querying a Server's Endpoints Manually (with curl or Python)

You can interact with the server's HTTP API directly for debugging:

```python
import json
import urllib.request

server_url = "http://127.0.0.1:8765"

# ── 1. List all branches and their HEAD commits ──
with urllib.request.urlopen(f"{server_url}/refs") as resp:
    refs = json.loads(resp.read())
    print("Branches:", json.dumps(refs, indent=2))
    # Output: {"main": "a1b2c3d4...", "experiment": "e5f6a7b8..."}

# ── 2. Get the full object manifest for a branch ──
head = refs["main"]
with urllib.request.urlopen(f"{server_url}/manifest?head={head}") as resp:
    all_hashes = json.loads(resp.read())
    print(f"Total reachable objects from HEAD: {len(all_hashes)}")
    for h in all_hashes[:5]:
        print(f"  {h[:16]}...")

# ── 3. Download a specific object by hash ──
obj_hash = all_hashes[0]
with urllib.request.urlopen(f"{server_url}/objects/{obj_hash}") as resp:
    raw_data = resp.read()
    print(f"Object {obj_hash[:16]}... is {len(raw_data):,} bytes")
```

Or equivalently with `curl` from the terminal:

```bash
# List branches
curl http://127.0.0.1:8765/refs

# Get manifest
curl "http://127.0.0.1:8765/manifest?head=a1b2c3d4..."

# Download a specific object (binary)
curl -o object.bin http://127.0.0.1:8765/objects/a1b2c3d4...
```

---

> **Tip:** All of these examples work with the existing codebase. The mount examples require Linux with `fusepy` installed (`pip install fusepy`). The networking examples work on any OS since they only use Python's built-in `http.server` and `urllib`.

---

## Appendix: Recommended Reading

If you are new to systems programming, these concepts can feel overwhelming at first. Here are some excellent introductory resources to help build your intuition:

### 1. FUSE (Filesystem in Userspace)
* **What it is:** A way to write your own filesystem without modifying the operating system kernel.
* **Simplest Conceptual Explanation:** [Explain like I'm 5: What is FUSE?](https://superuser.com/questions/468884/what-is-fuse-and-how-does-it-work) — A great StackExchange thread that uses real-world analogies to explain what FUSE is actually doing.
* **Introductory Video:** [FUSE (Filesystem in Userspace) Explained in 3 Minutes](https://www.youtube.com/results?search_query=FUSE+filesystem+explained) — A quick visual explanation of how the kernel talks to your userspace program.
* **Introductory Python Read:** [Writing a FUSE Filesystem in Python](https://www.stavros.io/posts/python-fuse-filesystem/) — A fantastic, beginner-friendly tutorial showing how to build a basic FUSE filesystem step-by-step using Python.
* **Documentation:** The [fusepy GitHub repository](https://github.com/fusepy/fusepy) contains several small, readable examples (like a memory-backed filesystem).

### 2. POSIX (Portable Operating System Interface)
* **What it is:** The set of standard system calls (like `open`, `read`, `write`, `stat`) that all Unix-like operating systems (Linux, macOS) agree to support.
* **Introductory Read:** [What is POSIX?](https://www.howtogeek.com/411933/what-is-posix/) — A high-level explanation of what POSIX compliance means and why it matters for compatibility.
* **Deep Dive:** Look up the man pages for specific syscalls (e.g., type `man 2 open` or `man 2 read` in a Linux terminal) to see exactly what the OS expects a filesystem to do.

### 3. mmap (Memory-Mapped I/O)
* **What it is:** A trick to make a file on disk look like an array of bytes in RAM. The OS loads parts of the file into memory only when you try to read them (page faults).
* **Introductory Read:** [Python mmap documentation](https://docs.python.org/3/library/mmap.html) — The official docs provide good examples of how it's used in Python.
* **Conceptual Video:** Search YouTube for "mmap explained" or "Virtual Memory and Page Faults" to understand how the OS manages swapping disk data into RAM.

### 4. Content-Addressable Storage (CAS) & Merkle DAGs
* **What it is:** Storing data where the filename/ID is a cryptographic hash of the content itself. Merkle DAGs link these hashes together to form verifiable trees (like Git commits).
* **Introductory Read:** [Git Internals - Git Objects](https://git-scm.com/book/en/v2/Git-Internals-Git-Objects) — The official Git book has a brilliant chapter explaining exactly how Git uses content addressing for commits, trees, and blobs. SynapseFS uses an almost identical model.
* **Broader Context:** [How IPFS Works](https://docs.ipfs.tech/concepts/how-ipfs-works/) — IPFS is built entirely on Merkle DAGs and CAS, and their documentation does a great job explaining the concepts visually.

### 5. General Systems Intuition (Great for Teaching!)
If you are explaining these concepts to a complete beginner, it helps to step back and cover the foundational ideas before getting into FUSE or Merkle trees:

* **User Space vs. Kernel Space:**
  * **Analogy:** The Kernel is the kitchen staff at a restaurant (handling the raw hardware/ingredients). User Space is the dining room where the customers (applications like PyTorch) sit. FUSE allows a customer in the dining room to pretend to be part of the kitchen staff.
  * **Video:** [User Space vs Kernel Space Explained](https://www.youtube.com/results?search_query=user+space+vs+kernel+space+explained) (Search for short, 2-minute whiteboard videos).
* **Virtual Memory (The illusion of infinite RAM):**
  * **Analogy:** Your RAM is your physical desk. Your hard drive is a massive filing cabinet. When PyTorch "mmaps" a 14GB file, the OS just places the *index* of the filing cabinet on the desk. When PyTorch actually needs a tensor, the OS acts as an assistant, running to the cabinet (page fault), grabbing the specific folder, and putting it on the desk.
  * **Video:** [Virtual Memory Explained](https://www.youtube.com/results?search_query=virtual+memory+explained+simply) (Look for computer science 101 or Crash Course Computer Science videos).
* **Delta Compression (How diffs work):**
  * **Analogy:** Instead of saving a new 100-page book every time you fix a typo, you keep the original book and just write a sticky note saying: "On page 42, change 'teh' to 'the'." The sticky note is the diff! SynapseFS is just doing this with massive mathematical matrices instead of words.
  * **Video:** [How Git works under the hood (Delta Compression)](https://www.youtube.com/results?search_query=git+delta+compression+explained).

