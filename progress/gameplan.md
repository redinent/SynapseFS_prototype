# SynapseFS Implementation Gameplan & Execution Roadmap

**Target Deadline:** September 2, 2026, 22:00 hrs IST  
**Current Date:** August 28, 2026, 23:00 hrs IST  
**Remaining Window:** ~95 working hours (4.5 days)

---

## 1. The Single Highest-Risk Item

> [!CAUTION]
> **Module 3: Transparent POSIX Virtual Mount (Zero Pre-materialization FUSE Daemon with on-demand chunk decompression upon `read()` / `mmap()`)**
> 
> **Why it is high-risk:**
> 1. FUSE implementations in Python (`pyfuse3` / `fusepy`) are notorious for kernel-level page-cache deadlocks, GIL contention, and signal-handling issues when ML loaders (`safetensors.torch.load_file`) execute multi-threaded `mmap` reads.
> 2. The Problem Statement strictly forbids dumping a temporary reconstructed file to disk upon mounting (*"Strictly No Pre-materialization"*).
> 3. If a 4KB `read()` at offset $X$ requires decompressing the entire 2GB tensor, throughput will stall. To achieve $< 100\text{ms}$ first-token latency, the FUSE layer must map byte offsets directly to 64KB FM++ chunk offsets and decompress only the touched chunks dynamically in RAM.

---

## 2. Dependency Architecture

```
[Module 1: Alignment & Compression Engine] (100% Core Complete)
                     │
                     ▼
[Module 2: Verifiable Storage & Merkle VCS] (Needs 3-Way Merge & Hardening)
                     │
         ┌───────────┴───────────┐
         ▼                       ▼
[Module 3: FUSE Mount]   [Module 4: Peer Sync]
(Depends on Chunk Index)  (Depends on Merkle DAG)
         │                       │
         └───────────┬───────────┘
                     ▼
[Final Integration: 7B Benchmark & Consistency Verification]
```

---

## 3. Concrete, Ordered Execution Sequence

### Phase 1: Module 1 Polish & Module 2 VCS Hardening (Aug 29 — Day 1)
*Goal: Solidify the storage foundation and ensure complete commit/checkout integration before building higher layers.*

1. **Step 1.1 — ResNet Multi-Branch Permutation Locking (`topology.py`)**:
   - Add multi-branch DAG traversal in `infer_permutation_groups` so that residual skip shortcuts (`downsample`) and main residual blocks share identical group IDs.
2. **Step 1.2 — AOT C++ Extension Build (`setup.py`)**:
   - Bind `synapsefs/core/csrc/range_coder.cpp` into `setup.py` using `torch.utils.cpp_extension.CppExtension` so `pip install -e .` compiles native `.so` binaries ahead of time.
3. **Step 1.3 — Complete Merkle DAG 3-Way Merge (`vcs.py`)**:
   - Implement lowest common ancestor (LCA) `merge_base` traversal.
   - Implement 3-way tree reconciliation: auto-merge non-conflicting blob additions; raise clean conflict errors on divergent edits.
4. **Step 1.4 — Atomic Crash Recovery Verification (`storage.py`)**:
   - Write automated test injecting `kill -9` / unhandled exceptions during commit writes to prove uncommitted refs roll back cleanly without repository corruption.
5. **Step 1.5 — End-to-End VCS & `.syndiff` Test Suite**:
   - Write integration tests verifying commits of real `.safetensors` checkpoints, branch switching, and historical checkouts.

---

### Phase 2: Module 3 — Transparent Filesystem Access Layer (Aug 30 – Aug 31 — Days 2–3)
*Goal: Expose committed checkpoints as read-only virtual `.safetensors` files with zero pre-materialization.*

1. **Step 2.1 — Chunk Index Header in `.syndiff` (`artifact.py`)**:
   - Add a chunk offset lookup table in the `.syndiff` container mapping uncompressed tensor byte intervals `[start, end]` to compressed 64KB FM++ chunk offsets.
2. **Step 2.2 — FUSE Virtual Mount Daemon (`synapsefs/mount/`)**:
   - Implement read-only POSIX FUSE filesystem supporting `getattr`, `open`, `read`, `stat`, `readdir`.
   - Expose committed checkpoint trees as virtual `.safetensors` files matching their exact original byte length.
3. **Step 2.3 — Dynamic On-Demand Chunk Decompressor**:
   - In FUSE `read(path, offset, size)` handler:
     1. Read header metadata from memory.
     2. Identify which 64KB FM++ chunks intersect `[offset, offset + size]`.
     3. Fetch base tensor bytes + decompress only the intersected delta chunks in RAM.
     4. Apply permutation slice and return raw bytes directly to the kernel buffer.
4. **Step 2.4 — Compatibility & Concurrency Harness**:
   - Test `safetensors.torch.load_file(mount_path)` and `transformers.AutoModel.from_pretrained(mount_path)` directly against the mount.
   - Run multi-process concurrent readers with cold OS page cache (`sync; echo 3 > /proc/sys/vm/drop_caches`).

---

### Phase 3: Module 4 — Distributed Peer Synchronization (Sept 1 — Day 4)
*Goal: Enable bandwidth-efficient peer-to-peer sync transferring only missing Merkle blocks.*

1. **Step 3.1 — Merkle DAG Difference Protocol (`synapsefs/net/`)**:
   - Implement graph traversal identifying missing content-addressed objects (`.syndiff` blobs, tree nodes, commit objects) between local and remote ref heads.
2. **Step 3.2 — Lightweight Sync Transport Server & Client**:
   - Implement pure-Python HTTP/gRPC transport daemon streaming requested blob hashes.
3. **Step 3.3 — Interrupted Sync Resume & Rollback Tests**:
   - Add atomic chunk staging: remote blobs are written to `tmp/` and atomically linked to `objects/` upon SHA256 receipt.
   - Test interrupted network drops and verify resume transfers only missing objects without corrupting existing history.

---

### Phase 4: Full-Scale Validation & Submission Freeze (Sept 2 — Day 5)
*Goal: Final end-to-end verification against the grading rubric before the 22:00 hrs deadline.*

1. **Step 4.1 — Multi-Gigabyte 7B Model Benchmark**:
   - Benchmark alignment, compression, commit, FUSE mount, and peer sync on a full-scale 7B parameter checkpoint fixture within 16GB RAM limit.
2. **Step 4.2 — Consistency Verification (PS Clause 53–54)**:
   - Assert `checkout_bytes == mount_read_bytes` down to identical SHA256 checksums across all architectures.
3. **Step 4.3 — Clean Environment Reproduction & Documentation Freeze**:
   - Run complete test suite in a fresh environment.
   - Freeze code and commit history prior to 22:00 hrs.
