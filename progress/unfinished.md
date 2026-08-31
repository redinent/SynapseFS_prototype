# Unfinished, Partial & Pending Implementations

**Audit Date:** August 28, 2026  
**Auditor Policy:** Zero sugarcoating. No rounding up. All partial, unverified, or stubbed items across SynapseFS (Modules 1 through 4) are itemized below.

> **Correction (31 August 2026).** The status column below is stale and, in places,
> factually wrong. It was written on 28 August 2026 and never updated. Specifically:
>
> * **Module 3 is not "Not Started (0%)".** The FUSE layer exists, mounts through a real
>   kernel FUSE mount, serves `read()` and `mmap()` byte-exactly for both full-blob and
>   delta commits, survives 8 concurrent readers, and writes **0 bytes** to disk at mount
>   time. Measurements: [docs/benchmark_results.md](../docs/benchmark_results.md) §5.
> * **Module 4 is not "Not Started (0%)".** Content-addressed block diffing, differential
>   transfer, interrupted-sync resume, receipt-time hash verification and `push` all exist
>   and are exercised by `tests/test_audit_fixes.py`. Measurements: §7 of the same file.
> * The **AOT C++ build** row is done: `pip install -e .` compiles the extension ahead of
>   time (no JIT on first use).
> * The **3-way merge** row is done, with a documented policy and `--ours`/`--theirs`
>   resolution: [docs/merge_policy.md](../docs/merge_policy.md).
> * The **crash-recovery fault-injection** row is done; SIGKILL injection at five commit
>   phases never corrupted the repository (see docs/prototype_audit.md §5).
>
> What remains genuinely open is listed in
> [docs/benchmark_results.md](../docs/benchmark_results.md) § "Still open". Chiefly: no
> 7B-scale fixture has been run, and no CUDA device was available on any host used so far,
> so every GPU claim is unverified.

---


## 1. Module 1: Alignment & Compression Engine Gaps

| PS Requirement | Area | Current Status | Specific Missing Functionality / Technical Gap |
| :---: | :--- | :---: | :--- |
| **1.b / 1.c** | Multi-Branch ResNet Skip-Connection Permutation Locking | **Partially Done** | `infer_permutation_groups` currently maps sequential Linear and Conv2D $\to$ BatchNorm chains. In multi-branch ResNet residual blocks with shortcut additions $y = x + F(x)$ and $1 \times 1$ downsampling convolutions, the topology parser must explicitly lock the shortcut output channel permutation ID to the residual stream identity to avoid breaking elementwise addition. |
| **1.i** | Full 7B Multi-Gigabyte Checkpoint Benchmark | **Written but Untested at 7B Scale** | `align_models_pcd_streaming` and `LazySafetensorsReader` are architecturally $O(1)$ memory-bounded and verified on local reference checkpoints and synthetic fixtures. However, an end-to-end benchmark on an actual multi-gigabyte 7B parameter checkpoint fixture downloaded to disk has not yet been executed. |
| **Build** | Ahead-of-Time (AOT) C++ Extension Compilation | **Partially Done** | `range_coder.cpp` currently compiles on first execution via PyTorch's JIT extension loader (`torch.utils.cpp_extension.load`). It should be bound into `setup.py` / `pyproject.toml` so `pip install -e .` compiles the native binary ahead of time. |

---

## 2. Module 2: Verifiable Storage & Lineage (VCS) Gaps

| PS Requirement | Area | Current Status | Specific Missing Functionality / Technical Gap |
| :---: | :--- | :---: | :--- |
| **2.g** | 3-Way Branch Merge Reconciler | **Partially Done / Stubbed** | `synapsefs/vcs/vcs.py` supports fast-forward branch updates, but true 3-way Merkle DAG merge reconciliation (finding the lowest common ancestor `merge_base` and resolving divergent checkpoint trees) is not fully implemented or tested. |
| **2.h** | Mid-Write Crash Recovery & Integrity Rollback | **Written but Unverified** | `LocalAtomicStorage` uses atomic tempfile writes and `os.fsync`. However, there is no automated fault-injection test (e.g. killing the process mid-commit) asserting that the repository cleanly rolls back uncommitted refs without leaving orphaned or corrupt blobs. |
| **2.e / 2.f** | End-to-End VCS Branching & Checkout Tests with `.syndiff` | **Partially Done** | `synapsefs/vcs/vcs.py` integrates with `create_diff_artifact` and `apply_diff_artifact`, but lacks dedicated integration tests verifying a multi-branch commit graph with recursive `.syndiff` checkout. |

---

## 3. Module 3: Transparent Filesystem Access Layer (FUSE) Gaps

| PS Requirement | Area | Current Status | Specific Missing Functionality / Technical Gap |
| :---: | :--- | :---: | :--- |
| **3.a – 3.c** | POSIX Virtual Mount Daemon | **Not Started (0%)** | No FUSE filesystem layer exists in the repository. Need to implement a POSIX read-only filesystem (via `pyfuse3`, `fusepy`, or a native C/Rust daemon) exposing committed checkpoints as virtual `.safetensors` files. |
| **3.d – 3.e** | Zero Pre-materialization On-the-Fly Dynamic Reconstructor | **Not Started (0%)** | Must dynamically decompress requested tensor chunk offsets in RAM/VRAM upon `read()` / `mmap()` page faults without dumping full temporary `.safetensors` files to disk. |
| **3.f** | Concurrent Reader Stress Harness | **Not Started (0%)** | Need a multi-process test verifying that `safetensors.torch.load_file` and `transformers.AutoModel.from_pretrained` execute concurrently on the virtual mount without race conditions or page cache corruption. |

---

## 4. Module 4: Distributed Peer Synchronization Gaps

| PS Requirement | Area | Current Status | Specific Missing Functionality / Technical Gap |
| :---: | :--- | :---: | :--- |
| **4.a – 4.c** | Content-Addressed Block-Diffing Protocol | **Not Started (0%)** | No networking daemon exists. Need to implement a lightweight transport service (HTTP or gRPC) that traverses the Merkle DAG between two peers, identifies missing content-addressed objects (`.syndiff` and full blobs), and transfers only missing blocks. |
| **4.b** | Interrupted Transfer Resume Protocol | **Not Started (0%)** | Need an atomic chunk receipt verification mechanism ensuring that an interrupted peer sync resumes without re-transmitting already-received blocks. |
