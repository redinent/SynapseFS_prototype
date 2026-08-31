# SynapseFS Prototype — Implementation & Correctness Audit

> **This document is an archival snapshot, kept for traceability (finding IDs C1–C5,
> H1–H6, M1–M10, L1–L8 are cited by later docs).** It is not current, including its own
> "Status update" banner just below, which itself predates the final fix pass. For the
> current, correct status of every finding, see
> [`../docs/benchmark_results.md`](benchmark_results.md) §12 ("Summary against the
> audit's findings"); for the current architecture and results overview, see
> [`../documentation.md`](../documentation.md).

**Audit date:** 31 August 2026
**Auditor policy:** Nothing is marked ✅ unless code *and* an executed test prove it. All claims below were verified by running code in this repository; every experiment is reproducible from the commands given in §3.
**Scope:** Audit only. No production code was modified. Module 4 was **not** implemented.

> **Status update (31 Aug 2026).** A follow-up change addressed part of this audit. Verified
> status of each affected finding, stated precisely:
>
> | Finding | Status | Detail |
> |---|---|---|
> | **C1** mount returns `memoryview` | **fixed** | `read()` now coerces to `bytes`; real-FUSE reads and `mmap` verified byte-exact |
> | **C2** C++ codecs reject `memoryview` | **fixed at the call site only** | the mount converts at point of use; the pybind11 signatures still reject `memoryview`, so any other caller passing one still gets `TypeError` |
> | **C3** mount pre-materializes the base | **fixed for anchored repositories** (0 bytes at mount, verified to 1 GB) | legacy parent-chained repos at depth ≥ 2 *still* materialize the base; retained deliberately for backward compatibility, now with a warning. Re-committing re-anchors the file |
> | **M7** `compression_method` ignored | **fixed** | verified by mounting a non-`fmpp` (lzma) artifact byte-exactly |
> | **M3** linear chain-depth cost | **resolved for new commits** | anchored deltas give depth 1 always; checkout time flat (0.035 s → 0.044 s over 16 commits). Existing legacy repos keep their depth until re-committed |
> | **H2** 0.40 gate passes unaligned pairs | **consequence mitigated, cause unchanged** | the correlation gate is untouched, but `ANCHOR_RATIO_THRESHOLD` now prevents storing a "delta" larger than the checkpoint |
> | **C4** whole-blob RAM buffering | **partially improved** | the full-blob write path still does `save_blob(f.read())`; commit no longer *additionally* loads a whole base blob into RAM via `_checkout_file` |
> | **M5** orphaned `tmp/` files | **partially improved** | commit no longer creates a base temp copy; SIGKILL injection now leaves 0 orphans at all five phases (was 1 at two phases). No GC still exists |
>
> The consistency requirement now passes and `pytest tests/` is green at 50 passed (was 20 passed
> / 1 failed). Implementation and measurements:
> [storage_and_mount_design.md](storage_and_mount_design.md).
>
> Everything else below stands as written — notably **C5** (unverified sync receipts), **H1**
> (conv→flatten→linear), **H3/H4** (CLI), **H5** (`zlib`), **H6** (`config.json`), **M1** (int64)
> and **M2** (peak RSS during sustained reads).

> **Specification source.** `References/SynapseFS.pdf` **does not exist** in this repository (`References/` contains only `ByteGrouping`, `FM-Delta`, `gitrebasin` PDFs and the sample checkpoints). This audit therefore treats **`SynapseFS.md`** as authoritative. Note that `SynapseFS.md` is currently **uncommitted-modified** in git (`M SynapseFS.md`); the working copy carries a "New clarifications" section that materially changes scope:
> * *"mandatory fixtures will not contain ResNet-style skip connections, multi-branch graphs, add, or concatenation nodes. Supporting these remains optional."* → the ResNet shortcut-locking work is **optional**, not required.
> * *"Pools are free to decide their own merging policy. Make sure the policy is clearly documented."* → merge policy must be **documented**.
> These clarifications are used throughout this audit. If the graded PDF differs, re-check §4 and §5.

---

## 1. Executive Summary

The prototype is **substantially more complete than `progress/unfinished.md` claims** (that file says Modules 3 and 4 are "Not Started (0%)"; both are in fact largely implemented), but it is **broken end-to-end at exactly the places its own test suite does not reach.**

**The single most important finding:** the virtual filesystem — 25% of the grade — **does not work at all through a real FUSE mount.** Every `read()` returns `EIO`, and `mmap()` kills the reading process with `SIGBUS`. `safetensors.torch.load_file()` core-dumps. The cause is a trivial type error (a `memoryview` is returned where `bytes` is required), and the unit tests miss it because they call `ops.read()` directly in-process instead of going through FUSE. **With a 2-line type coercion applied in a harness only, the entire mount works perfectly** — correct SHA-256 for both full-blob and syndiff commits, working `mmap`, and 8 concurrent readers correct across 3 cold-cache trials. So Module 3's architecture is sound and the blocker is cheap to fix; it is currently just untested at the layer that matters.

**What is genuinely strong:**
* **Alignment on MLPs** is excellent: 100% permutation recovery both for a pure isomorphism and for fine-tuned-plus-permuted, with byte-exact reconstruction.
* **Byte-exact reconstruction** holds for fp16, bf16 and fp32, verified up to a 1 GB checkpoint.
* **Cryptographic integrity** is the best-executed module: six of seven tamper scenarios detected (the seventh, ref rollback, is explicitly out of scope per clause 2.c), verification streams at **1974 MB/s** with bounded memory, and **SIGKILL fault injection at five different phases never corrupted the repository**.
* **Peer sync block-diffing and resume actually work** (second pull transfers 0 objects; a half-seeded repo transfers only the missing half).

**What is materially wrong:**
1. 🔴 **Mount is non-functional** (`memoryview`/`bytes`), and the **consistency requirement test fails** as shipped.
2. 🔴 **Mounting pre-materializes the full base checkpoint to disk** (100% of checkpoint size, written into `.synapsefs/tmp/` *before any read*) — a direct violation of clause 3.e.
3. 🔴 **`commit()` loads whole checkpoints into RAM** (measured 122% of checkpoint size ⇒ **~16.7 GB extrapolated for a 7B fp16 model, over the 16 GB budget**).
4. 🔴 **Received sync objects are never hash-verified**, so a malicious peer's corrupted bytes are stored and the branch ref is advanced to a dangling commit.
5. 🟠 **CNNs with `flatten`** — i.e. the shape of the provided `cnn_sample_config.json` — are mis-aligned: residual **94%** instead of 28%.
6. 🟠 **5 of 12 required CLI subcommands are missing** and `synapse checkout` **crashes** (exit 1).

**Overall: Module 1 ⚠️, Module 2 ⚠️, Module 3 ❌, Module 4 ⚠️.** See §15.

---

## 2. Repository Architecture

```
input .safetensors ──> parser/topology.py ──> alignment/ ──> core/compression.py ──> core/artifact.py
                       (shapes from header)   (PCD+Hungarian)  (FM-Delta + range coder)   (.syndiff)
                                                                                              │
                                              ┌───────────────────────────────────────────────┤
                                              ▼                    ▼                          ▼
                                      vcs/ (Merkle DAG)    mount/ (FUSE)              net/ (peer sync)
```

| Path | Role | Verdict |
|---|---|---|
| `synapsefs/io/safetensors_stream.py` | `LazySafetensorsReader`: zero-dep mmap reader, shared by every module | Works; **3 copies per tensor read** and mmap residency inflate RSS (§4) |
| `synapsefs/parser/topology.py` | Infers permutation groups from tensor shapes/names | Correct for MLP; **breaks at conv→flatten→linear**; `config.json` ignored |
| `synapsefs/alignment/hungarian/align.py` | SciPy `linear_sum_assignment`, greedy fallback for N>1024 | Works |
| `synapsefs/alignment/engine.py` | PCD/SOBLAP, in-memory + streaming variants | Streaming variant correct; 100% recovery on MLP |
| `synapsefs/core/compression.py` | FM-Delta monotonic float→int map + codec dispatch | Lossless for fp16/bf16/fp32; **`zlib` fallback raises `NameError`** |
| `synapsefs/core/csrc/range_coder.cpp` | Chunk-parallel FM++ range coder, 64 KB chunks | Builds AOT and works; **rejects `memoryview`** |
| `synapsefs/core/artifact.py` | `.syndiff` container write/apply | Byte-exact; fails on schema/dtype divergence |
| `synapsefs/vcs/{vcs,storage,object_store,models}.py` | Merkle DAG, atomic CAS, commit/checkout/branch/merge/verify | Integrity excellent; **blob I/O not streaming** |
| `synapsefs/vcs/synapseclient.py` | CLI | 7/12 commands; `checkout` crashes; **zero test coverage** |
| `synapsefs/mount/{fuse_mount,virtual_reader}.py` | FUSE daemon + on-demand reconstructor | Sound design, **non-functional as shipped** |
| `synapsefs/net/{protocol,sync}.py` | Hand-rolled block diffing + HTTP peer | Diff/resume work; **no receipt verification**, pull-only |
| `synapsefs/vcs/stress_test.py` | — | **Orphaned**, never imported |

`.syndiff` layout: `b"SYNDIFF\x01"` │ `<Q` header length │ JSON header (`target_header_raw`, `permutations`, `tensor_entries`, `compression_method`, `metrics`) │ concatenated payloads in `tensor_entries` order. Parsed independently in three places (`core/artifact.py`, `mount/fuse_mount.py`, `tests/test_mount.py`).

**Design note — forward diffs.** The *oldest* checkpoint is stored full and each later commit is a `.syndiff` against its parent (`TreeEntry.base_commit`), so `_checkout_file` recurses down the chain. Measured cost is linear in depth (§5).

---

## 3. Test Results

Environment built for this audit (the repo had no runnable interpreter: `.venv` contained only `pip`):

```bash
.venv/bin/pip install numpy scipy
.venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch
.venv/bin/pip install pytest safetensors fusepy zstandard
.venv/bin/pip install -e . --no-build-isolation      # AOT-compiles the C++ extension
```

* Python **3.14.7**, torch **2.13.0+cpu**, safetensors 0.8.0, pytest 9.1.1, numpy 2.5.2, scipy 1.18.1, g++ 16.2.1
* **No CUDA** (CPU-only wheel) → all GPU/Tensor-Core claims are ❓ UNVERIFIED
* Host: 32 cores, 15 GB RAM, **real FUSE available** (`/dev/fuse`, `fusermount3`) → Module 3 was tested for real
* **Build works.** `pip install -e .` compiled `synapsefs/core/range_coder_ext.cpython-314-x86_64-linux-gnu.so` and it imports. The MSVC `/std:c++17` monkey-patch in `setup.py` is **dead code on Linux** — torch drives compilation through ninja (`[1/1] c++ … -O3 -std=c++17`), bypassing `CCompiler.compile` entirely. Harmless, but misleading.

### 3.1 `pytest tests/ --ignore=tests/test_suite.py -v`

```
20 passed, 1 failed
FAILED tests/test_consistency.py::test_checkout_vs_mount_byte_identity
  TypeError: decode_fmpp_cxx(): incompatible function arguments.
  Invoked with: <memory at 0x...>, [256]
```

The **only** failing pytest test is the PS **cross-cutting consistency requirement**.

### 3.2 `python tests/test_suite.py --generate`

```
Total: 18   Passed: 17   Failed: 1   Skipped: 0
FAIL compression_methods:
  NameError: name 'zlib' is not defined  (synapsefs/core/compression.py:182)
Compression ratio: 0.4165 (1740649 / 4179013 bytes) [method=fmpp]
Verification throughput: 1836.9 MB/s
```

`tests/test_suite.py` cannot be collected by pytest (its `test_*` functions take positional `(results, fixtures)` args), so it must be run directly.

### 3.3 Benchmarks

`benchmark_suite.py` prints hard-coded `[PASS - Well within budget]` / `Bit-Exact … 100.0% [PASS]` verdicts. Its own RAM figure comes from `ru_maxrss` on synthetic models ≤100 M params, so those PASS strings **do not** substantiate the 16 GB claim at 7B. See §4 for measured numbers.

---

## 4. Module 1 — Isomorphic Alignment Engine

### Verified correct

**Permutation recovery (clause 1.a/1.c/1.d)** — MLP 784→256→128→10, fp16, ground-truth permutations applied function-preservingly:

| Case | corr | L2 reduction | Recovery accuracy | Residual ratio | Byte-exact |
|---|---|---|---|---|---|
| identical (self-diff) | 1.0000 | 100% | — | 1.24% | ✅ |
| fine-tuned, no permutation | 1.0000 | 0% | — | 33.83% | ✅ |
| **permuted only (exact isomorphism)** | 1.0000 | 100% | **100% / 100%** | **1.24%** | ✅ |
| **fine-tuned + permuted (hardest)** | 1.0000 | 99.86% | **100% / 100%** | 33.83% | ✅ |

**Topology inference (1.b, partial)** — on `References/mlp_sample.safetensors` all 3 groups are correct and every tensor is covered, correctly binding `layers.N.weight` axis 0 ↔ its bias ↔ `layers.N+2.weight` axis 1.

**Byte-exactness (1.f) and dtype coverage** — fp16 ✅, bf16 ✅, fp32 ✅ (all SHA-256 identical), including at **1007 MB** scale. fp64 raises (not required by the PS).

**Unalignable detection (1.h)** — `UnalignableCheckpointsError` raised for unrelated checkpoints; `strict_alignable=True` is the default in `create_diff_artifact`.

**Self-sufficiency (1.g)** — permutations are stored in the container; reconstruction does not re-infer alignment.

### Partial / problematic

**🟠 conv → flatten → linear is not modelled.** `infer_permutation_groups` links a layer's output to the next layer's axis 1 only when `next_shape[1] == out_dim` (`topology.py:129`). After a flatten, the classifier's `in_features` is `channels × H × W`, so the test fails and the group is never linked. On `References/cnn_sample.safetensors`, group `layers.4.weight` (16 channels) **is not** linked to `layers.9.weight` (1024 inputs).

Measured on an equivalent synthetic CNN (`conv 3→8`, `bn`, `conv 8→16`, `bn`, flatten, `linear 1024→10`), permuting function-preservingly *including* the required block-permutation of the classifier input:

| Case | corr | L2 reduction | Residual ratio |
|---|---|---|---|
| identical (baseline) | 1.0000 | 100% | 27.83% |
| permute conv1 (8 ch — **is** linked) | 1.0000 | 100% | 27.89% |
| **permute conv2 (16 ch — crosses flatten)** | **0.4818** | **17.57%** | **94.26%** |
| permute both | 0.4818 | 20.42% | 94.24% |

**Control experiment** (same net, global-average-pool so `in_features == 16` and the heuristic *does* link it): corr **1.0000**, L2 reduction **100%** — confirming the flatten boundary is the sole cause. `layers.9.weight` is 87.2% of all parameters here, so failing to permute it destroys the residual ratio.

This matters because the PS clarification exempts *ResNet skip connections*, **not** flatten — and the provided `cnn_sample_config.json` contains an explicit `{"type": "flatten"}` node. This is the mandatory fixture shape.

**🟠 Confidence threshold is miscalibrated.** In the case above corr = 0.4818 > the 0.40 gate, so `strict_alignable=True` does **not** raise: the system silently emits a 94%-of-original "delta". Because `vcs.commit` only falls back to a full blob **on exception**, the repository stores a syndiff *larger* than the raw file would have been. The gate fails to catch a case that is, in effect, unaligned.

**⚠️ Out-of-core claim is not substantiated at scale (1.i).** Fresh-process measurements on a 1007 MB fp16 checkpoint (largest single tensor 134 MB):

| Operation | Peak RSS | vs checkpoint |
|---|---|---|
| torch + synapsefs import baseline | 270 MB | — |
| `create_diff_artifact` (2 files open) | **3548 MB** | **352%** |
| stream all tensors, `LazySafetensorsReader` (mmap) | 1424 MB | 141% |
| stream all tensors, plain `pread` (comparison) | 525 MB | 52% |

The design *is* structurally streaming (one tensor pair at a time, no full state dict), but `LazySafetensorsReader.get_tensor` does `bytearray(self.mm[a:b])` then `.clone()` — **three copies of every tensor** — and touched mmap pages stay resident, so RSS tracks *file* size rather than tensor size. With base+target both mapped, peak ≈ 2× file + copies. Mitigating: those pages are clean and file-backed, so the kernel can reclaim them (resident RSS fell back to 273 MB after the loop) and this likely will not hard-OOM at 7B — but it will thrash on a 16 GB box and scores badly on any peak-RSS metric. **Not verified at 7B.**

**⚠️ Wall-clock (1.b of the metrics).** 91.6 s to diff a 1007 MB checkpoint on CPU at **1** PCD iteration (identity case). A genuinely permuted checkpoint needs ≥2 iterations plus the final metrics pass, each a full streaming sweep. Naive extrapolation to 14 GB ≈ 21 min at one iteration. GPU path ❓ unverified (no CUDA here).

**⚠️ Per-tensor codec overhead.** `fmpp` emits ~272–294 bytes for an *all-zero* delta regardless of size (588 B at 100 k elements). Negligible for a 7B model (~300 tensors ⇒ ~90 KB), but it dominates toy fixtures and explains the 27.83% "identical CNN" figure above.

### Missing / incorrect

**❌ `config.json` is never used (clause 1.b).** `parser/topology.py:29 load_config()` is **dead code** — grep shows the only occurrence is its own definition. `infer_permutation_groups(tensor_shapes, config=None)` accepts `config` and never reads it. `create_diff_artifact(..., config_path=None)` accepts and silently ignores it. The PS states fixtures *will ship* `config.json` defining topology and that teams "should design their topology parser against this general shape". The parser is 100% name/shape heuristic (sorting on embedded integers; substring matching on `bn`, `norm`, `mean`, `var`, `downsample`, `shortcut`). This is the weakest link for unseen architectures and directly forfeits credit on 1.b.

**❌ int64 tensors abort the diff.** `compress_residual` raises `TypeError: Unsupported dtype for compression: torch.int64`. Real PyTorch BatchNorm state dicts contain `num_batches_tracked` (int64); the PS requires batch-norm CNNs. Under the VCS this degrades to a silent full-blob fallback; via the direct API it is a hard failure. A pass-through (store such tensors verbatim) is needed.

**⚠️ Schema divergence raises raw exceptions** rather than a typed error:

| Target vs base | Result |
|---|---|
| extra tensor | `KeyError` |
| missing tensor | `KeyError` (from the base-driven metrics loop) |
| shape changed | `RuntimeError: mat1 and mat2 shapes cannot be multiplied` |
| dtype changed | `TypeError: Dtype mismatch` |

### Test sufficiency

`tests/test_alignment.py` covers MLP/CNN alignment and unalignable detection; `test_artifact.py` covers roundtrips. **Gaps:** no test asserts a *residual-ratio* budget, so the 94% CNN regression is invisible; no CNN test crosses a flatten boundary; no test uses `config.json`; no non-float dtype test; no test measures RSS.

---

## 5. Module 2 — Compression & Verifiable Storage

### Verified correct

**Lossless permutation-aware delta + reconstruction (2.e).** `float_to_unsigned_int` is a monotonic IEEE-754→int bijection (int16 for fp16/bf16, int32 for fp32); the delta is an **integer** subtraction, so the roundtrip is exact by construction, not by tolerance. Verified exact for `fmpp`, `range_cpp`, `bg_range`, `zigzag_bg_range`, `lzma`, `zstd`.

**Realistic 5-commit fine-tune chain:**

```
c0  type=full     99259 B (100.00%)
c1  type=syndiff  36203 B ( 36.47%)
c2  type=syndiff  36231 B ( 36.50%)
c3  type=syndiff  36241 B ( 36.51%)
c4  type=syndiff  36177 B ( 36.45%)
repo total 49.6% of five full copies
checkout of every commit: byte-exact ✅ (c4 requires recursing c0→c1→c2→c3→c4)
```

**Tamper detection (2.a/2.b) — 6 of 7 detected:**

| Scenario | `verify()` | `checkout()` |
|---|---|---|
| byte flip in syndiff blob | ✅ detected | ✅ detected |
| byte flip in base full blob | ✅ detected | ✅ detected |
| tree object, same-length byte flip | ✅ detected | ✅ |
| tree object repointed to another valid blob hash | ✅ detected | ✅ |
| commit object tampered | ✅ detected | ✅ detected |
| reachable blob deleted | ✅ detected | ✅ `FileNotFoundError` |
| blob truncated | ✅ detected | ✅ detected |
| ref rollback to older commit | ❌ not detected | ❌ | 

Ref rollback is **explicitly out of scope** (clause 2.c: "Defending against a peer presenting an entirely different but internally self-consistent history … is out of scope"), so this is compliant. Commits/trees are `json.dumps(..., sort_keys=True)` so hashes are canonical, and `_verify_hash` runs on every load.

**Verification speed (2.d).** **1974 MB/s** on a 1007 MB blob (0.51 s), streaming in 64 KB chunks with bounded memory. Strong.

**Crash safety (2.h).** `SIGKILL` during commit at five phases (0.15 / 0.35 / 0.6 / 0.9 / 1.3 s):

```
kill after 0.15s: verify OK | orphan_tmp=0 | checkout OK
kill after 0.35s: verify OK | orphan_tmp=0 | checkout OK
kill after 0.60s: verify OK | orphan_tmp=0 | checkout OK
kill after 0.90s: verify OK | orphan_tmp=1 | checkout OK
kill after 1.30s: verify OK | orphan_tmp=1 | checkout OK
```

Never corrupted. `tmpfile → fsync → os.replace` (including `atomic_write_ref`) works as designed.

**Branching and merging (2.f/2.g).** Fast-forward and true 3-way LCA merge both work; the merge commit has 2 parents and the merged tree is the union. Because compression is **deterministic**, identical content committed on two branches yields the *same* blob hash and merges cleanly (`hash de2d84cc… on both branches → merged OK`) — I specifically tested for false conflicts on syndiff entries and **found none**. Genuinely divergent edits raise a clean conflict.

### Partial / problematic

**🔴 Blob I/O is not out-of-core.** `vcs.py:135` and `vcs.py:150` do `self.store.save_blob(f.read())`, and `storage.py:58` does `return f.read()`. Measured on a 1007 MB checkpoint in a fresh process:

```
commit:               1.0 s   PEAK RSS 1228 MB  (122% of checkpoint size)
  extrapolated to 7B fp16 (~14 GB):  ~16.7 GB peak RSS   <-- over the 16 GB budget
verify:               0.51 s  PEAK RSS bounded  (streams — correct)
checkout(full blob):  2.3 s   loads the whole blob into RAM
```

`verify()` was written to stream; `commit()`/`checkout()` were not. This is a straightforward OOM risk on exactly the fixture size the PS grades.

**⚠️ `zlib` fallback raises `NameError`.** `compression.py:56–59` imports `zlib` *only* inside the `except ImportError` branch for `zstandard`. With `zstandard` installed, `method="zlib"` **and any unrecognised method name** (which falls through to the zlib branch) crash:

```
zlib                   NameError: name 'zlib' is not defined
totally_unknown_method NameError: name 'zlib' is not defined
lzma / zstd            OK
```

The designated *safe fallback* is the broken path, and a typo'd method name produces a confusing `NameError` instead of a clear error. This is the sole cause of the `test_suite.py` failure.

**⚠️ Orphaned temp files.** Crashes leave files in `.synapsefs/tmp/`; nothing ever GCs them. Harmless for integrity, but for multi-GB checkpoints each orphan is a full-size file. `_checkout_file` also writes intermediate bases there on every recursion.

**⚠️ Committing a subset of files silently deletes the others.** `commit()` builds the tree *only* from `file_paths`:

```
commit([a, b])  -> tree: ['a.safetensors', 'b.safetensors']
commit([a])     -> tree: ['a.safetensors']          # b silently dropped
```

There is no staging area and no warning; checking out that commit loses `b`.

**⚠️ No detached HEAD.** `checkout(<commit-hash>)` restores files but leaves `HEAD` on the branch:

```
before: branch=main head=73042787b4
checkout(6a01feb900) -> branch=main head=73042787b4   # unchanged
```

A subsequent `commit` therefore parents off the branch tip, not the restored state. Restoring files satisfies the letter of the PS ("checkout restores a specific checkpoint version to the working state"), but the silent divergence is a footgun.

**⚠️ Merge policy undocumented; no resolution path.** Conflicts are whole-file granularity and raise a `ValueError` with no `--ours/--theirs`/manual resolution. The PS clarification explicitly requires the merging policy to be *clearly documented*; it currently exists only implicitly in code. `merge()` also ends by calling `self.checkout(current_branch)`, an unexpected working-directory side effect.

**⚠️ No locking on concurrent writers.** `commit()` does an unsynchronised read-modify-write of the branch ref (read parent → write objects → `update_branch`). I ran 4 concurrent commit processes: all 4 commits remained reachable and `verify()` passed, so **I did not reproduce a lost update** — but there is no `flock`, so the race is structurally present and just did not interleave. ❓ Marked unverified rather than confirmed.

---

## 6. Module 3 — Transparent Filesystem Access Layer

This module was tested **against a real FUSE mount** (`/dev/fuse` + `fusermount3` are available on this host), not only in-process.

### 🔴 CRITICAL: the mount is entirely non-functional as shipped

Mounting a **full-blob** commit and reading it:

```
mountpoint active: YES
ls -l    -> -r--r--r-- 1 root root 1575758 m.safetensors     (readdir OK)
stat     -> 1575758 bytes, mode=-r--r--r--                   (getattr OK)
sha256sum m.safetensors -> Input/output error
mmap                    -> Bus error (core dumped)
safetensors.torch.load_file -> Bus error (core dumped)
open+seek(100000)+read  -> OSError: [Errno 5] Input/output error
```

Daemon log:

```
ctypes.ArgumentError: argument 2: TypeError: 'memoryview' object
  cannot be interpreted as ctypes.c_void_p
Uncaught exception from FUSE operation read, returning errno.EINVAL.
```

Mounting a **syndiff** commit fails differently:

```
TypeError: decode_fmpp_cxx(): incompatible function arguments  -> EIO
```

**Two distinct `memoryview` defects, together covering every possible file:**

1. **Full-blob path.** `fuse_mount.py:_init_virtual_readers` passes `memoryview(mm)` as `full_blob_bytes`; `virtual_reader.py:read()` returns `self.full_blob_bytes[offset:end]`, i.e. a **`memoryview`**. fusepy calls `ctypes.memmove` on it → `EIO` on `read()`, `SIGBUS` on `mmap()`.
2. **Syndiff path.** `fuse_mount.py` passes `memoryview` payload slices into `decompress_residual`; **all four** C++ codecs reject them:

   | method | `bytes` | `memoryview` |
   |---|---|---|
   | `fmpp`, `range_cpp`, `bg_range`, `zigzag_bg_range` | ✅ exact | ❌ `TypeError` |
   | `lzma`, `zstd` | ✅ exact | ✅ exact |

Note the pure-Python fallbacks *do* accept `memoryview` — which is why `tests/test_suite.py` (which deliberately uses lzma/zlib) never sees this, while the default `fmpp` path is broken.

**Why the test suite missed it.** `test_virtual_reader_*` construct `VirtualSafetensorsReader` directly with `bytes` slices from `f.read()`, bypassing the memoryview entirely. `test_fuse_operations` *does* use `SynapseFuseOperations`, but commits `b"mock safetensors content"` — a single **full** blob whose read path is the string slice, exercised in-process where a `memoryview` return is harmless. Neither test goes through the kernel. The only test that touches the real path, `test_consistency.py`, **fails**. Those tests additionally only ever diff a file **against itself** (`create_diff_artifact(base_path, base_path, ...)`), so a non-identity permutation with a non-zero residual has never been reconstructed through the virtual reader.

### The architecture is sound — proven

Applying a **2-line coercion in a harness only** (production code untouched: wrap the payload with `.tobytes()` and coerce `read()`'s return to `bytes`):

| Mount | SHA-256 via mount | `safetensors.torch.load_file` | `mmap` |
|---|---|---|---|
| full-blob commit | ✅ matches exactly | ✅ OK | ✅ OK |
| **syndiff commit** | ✅ matches exactly | ✅ OK | ✅ OK |

**Concurrency (clause 3.f) — verified.** With the patch, 8 concurrent reader processes on a **cold** tensor cache, 3 independent trials: **8/8 byte-correct every time, no daemon tracebacks, no hangs.** (An earlier apparent hang in my harness was 8 simultaneous `torch` imports exceeding my own timeout, not a deadlock — I re-tested to confirm.) The double-checked per-tensor locking plus LRU cache behaves correctly.

So Module 3 needs a trivial fix, not a redesign — but as submitted it scores zero on POSIX compliance and `mmap` throughput, and fails the consistency requirement.

### 🔴 CRITICAL: pre-materialization violates clause 3.e

`fuse_mount.py:_init_virtual_readers` calls `self.vcs._checkout_file(entry.base_commit, filename, base_path)`, writing into `.synapsefs/tmp/`. Measured, with **zero reads issued** — merely constructing the mount operations:

```
checkpoint size = 1575758 bytes
.synapsefs/tmp BEFORE mount: []
.synapsefs/tmp AFTER  constructing mount ops (0 reads): 
  base_44ffe5ae..._m.safetensors: 1575758 bytes
  -> 100.0% of a full checkpoint, and it parses as valid safetensors (4 tensors)
```

Clause 3.e: *"You are forbidden from reconstructing and saving the entire checkpoint to the disk as a temporary file upon mounting."* This writes a complete, valid, full-size checkpoint copy to disk at mount time. For a 7B fp16 model that is ~14 GB written on every mount, and it is never cleaned up.

`module3.md` pre-empts this objection by arguing the base model is stored full anyway, so the rule is not violated. **That argument does not cover this code path**: this is a *second, temporary* full copy written into `tmp/` upon mounting — precisely the pattern the clause names. It should instead stream base tensors out of the CAS on demand (the base blob is already mmap-able in `objects/`).

### Other Module 3 findings

* **❌ No `mount` / `unmount` CLI** — the module is reachable only from Python.
* **⚠️ Daemon RSS** — 295 MB at mount *before any read*, peaking at 316 MB, for a 1.5 MB checkpoint (torch import dominates). Plus a **256 MB LRU cache per mounted file** (`_max_cache_bytes`), so N files ⇒ N × 256 MB. "Daemon peak RSS" is a graded metric (7%).
* **⚠️ `getattr` omits `st_uid`/`st_gid`**, so files appear as `root:root`; mode `0444` keeps them world-readable, but this is wrong under `allow_other` and for tools that check ownership. No `statfs`, `flush`, or `opendir`.
* **⚠️ `virtual_reader` hardcodes `method="fmpp"`** and `fuse_mount` never passes the container's stored `compression_method`, so an artifact written with any other codec will mount incorrectly.
* **⚠️ `read()` is O(number of tensors) per call** — it linearly scans `tensor_ranges` for intersections on every request. Fine for hundreds of tensors, but it is a per-4KB-read cost with no interval index.
* **⚠️ LRU eviction pops `tensor_locks`** while another thread may hold that lock, so two threads can concurrently decompress the same tensor. Wasteful rather than incorrect (both produce identical bytes).
* **❓ Cold-page-cache throughput UNVERIFIED** — dropping caches needs root. Warm figures on a small file: 53.6 MB/s sequential, 0.03 ms per random 4 KB read. Not representative of the graded cold-cache benchmark.

---

## 7. Module 4 — Distributed Networking (AUDIT ONLY — nothing implemented)

**`progress/unfinished.md` claims Modules 3 and 4 are "Not Started (0%)". That is stale and wrong** — both are substantially implemented. Documentation accuracy is itself graded.

### Already implemented and verified working

| Requirement | Status | Evidence |
|---|---|---|
| Content-addressed block diffing, hand-rolled (4.c) | ✅ | `net/protocol.py:collect_reachable_objects` / `compute_missing_objects` — DAG traversal + local `exists()` filter. No rsync/rclone delegation. |
| Differential transfer (4.a) | ✅ | First pull: 12/12 objects, 209619 B. **Second pull: 0 objects, 0 bytes.** |
| Interrupted sync resume (4.b) | ✅ | Pre-seeded 6 of 12 objects, resumed → **transferred exactly the 6 missing**; post-resume `verify()` OK. |
| Pulled repo is usable | ✅ | Client `verify()` OK (4 commits, 4 blobs); client checkout **byte-identical** to the server's working file. |
| Transport | ✅ | `net/sync.py` — `http.server` peer exposing `/refs`, `/manifest?head=`, `/objects/<hash>`. |

Resume works because transfers are idempotent content-addressed writes through the same atomic `tmpfile → fsync → rename` path.

### 🔴 Missing: received objects are never hash-verified

`sync.py:103–105` reads the body and calls `self.vcs.backend.write(blob_data)`. `write()` hashes whatever arrived and stores it under **that** hash — so the requested hash is never compared. The inline comment claims "Verify SHA256 matches content address"; it does not.

Tested with a deliberately malicious peer that flips one byte in every `/objects/<hash>` response:

```
fetch() RETURNED SUCCESSFULLY: 12 objects 'transferred'
*** NO HASH VERIFICATION ERROR RAISED ***
client branch ref now advanced to: 10cf99fbd5e90f66...
verify(): FileNotFoundError: Object not found: 10cf99fbd5e90f66...
objects stored: 12  (all under hash-of-corrupted-bytes; the real objects are absent)
```

So corruption is *eventually* caught by `verify()`, but only as a confusing `FileNotFoundError`, **after** the client has stored 12 junk objects and advanced `refs/main` to a commit it does not have. Clause 2.b requires the system to "detect **and reject** … malicious block injection (e.g., from a compromised peer)" — receipt-time rejection is missing, and advancing the ref regardless leaves the repo in a broken state.

### Completely missing

* **`push`** — the client is pull-only (`SynapseSyncClient.fetch`); there is no upload path.
* **CLI `push` / `pull` / `serve`** — the PS requires `serve` with a documented address/port invocation. None exist; `net/` is reachable only from Python.
* **Concurrent-sync safety** — no test or mechanism for two peers syncing simultaneously. ❓ unverified.
* **Streaming transfer** — `resp.read()` loads each whole object into RAM; a 14 GB base blob would be buffered entirely.

---

## 8. Cross-Module Issues

**Module 1 → Module 2.** `vcs.commit` wraps diff creation in a blanket `except Exception` and falls back to a full blob, printing a warning. This is good robustness, but it *masks* regressions: in `test_suite.py`'s stress tests every one of 20 commits silently fell back to a full blob (the fixtures are independently random, so unalignability is *correct* there) — yet no test asserts that a realistic fine-tune sequence actually produces syndiffs. A future break in alignment would show up only as silent storage bloat, with all tests still green. Worse, the 94%-residual CNN case (§4) raises **no** exception, so it does not fall back at all: the repo stores a syndiff *larger* than the original file.

**Module 2 → Module 3.** Two distinct couplings break the mount: (a) `fuse_mount` hands `mmap`-derived `memoryview`s to code paths that require `bytes`; (b) it reuses `vcs._checkout_file`, whose contract is "materialise a file on disk", for what must be an in-RAM operation — causing the clause 3.e violation. The mount needs its own streaming base reader over the CAS.

**Module 2 → Module 4.** `backend.write(data)` is content-addressed by *computed* hash, which is exactly right for local writes but wrong as a network receipt primitive — it cannot fail on mismatched content. Module 4 needs a `write_expecting(hash, data)`.

**Consistency requirement (PS clauses 53–54).** **FAILS as shipped** — `test_consistency.py` is the one failing pytest test. With the 2-line coercion it **passes**: checkout SHA-256 and mount SHA-256 matched exactly for both full-blob and syndiff commits in my harness. The requirement is one small fix away.

**Documentation ↔ reality.** `progress/unfinished.md` says Modules 3/4 are 0% (both largely exist); `progress/finished.md` states "Every claim below has been executed and verified end-to-end … (`pytest tests/`)" while `pytest` currently fails; `benchmark_suite.py` prints hard-coded `[PASS]` budget verdicts unsupported at 7B; `TESTING.md` suggests a `< 0.1` residual ratio is expected where the real figure is ~0.42. Documentation is 15% of the grade.

---

## 9. Critical Bugs (ranked)

### 🔴 CRITICAL

**C1 — FUSE mount returns `memoryview`, breaking every read.**
`mount/virtual_reader.py:read()` (full-blob branch) returns a `memoryview`; fusepy needs `bytes`. → `EIO` on every `read()`, **`SIGBUS` core-dump** on `mmap()`, `safetensors.torch.load_file` crashes. Module 3 (25%) scores zero. *Fix: coerce to `bytes` on return.*

**C2 — C++ codecs reject `memoryview`, breaking every syndiff mount.**
`fuse_mount.py` passes `memoryview` payload slices into `decompress_residual`; `fmpp`/`range_cpp`/`bg_range`/`zigzag_bg_range` all raise `TypeError`. Also the direct cause of the failing consistency test. *Fix: `.tobytes()` at the call site, or accept buffers in the pybind11 signature.*

**C3 — Mount pre-materializes the full base checkpoint to disk.**
100% of checkpoint size written to `.synapsefs/tmp/` at mount time, before any read; never cleaned up. Direct violation of clause 3.e ("Strictly No Pre-materialization"), the requirement the PS states most emphatically. *Fix: stream base tensors from the CAS blob.*

**C4 — `commit()` / `checkout()` load whole checkpoints into RAM.**
Measured 122% of checkpoint size ⇒ **~16.7 GB for a 7B fp16 model, over the 16 GB budget**. The PS says solutions that OOM at fixture sizes "will fail this metric". *Fix: chunked hash-and-copy (`verify_blob_streaming` already shows the pattern).*

**C5 — Sync accepts unverified objects from peers.**
No comparison of received bytes against the requested hash; junk stored, ref advanced to a dangling commit, misleading `FileNotFoundError` later. Weakens the clause 2.b threat model. *Fix: verify before `write`, and do not advance the ref on failure.*

### 🟠 HIGH

**H1 — conv→flatten→linear permutation groups not linked.** Residual **94%** vs 28% on a CNN matching the shape of the provided `cnn_sample_config.json`; corr 0.4818, L2 reduction 17.6%. Control with global-avg-pool: corr 1.0. Directly hits the 7% residual-ratio and 10% recovery-accuracy metrics.

**H2 — Confidence threshold (0.40) passes effectively-unaligned checkpoints.** corr 0.4818 clears the gate, so a 94%-of-original "delta" is stored with no fallback — larger than the raw file.

**H3 — 5 of 12 required CLI subcommands missing:** `push`, `pull`, `serve`, `mount`, `unmount`. `serve` is a named deliverable requiring documented invocation.

**H4 — `synapse checkout` crashes.** `synapseclient.py:106` prints `len(tree.blobs)`; `Tree` only has `.entries`. Live result: `AttributeError`, **exit code 1** (the file *is* restored first, 99259 bytes). CLI functional reliability is 10%.

**H5 — `zlib` imported only when `zstandard` is absent.** `method="zlib"` *and every unrecognised method name* raise `NameError`. The designated safe fallback is the broken path.

**H6 — `config.json` never parsed.** `load_config` is dead code; `config` and `config_path` parameters are accepted and ignored. Clause 1.b explicitly anticipates config-driven topology.

### 🟡 MEDIUM

**M1 — int64 tensors abort diffing** (`num_batches_tracked` in real BN checkpoints) → silent full-blob fallback.
**M2 — Peak RSS ≈ 352% of checkpoint size** during diffing (mmap residency + 3 copies per tensor in `get_tensor`).
**M3 — Forward-diff chain cost is linear in depth** with no re-basing: measured ~0.011 s per level for a 1.58 MB checkpoint ⇒ extrapolated ~97 s **per level** at 14 GB, so a deep history makes checkout/mount latency unbounded.
**M4 — Committing a subset of files silently deletes the rest** from the tree.
**M5 — Orphaned `.synapsefs/tmp/` files** after crashes and on every syndiff recursion; never GC'd.
**M6 — Merge policy undocumented, no conflict-resolution path**; `merge()` silently checks out as a side effect. The PS clarification requires documenting the policy.
**M7 — `virtual_reader` ignores the container's `compression_method`** (hardcodes `fmpp`).
**M8 — Documentation contradicts reality** (§8): "0%" modules that exist, "verified via pytest" while pytest fails, hard-coded `[PASS]` budget verdicts.
**M9 — No locking on concurrent commits** (structural race; not reproduced in 4-way trial).
**M10 — Schema divergence raises raw `KeyError`/`RuntimeError`** instead of a typed, actionable error.

### 🟢 LOW

**L1 —** `checkout(<commit-hash>)` does not move HEAD; no detached-HEAD concept.
**L2 —** `getattr` omits `st_uid`/`st_gid` (files appear `root:root`); no `statfs`/`flush`/`opendir`.
**L3 —** ~272–294 B `fmpp` overhead per tensor even for a zero delta.
**L4 —** `synapsefs/vcs/stress_test.py` is orphaned; `align_greedy` (N>1024) is never exercised by any test.
**L5 —** `setup.py`'s MSVC `/std:c++17` monkey-patch is dead code on Linux (ninja bypasses `CCompiler.compile`); harmless but misleading.
**L6 —** LRU eviction pops in-use `tensor_locks`, permitting duplicate concurrent decompression of the same tensor.
**L7 —** `read()` linearly scans all tensor ranges per call (no interval index).
**L8 —** `tests/test_suite.py` is not pytest-collectable; `pytest tests/` errors without `--ignore`.

---

## 10. What's Completely Correct (strong evidence)

1. **MLP permutation recovery** — 100% index recovery for pure isomorphism *and* fine-tuned+permuted; corr 1.0000, L2 reduction 99.86–100%.
2. **Byte-exact reconstruction** — fp16, bf16, fp32; verified by SHA-256 at sizes from 1.4 KB to **1007 MB**.
3. **Lossless integer delta codec** — exact roundtrip for all six working methods; losslessness is structural (integer subtraction over a monotonic float→int bijection), not tolerance-based.
4. **Content-addressed Merkle storage + tamper detection** — 6/7 scenarios detected (7th out of scope); canonical `sort_keys` hashing; `_verify_hash` on every load.
5. **Verification speed and memory** — 1974 MB/s streaming with bounded RSS.
6. **Crash safety** — SIGKILL at five phases never corrupted the repo; atomic `tmpfile→fsync→rename` for objects *and* refs.
7. **Forward-diff chain correctness** — 5- and 12-commit chains; every commit checks out byte-exactly through recursive reconstruction; 38.9–49.6% of full-copy storage.
8. **Branching, fast-forward and 3-way LCA merge** — including deterministic-hash convergence (no false conflicts) and correct conflict detection on genuine divergence.
9. **Unalignable detection** — raises `UnalignableCheckpointsError` on unrelated checkpoints.
10. **Peer block-diffing and resume** — differential transfer (2nd pull = 0 objects) and correct resume of a half-complete sync; pulled repo verifies and checks out byte-exactly.
11. **Build from clean environment** — `pip install -e .` compiles the C++ extension AOT and it imports.
12. **Mount concurrency** — 8 concurrent cold-cache readers, 3 trials, all byte-correct (with the C1/C2 fix).

## 11. What's Partially Correct

| Area | Works | Doesn't |
|---|---|---|
| Topology inference | MLP chains; conv→conv; bias/BN binding; all tensors covered | conv→**flatten**→linear unlinked; `config.json` ignored; pure name/shape heuristics |
| Alignment quality | corr 1.0 and 100% recovery when groups are correct | 94% residual when a group is missing; 0.40 gate lets that through |
| Out-of-core | Structurally streaming; never builds a full state dict; `verify()` truly streams | Peak RSS 352% of checkpoint (mmap residency + 3 copies/tensor); `commit`/`checkout` buffer whole blobs; unverified at 7B |
| Virtual filesystem | `getattr`, `readdir`, `open`, size reporting; sound reconstruction + locking design; works fully with a 2-line fix | Every real `read()`/`mmap()` fails; full base pre-materialized at mount; no CLI |
| Peer sync | Hand-rolled block diffing, differential transfer, resume | No receipt hash verification; no `push`; no CLI; buffers whole objects |
| CLI | `init`, `commit`, `branch`, `log`, `verify`, `merge` | `checkout` crashes; `push`/`pull`/`serve`/`mount`/`unmount` absent; zero test coverage |
| dtype support | fp16, bf16, fp32 | fp64 and **int64** raise; no verbatim passthrough for non-float tensors |
| Tests | 37 of 39 checks pass; good VCS/integrity/alignment coverage | Never exercise FUSE, the CLI, a non-identity permutation through the mount, residual-ratio budgets, or RSS |

## 12. What's Missing (concrete)

1. `push` (upload) in `net/`.
2. CLI subcommands: `push`, `pull`, `serve`, `mount`, `unmount`.
3. Receipt-time hash verification in `SynapseSyncClient.fetch`.
4. conv→flatten→linear block-permutation group linking in `infer_permutation_groups`.
5. `config.json`-driven topology parsing (wire up `load_config`; honour `config` / `config_path`).
6. Verbatim passthrough for non-float dtypes (int64 `num_batches_tracked`).
7. Streaming (chunked) blob write/read in `commit`/`checkout`/sync.
8. Streaming base-tensor access for the mount (remove the `_checkout_file`-to-`tmp/` pre-materialization).
9. `.synapsefs/tmp/` garbage collection / `gc` command.
10. Merge conflict resolution (`--ours`/`--theirs`) **and** written merge-policy documentation.
11. Write locking for concurrent commits.
12. Tests at the FUSE level, the CLI level, and for non-identity permutations through the mount; residual-ratio and RSS regression budgets.
13. A 7B-scale (or at least multi-GB) end-to-end benchmark.
14. `bc`-free / hard-coded-verdict-free honest benchmark reporting.

## 13. What's Unverified (needs a specific environment)

| Item | Why | How to verify |
|---|---|---|
| GPU / CUDA Tensor-Core alignment path | CPU-only torch wheel here; `torch.cuda.is_available() == False` | Re-run `benchmark_suite.py` and `p13` on a CUDA box; confirm the ≤8 GB VRAM budget |
| 7B-parameter behaviour (RAM, OOM, wall-clock) | Largest test here was 1007 MB; host has 15 GB total / ~4 GB free | Generate a ~14 GB fp16 fixture on disk; measure `commit`, diff, mount, verify peak RSS |
| Cold-page-cache mount throughput (graded 8%) | `drop_caches` requires root | `sync; echo 3 > /proc/sys/vm/drop_caches` then time `mmap` reads through the mount |
| Concurrent-commit lost update | 4-way trial did not interleave; no lock exists | Deterministic interleaving (inject a delay between `get_head_commit` and `update_branch`) |
| Concurrent peer syncs | Untested | Two clients pulling while a third pushes |
| `align_greedy` (N > 1024) | No test or fixture reaches it | Fixture with a >1024-wide hidden layer; compare against Hungarian |
| `transformers.AutoModel.from_pretrained` on the mount | Needs `transformers` + a real model dir | Install `transformers`, mount a converted checkpoint |
| Real evaluation-fixture topology | Only two tiny sample checkpoints exist | Test against actual graded fixtures (esp. whether BN `num_batches_tracked` is present) |

## 14. Recommended Fix Order

Ordered by (grade impact) ÷ (effort). **Not implemented — audit only.**

| # | Fix | Bug | Effort | Why first |
|---|---|---|---|---|
| 1 | Coerce `memoryview` → `bytes` in `virtual_reader.read()` and at the `decompress_residual` call site | C1, C2 | **~2 lines** | Unblocks all of Module 3 (25%) *and* makes the failing consistency test pass. Proven sufficient in my harness. |
| 2 | Move `import zlib` to module scope | H5 | 1 line | Fixes the second failing test; unbreaks the safe fallback. |
| 3 | `len(tree.blobs)` → `len(tree.entries)` | H4 | 1 line | `synapse checkout` currently exits 1. |
| 4 | Add FUSE-level + CLI-level tests, and a mount test with a **non-identity** permutation | §6 | small | Without these, 1–3 silently regress; this coverage gap is what hid C1/C2. |
| 5 | Stream base tensors from the CAS in the mount; delete the `_checkout_file`→`tmp/` call | C3 | medium | Clause 3.e is the PS's most emphatic prohibition. |
| 6 | Chunked hash-and-copy in `commit`/`checkout` (reuse `verify_blob_streaming`'s pattern) | C4 | medium | Removes the ~16.7 GB @ 7B OOM risk. |
| 7 | Verify received hashes in `fetch`; don't advance the ref on mismatch | C5 | small | Closes the clause 2.b threat-model gap. |
| 8 | Link conv→flatten→linear groups (block permutation, stride = `in_features // out_channels`); re-tune the 0.40 gate (or gate on residual ratio) | H1, H2 | medium | Restores CNN residual from 94% → ~28%. |
| 9 | Pass non-float dtypes through verbatim; typed error for schema divergence | M1, M10 | small | Real BN checkpoints contain int64. |
| 10 | CLI `mount`/`unmount`, then `serve`/`pull`/`push` (Module 4 impl deliberately deferred) | H3 | medium | Named deliverables; 4 of 5 wrap code that already works. |
| 11 | Wire `config.json` into the topology parser (heuristics as fallback) | H6 | medium | Clause 1.b; robustness on unseen fixtures. |
| 12 | Single-copy `get_tensor` (`torch.frombuffer` over the mmap, no `bytearray`+`clone`); consider `madvise` | M2 | small | Cuts peak RSS ~3.5× → ~1.5×. |
| 13 | Periodic full snapshots / re-basing in the diff chain | M3 | medium | Bounds checkout & mount latency for long histories. |
| 14 | Refresh `progress/*`, `TESTING.md`, `benchmark_suite.py` verdicts; document merge policy | M6, M8 | small | Documentation is 15%; stale "0%" claims actively mislead. |
| 15 | `tmp/` GC; commit-file-set semantics warning; write locking; detached HEAD | M4, M5, M9, L1 | medium | Polish, edge-case credit. |

## 15. Final PS Compliance Summary

| Module | Status | Why |
|---|---|---|
| **Module 1 — Isomorphic Alignment** | ⚠️ **PARTIAL** | Core is genuinely strong: 100% permutation recovery on MLPs, byte-exact reconstruction across fp16/bf16/fp32 verified to 1 GB, working unalignability gate, self-sufficient artifacts. But **CNNs with `flatten` — the shape of the provided sample config — mis-align (94% residual vs 28%)**, the 0.40 confidence gate lets that through unflagged, **`config.json` is never parsed** despite clause 1.b, int64 tensors abort diffing, and the out-of-core claim measures at **352% of checkpoint size** peak RSS and is unverified at 7B. |
| **Module 2 — Verifiable Storage & Lineage** | ⚠️ **PARTIAL** | The strongest module. Tamper detection caught 6/7 scenarios (7th explicitly out of scope), verification streams at **1974 MB/s**, **SIGKILL at five phases never corrupted the repo**, and branching / fast-forward / 3-way LCA merge all work with byte-exact recursive checkout. Held back by one hard blocker — **`commit`/`checkout` buffer whole checkpoints in RAM (~16.7 GB extrapolated at 7B, over budget)** — plus the `zlib` `NameError`, undocumented merge policy, and subset-commit file deletion. |
| **Module 3 — Transparent Filesystem** | ❌ **FAILING** | **Nothing can be read through a real mount**: every `read()` returns `EIO` and `mmap()` `SIGBUS`-crashes the reader, so `safetensors.torch.load_file` core-dumps. Additionally, mounting **writes a full-size copy of the base checkpoint to disk before any read**, violating the "Strictly No Pre-materialization" clause. No `mount`/`unmount` CLI. The redeeming finding: the architecture is correct — a **2-line** type coercion made SHA-256 match exactly for both full-blob and syndiff mounts, with `mmap`, `safetensors` loading, and 8 concurrent cold-cache readers all correct. Currently scores ~0 on a 25% metric; one small fix from scoring well. |
| **Module 4 — Distributed Networking** | ⚠️ **PARTIAL** (audit only — not implemented, as instructed) | Substantially more than the docs claim: **hand-rolled content-addressed block diffing works**, differential transfer works (2nd pull = 0 objects), **resume transfers only the missing half**, and a pulled repo verifies and checks out byte-exactly. Missing: **receipt-time hash verification** (a malicious peer's corrupted bytes are stored and the ref advanced to a dangling commit), `push`, and all of `serve`/`pull`/`push` at the CLI. |

**Cross-cutting consistency requirement (clauses 53–54): ❌ FAILS as shipped** (`test_consistency.py` is the one failing pytest test) — but **passes with the 2-line fix**, verified in a harness for both full-blob and syndiff commits.

**Bottom line.** The prototype's algorithmic core — alignment, lossless permutation-aware delta coding, and Merkle integrity — is well built and, where tested, genuinely correct. What is failing is almost entirely *plumbing at module boundaries* (`memoryview` vs `bytes`, `f.read()` vs streaming, `_checkout_file` reused where streaming was needed) plus one real algorithmic gap (the flatten boundary). Items 1–3 of §14 total roughly **four lines of code** and convert the single largest scoring failure into a pass; they should be done before anything else, and item 4 (tests at the FUSE and CLI layers) should land with them, because the absence of exactly that coverage is what allowed a completely non-functional filesystem layer to sit behind a green test suite.

---

### Appendix — Reproducing this audit

Probe scripts written during the audit live in `/tmp/audit/` (outside the repo, nothing committed):

| Script | Purpose |
|---|---|
| `p1_topology.py` | Permutation groups on the reference checkpoints |
| `p2_align.py` | MLP recovery accuracy + residual ratio + byte-exactness |
| `p3_cnn.py`, `p4_cnn_control.py` | CNN flatten-boundary failure and the global-avg-pool control |
| `p5_dtype_edge.py` | dtype coverage and schema-divergence edge cases |
| `p6_vcs.py` | Delta chain, checkout exactness, subset commit, detached checkout |
| `p7_tamper.py`, `p8_tree_tamper.py` | Seven tamper/corruption scenarios |
| `p9_crash.sh`, `crash_worker.py` | SIGKILL fault injection |
| `p10_premat.py` | Mount-time pre-materialization measurement |
| `mount_daemon*.py`, `p11_setup_repo.py` | Real FUSE mounts (unpatched, harness-patched, diagnostic) |
| `p12–p14` | Out-of-core peak-RSS measurement and mmap-residency isolation |
| `p15_sync.py` | Peer sync: differential transfer, resume, malicious peer |
| `p16–p17` | Concurrent commits, merge semantics, false-conflict test |
| `p18_commit_rss.py`, `p19_chain.py` | Commit/verify/checkout RSS; forward-diff chain cost |

The harness patch used to prove Module 3's design (production code untouched):

```python
# coerce the compressed payload for the C++ decoder
vr.decompress_residual = lambda cb, base, **kw: _orig(
    cb.tobytes() if isinstance(cb, memoryview) else cb, base, **kw)
# coerce read()'s return value for fusepy
VirtualSafetensorsReader.read = lambda self, o, s: bytes(_orig_read(self, o, s))
```
