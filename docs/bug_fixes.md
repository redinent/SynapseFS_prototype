# Bug Fixes

## Critical Bug 1 (C1/C2): FUSE mount returns `memoryview`

### Description
The virtual filesystem (FUSE) mount was previously returning Python `memoryview` objects instead of raw `bytes`. 
- For full-blob commits, `VirtualSafetensorsReader.read()` returned a `memoryview` slice, causing kernel read operations to fail (`EIO`) and `mmap` to crash with `SIGBUS`.
- For syndiff commits, `fuse_mount.py` passed `memoryview` payload slices into `decompress_residual`, which the pybind11 C++ codecs rejected with `TypeError`.

### Resolution
This issue has been **fixed**.
A coercion method `_as_bytes()` was introduced in `synapsefs/mount/virtual_reader.py`. 
- `read()` now safely coerces the `full_blob_bytes` memoryview slice to a standard `bytes` object before returning it to `fusepy`.
- When reconstructing a tensor, `decompress_residual()` is now given the payload coerced to `bytes` at the call site.

This successfully restores full POSIX compatibility for FUSE reads and `mmap` throughput, and satisfies the consistency requirement.

## Critical Bug 2 (C3): Mount pre-materializes the full base checkpoint

### Description
Previously, when mounting a checkpoint, the code secretly wrote a full, uncompressed copy of the model to `.synapsefs/tmp/` prior to reading. This violated the strict rule against pre-materializing full checkpoints to the disk at mount time.

### Resolution
This issue has been **fixed for anchored repositories**. 
In `synapsefs/mount/fuse_mount.py`, the `_resolve_base_path` function now includes a "fast path". If the base commit stores the file as a `full` blob, its content-addressed path in the object store is returned directly. 
- Nothing is written and nothing is copied; `LazySafetensorsReader` mmaps it and the kernel faults in only the pages that are actually read.
- **Note:** For legacy repositories (chained syndiffs at depth >= 2), the old behavior is intentionally retained for backward compatibility, with a warning emitted to prompt users to re-commit their files.

## Critical Bug 3 (C4): `commit()` and `checkout()` load whole checkpoints into RAM

### Description
Previously, `commit()` and `checkout()` operations buffered entire checkpoint files into RAM at once. For large models, this could easily exceed hardware budgets (e.g., using ~16.7 GB of memory for a 14 GB model) and cause an Out of Memory (OOM) crash.

### Resolution
This issue has been **fixed**.
The read and write paths for blobs have been completely rewritten to stream data in small, manageable chunks:
- `LocalAtomicStorage` now uses `write_from_path()` to securely hash and copy files in 64 KB chunks, without holding the full file in memory.
- `LocalAtomicStorage` uses `read_to_path()` for checkout operations to stream data from the object store to the filesystem, verifying cryptographic hashes on the fly.
- `vcs.py` and `object_store.py` were updated to use these new chunked streaming methods, successfully eliminating the OOM risk.

## Critical Bug 4 (C5): Sync accepts unverified objects from peers

### Description
When pulling files from another peer, the `SynapseSyncClient` requested files by their cryptographic hash but saved the incoming bytes without checking if the contents actually matched that hash. This allowed a malicious or corrupted peer to send junk data, which the system would blindly store.

### Resolution
This issue has been **fixed**.
In `synapsefs/net/sync.py`, the `fetch()` function now calculates the SHA-256 hash of the downloaded bytes *before* storing them. 
- It compares the calculated hash to the requested `obj_hash`. 
- If they do not match, it instantly raises a `ValueError` ("Hash mismatch on sync") and throws away the data. 
- Because an exception is raised, the local branch reference (the `HEAD` pointer) is safely prevented from advancing to a broken state.

## High Bug 1 (H1): `conv -> flatten -> linear` permutation groups are not linked

### Description

`infer_permutation_groups` linked a layer's output group to the next layer's input axis
only when the widths matched exactly:

```python
if next_shape[1] == out_dim:
    group.axes.append(TensorAxis(next_w, 1))
```

After a `flatten`, a classifier's `in_features` is `channels x H x W`, not `channels`. For
the shape of the provided `References/cnn_sample_config.json` — `conv 3->8`, `bn`,
`conv 8->16`, `bn`, `flatten`, `linear 1024->10` — the test `1024 == 16` fails, so the
16-channel group stopped at `layers.5.*` and **never reached `layers.9.weight`**, which
holds 87% of that model's parameters.

Consequences:

* A function-preserving permutation of the second conv block could not be undone. PCD
  recovered a partial permutation for the conv/BN tensors and left the classifier
  scrambled, so the "aligned" target was still ~30-60% away from the base in L2.
* The resulting delta was **larger than the checkpoint it was supposed to compress**
  (105% of the raw file with the default `fmpp` codec). Under the VCS this trips
  `ANCHOR_RATIO_THRESHOLD`, so **every commit of such a CNN re-anchored as a full blob and
  the repository achieved no compression at all**.
* Post-alignment correlation stayed well above the `0.40` confidence gate, so nothing was
  flagged (audit finding H2 — the gate is still miscalibrated; see *Not fixed here*).

This is the mandatory fixture shape: `cnn_sample_config.json` contains an explicit
`{"type": "flatten"}` node, and the PS clarification that exempts ResNet skip connections
does **not** exempt `flatten`.

### Root cause

A flattened feature map is laid out **channel-major**: column `c * (H*W) + s` of the
classifier's input axis is channel `c`, spatial position `s`. Relabelling conv channels
therefore has to move whole contiguous runs of `H*W` columns, keeping the order inside
each run intact — a *block* permutation, not a column permutation:

```
expanded[i * block + s] = perm[i] * block + s
```

The topology model had no way to express "this axis carries `block` slots per group
element", so the boundary was simply dropped.

### Resolution

This issue has been **fixed**.

1. **`synapsefs/parser/topology.py`**
   * `TensorAxis` gained a `block_size: int = 1` field: the number of contiguous slots an
     axis dedicates to a single group element.
   * New `_infer_flatten_block_size()` detects the boundary from shapes alone — producer
     4D, consumer 2D, and `in_features` a strict multiple of `out_channels` — and returns
     `in_features // out_channels`.
   * The link step now falls through to a blocked link when the exact-width test fails.
     Inference is deliberately **shape-only, never config-derived**, because
     `create_diff_artifact`, `apply_diff_artifact` and the FUSE mount each re-derive the
     groups independently; a config-dependent block factor could make the encode and decode
     paths disagree and silently corrupt reconstruction.
   * Because a strict multiple is weaker evidence than an exact match, only the **deepest
     conv** in the model may claim a blocked link (the flatten always sits behind the last
     conv). If the depth ordering is unreliable, the boundary is left unlinked rather than
     block-permuting the wrong pair of layers.

2. **`synapsefs/alignment/engine.py`**
   * New `expand_block_permutation(perm, block_size)` lifts a group permutation to a slot
     permutation.
   * `apply_permutation_to_tensor(t, perm, axis, block_size=1)` expands the permutation
     when `block_size > 1`, and raises a clear `ValueError` if the axis extent is not
     `len(perm) * block_size`. `block_size=1` is a no-op, so all ordinary axes are
     bit-identical to before.
   * New `_linear_input_gram()` computes the Hungarian cost for a blocked axis by folding
     the block into the feature dimension: `(out, C, S) -> (C, out*S)`, then
     `A @ B^T`. The cost of matching channel `i` to channel `j` is thus summed over both
     `out_features` and all `S` spatial slots. For `block_size == 1` it reduces exactly to
     the previous `ta.t() @ tb`.
   * New `build_axis_group_index(groups)` returns `(tensor_name, axis) -> (group_id,
     block_size)`. All four places that previously built this map by hand now call it, so
     the block factor cannot be dropped at one site and honoured at another.

3. **Propagated through every consumer of stored permutations:**
   `align_models_pcd`, `align_models_pcd_streaming` (both the similarity accumulation and
   the streaming metrics pass), `apply_permutations_to_state_dict`,
   `core/artifact.py` (encode *and* decode), and `mount/virtual_reader.py`.

4. **Secondary fix — depth ordering (`_depth_sort_key`).** Weights were sorted on their
   embedded integers, and an empty list compares smallest, so **digit-less names sorted
   first**. Classifier heads are conventionally digit-less (`fc.weight`,
   `classifier.weight`, `head.weight`), so the head was treated as the *first* layer and
   the conv feeding it never found a successor — suppressing the flatten link for the most
   common CNN naming convention regardless of the shape test. Digit-less names now sort
   last, keeping their relative order.

### Measurements

`benchmark_flatten_fix.py` reproduces the before/after. "legacy" reproduces the pre-fix
topology by stripping blocked axes (patched on both the encode and decode paths so the
legacy pipeline stays self-consistent). Architecture: `cnn_sample_config.json` shape,
fp16, function-preserving permutation of the 16-channel conv group.

| mode | codec | corr | L2 reduction | residual after | payload % of raw | syndiff / checkpoint | byte-exact |
|---|---|---|---|---|---|---|---|
| legacy | `fmpp` | 0.9530 | 50.92% | 30.67% | 97.32% | **105.15%** | ✅ |
| **fixed** | `fmpp` | **1.0000** | **100.00%** | **0.00%** | **16.71%** | **27.87%** | ✅ |
| legacy | `lzma` | 0.9530 | 50.92% | 30.67% | 84.31% | 92.64% | ✅ |
| **fixed** | `lzma` | **1.0000** | **100.00%** | **0.00%** | **4.38%** | **16.01%** | ✅ |

Residual ratio before alignment is 62.50% in all rows. `.syndiff` size drops 3.77x
(`fmpp`) / 5.79x (`lzma`).

On the **shipped fixture itself** (`References/cnn_sample.safetensors`, fp32, 48006 B,
permuted across its flatten boundary):

| codec | mode | corr | L2 reduction | payload % | .syndiff size |
|---|---|---|---|---|---|
| `fmpp` | legacy | 0.9284 | 5.38% | 83.54% | 42167 B |
| `fmpp` | **fixed** | **1.0000** | **100.00%** | **8.36%** | **6840 B** |
| `lzma` | legacy | 0.9284 | 5.38% | 75.11% | 38196 B |
| `lzma` | **fixed** | **1.0000** | **100.00%** | **2.24%** | **3956 B** |

**End-to-end through the VCS** (commit base, then commit the permuted revision; `fmpp`):

| fine-tune drift | mode | stored as | blob size vs raw |
|---|---|---|---|
| none | legacy | `full` (delta was 102.9% → re-anchored) | 100.0% |
| none | **fixed** | **`syndiff`** | **27.9%** |
| σ=1e-5 | legacy | `full` (delta was 104.5% → re-anchored) | 100.0% |
| σ=1e-5 | **fixed** | **`syndiff`** | **44.8%** |
| σ=1e-4 | legacy | `full` (delta was 107.3% → re-anchored) | 100.0% |
| σ=1e-4 | **fixed** | **`syndiff`** | **64.1%** |

The remaining overhead on these figures is per-tensor codec overhead (~272-294 B per
tensor for `fmpp`), which dominates a 24 KB fixture. At a realistic size — a 16.5 MB
flatten CNN (`conv 3->64`, `bn`, `conv 64->128`, `bn`, `flatten`, `linear 8192->1000`),
both conv groups permuted — the fixed pipeline recovers **both** ground-truth permutations
exactly, `corr = 1.0000`, `L2 reduction = 100.00%`, converging in 3 streaming iterations
(0.6 s), and the payload is **0.25%** of raw (49 KB `.syndiff`), byte-exact.

### Verification

New suite: `tests/test_flatten_alignment.py` — **31 tests**, all passing. Coverage:

* **Topology (9)** — the block link is formed on the shipped fixture with
  `block_size == 64` and `16 x 64 == 1024`; ordinary axes stay at `block_size == 1`; MLP
  topology is unchanged (no false-positive blocking); global-average-pool CNNs still take
  the exact-width path; non-divisible `in_features` is not linked; `linear -> wider linear`
  is not mistaken for a flatten; a digit-less head (`classifier.weight`) is recognised as
  the successor; only the deepest conv may claim a blocked link.
* **Block primitive (6)** — identity for `block_size <= 1`; the expansion is a genuine
  permutation with contiguous, spatial-order-preserving blocks; inverse round-trip; size
  mismatch raises; **a real `nn.Sequential` forward pass is unchanged** under the block
  permutation (this validates the channel-major layout assumption, not just the code); and
  the control that a flat 1024-wide column permutation is *not* function-preserving.
* **Alignment (5)** — exact ground-truth recovery across the flatten; both groups when both
  are permuted; recovery under fine-tune noise (permuted *and* drifted); identity
  checkpoints yield identity permutations and converge; and the residual ratio collapses
  from >50% to <1%.
* **Streaming (1)** — the out-of-core path recovers the same permutation as the in-memory
  path, with the block factor carried through both the similarity accumulation and the
  metrics pass.
* **Artifact (5)** — byte-exact round-trip for fp16 and fp32 across the flatten (this also
  guards encode/decode symmetry, since the decoder re-derives the groups from shapes
  alone); the permuted diff is no larger than the identical-checkpoint baseline; both
  shipped fixtures round-trip byte-exactly.
* **Mount (2)** — `VirtualSafetensorsReader` reconstructs a flatten CNN byte-exactly; and a
  **real FUSE daemon** mount of a delta commit produces a SHA-256 identical to both the
  original checkpoint and `checkout`.
* **VCS (2)** — a permuted flatten CNN is stored as a `syndiff` (not re-anchored) at <50%
  of raw, and both commits check out byte-exactly.

Regression status: `pytest tests/ --ignore=tests/test_suite.py` is **83 passed, 0 failed**
with `fusepy` importable (**76 passed, 7 skipped** without it — the 7 are the real-FUSE
tests, which skip on capability detection). Run under real FUSE on this host
(`/dev/fuse` + `fusermount3`), so `test_consistency.py::test_checkout_vs_mount_byte_identity`
and the whole of `test_mount_compliance.py` were exercised for real, not skipped.
`benchmark_alignment.py` output is unchanged on the MLP and non-flatten CNN experiments.
(`tests/test_suite.py` still errors at collection on a missing `results` fixture — it is a
standalone runner, not a pytest module; unrelated and pre-existing.)

### Not fixed here (still open from the audit)

* **H2 — the `0.40` confidence gate is miscalibrated.** In the legacy rows above the
  correlation was 0.93-0.95, far above the gate, while the "delta" was larger than the raw
  file. `ANCHOR_RATIO_THRESHOLD` (70%) now catches this *after the fact* by re-anchoring, so
  no oversized delta is stored — but the gate itself still does not detect
  effectively-unaligned checkpoints.
* **`config.json` is still not used.** The block factor is inferred from shapes because the
  decode and mount paths re-derive the topology without access to a config. Driving topology
  from `config.json` requires persisting the derived structure in the `.syndiff` header so
  all three paths agree; that is a separate change.
* **Interleaved module paths.** `_depth_sort_key` still sorts on embedded integers, so a
  model with two numbered module paths (`features.0` / `classifier.0`, i.e. VGG/AlexNet)
  gets an unreliable depth order. The deepest-conv guard makes this **fail safe** — the
  flatten boundary is left unlinked instead of being linked to the wrong layer, so
  compression is merely suboptimal, never incorrect — but such models do not yet get the
  benefit of the fix. A real fix means graph-based topology inference (or `config.json`).
* **int64 pass-through** (`num_batches_tracked`) is unchanged; the tests tests here use
  float-only state dicts. Via the VCS this still degrades to a full-blob fallback.

## Bug 7 (H5): `zlib` imported only when `zstandard` is absent

### Description
If `zstandard` was not installed, the system fell back to `zlib`. However, `import zlib` was placed inside an error-handling block, causing a `NameError` crash whenever the fallback path was executed.

### Resolution
This issue has been **fixed**.
In `synapsefs/core/compression.py`, `import zlib` was moved to the top of the file so it is unconditionally available.

## Bug M4: Committing a subset of files silently deletes the rest

### Description
Running a commit with a specific subset of files created a new repository tree containing *only* those files, silently erasing all other files from the active repository snapshot.

### Resolution
This issue has been **fixed**.
In `synapsefs/vcs/vcs.py`, the `commit()` function now loads the parent commit's file tree and copies its entries *before* updating it with the newly committed files, preserving the rest of the repository.

## Bug M10: Schema divergence raises raw errors

### Description
Diffing two unalignable models (with completely different architectures or tensor shapes) caused raw, confusing `KeyError` or `RuntimeError` crashes deep in the system.

### Resolution
This issue has been **fixed**.
In `synapsefs/core/artifact.py`, the `create_diff_artifact` function now proactively verifies that every tensor in the target checkpoint exists in the base checkpoint and that their shapes and data types match exactly. If they do not, it raises a clean, readable `SchemaMismatchError`.
