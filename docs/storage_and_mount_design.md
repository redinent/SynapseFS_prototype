# Storage Format & Virtual Mount Design

How SynapseFS decides what to store for each commit, and how the read-only virtual
mount reconstructs a checkpoint without ever materialising it. Written alongside the
change that made the mount compliant with PS clause 3.e; see
[prototype_audit.md](prototype_audit.md) for the audit that motivated it.

---

## 1. The requirement

> **3.d** Reconstruct requested tensor regions on-the-fly from base + residual blocks.
> **3.e** *Strictly No Pre-materialization:* You are forbidden from reconstructing and
> saving the entire checkpoint to the disk as a temporary file upon mounting. Tensors
> must be constructed dynamically in RAM/VRAM as page faults or reads occur.

Note what 3.e does **not** say: building tensors in RAM is the required mechanism, not
the violation. The prohibition is on *eager, whole-checkpoint* materialization at mount
time. The operative rule is **be lazy and incremental**.

Two granularity questions follow from that, and they are independent:

| | Question | Answer |
|---|---|---|
| 1 | To serve a read, how much of the **target** do we rebuild? | One tensor (already the case) |
| 2 | To do that, how much of the **base** do we materialize? | Only the tensors we touch (this document) |

Question 1 was already handled: `.syndiff` payloads are per-tensor addressable and
`VirtualSafetensorsReader._get_tensor_bytes` reconstructs a single tensor at a time.
Question 2 was where the violation lived.

## 2. What was wrong

`SynapseFuseOperations._init_virtual_readers` obtained the base as a **file path**, and
the only tool that produces a file at a path is `SynapseVCS._checkout_file` — whose
contract is "reconstruct this whole checkpoint onto disk". A lazy consumer was wired to
an eager producer.

Measured on a 1.58 MB checkpoint, with **zero reads issued** — merely constructing the
mount:

```
.synapsefs/tmp BEFORE mount : []
.synapsefs/tmp AFTER  mount : base_44ffe5ae..._m.safetensors  1575758 bytes
                              -> 100.0% of the checkpoint, valid safetensors
```

`_checkout_file` also does `blob_data = self.backend.read(entry.hash)`, so mounting
loaded the entire base blob into RAM as well as writing it to disk. At 7B fp16 that is
~14 GB written and ~14 GB resident, on every mount.

## 3. Fix 1 — resolve the base from the object store

A `full` blob in `.synapsefs/objects/` **is** the original `.safetensors` file,
byte-for-byte (verified: `sha256(CAS object) == sha256(original)`). So there is nothing
to reconstruct — hand back its content-addressed path and let the existing lazy reader
mmap it. `SynapseFuseOperations._resolve_base_path`:

```python
if base_entry.blob_type == "full":
    return self.vcs.backend.get_path(base_entry.hash)   # zero-copy, zero-write
```

The kernel then faults in only the pages actually read.

**Legacy path.** Repositories written before Fix 2 chain `syndiff → syndiff → … → full`,
so for an intermediate commit there is no stored file to point at and the base genuinely
must be reconstructed. That write is retained for backward compatibility only, emits a
warning, and is never reached by anchored repositories. Re-committing the file
re-anchors it.

## 4. Fix 2 — anchored deltas instead of a parent chain

Fix 1 is only complete if the base is *always* a plain full file. Under the old policy
each commit diffed against its **parent**, so that held only for the first revision.

> **Policy:** a `.syndiff` is always taken against an **anchor** commit that stores the
> file as a full blob. Reconstruction is therefore always exactly one hop. If a delta
> exceeds `ANCHOR_RATIO_THRESHOLD` (0.70) of the raw checkpoint, the file is
> re-anchored — stored full again — which bounds delta growth as a model drifts.

Implemented as `SynapseVCS._find_anchor` (walk `base_commit` links to the full blob) plus
`_anchor_blob_path` (stream the anchor straight from the object store, no temp copy).

### Why: depth cost is linear, distance cost saturates

The tradeoff is delta size versus chain length. Measured over 16 sequential fine-tune
steps, diffing each revision both ways:

| per-step drift | vs parent (steady) | vs anchor (step 1 → 16) | cumulative storage | depth to read v16 |
|---|---|---|---|---|
| 1e-4 | 33.3% | 33.4% → **45.9%** | **+26.0%** | 16 → **1** |
| 1e-3 | 54.1% | 54.1% → **66.8%** | **+16.1%** | 16 → **1** |
| 5e-3 | 68.1% | 68.8% → **81.6%** | **+13.5%** | 16 → **1** |

The delta-vs-distance curve **saturates** rather than growing linearly, because residual
size is dominated by low-mantissa entropy: once drift exceeds mantissa resolution, the
significant-bit count grows only logarithmically with magnitude. So the cost of distance
is bounded while the cost of depth is linear and unbounded. At 14 GB, where a chain level
costs roughly 97 s, depth 16 is ~26 minutes to first read versus ~97 seconds.

Alignment still recovers at distance — with every revision permuted differently,
correlation against the anchor stayed ≥ 0.9998 and reconstruction stayed byte-exact.

Three further points in its favour:

- **The graded residual-ratio metric is unaffected.** The PS measures the residual for
  *two* checkpoints — a single pair, which is depth-1 under either policy. This choice
  only moves repo size across a multi-commit history.
- **Branches share one anchor**, so sibling fine-tunes deduplicate naturally. This
  matches the original design intent — store the oldest file in full and compress all
  fine-tuned versions as forward diffs against it — which the code previously missed by
  diffing against `get_head_commit()` instead.
- **It removes code.** The alternative — a recursive lazy chain — needs a tensor-source
  protocol, per-level readers and a shared cache budget across levels (~130 lines).
  Anchoring achieves the same compliance in ~40, and every real defect found in the
  audit lived at a module boundary.

### Tuning the threshold

0.70 sits above the measured saturation point for realistic drift and below the point
where a delta stops paying for itself. Re-anchoring costs 100% instead of ~70% once, and
resets subsequent deltas to ~33%, so it breaks even after roughly 2–3 commits. It is a
class attribute (`SynapseVCS.ANCHOR_RATIO_THRESHOLD`) and should be re-tuned against
real evaluation fixtures rather than the synthetic Gaussian drift used above — real
fine-tuning updates are structured, so the curve likely saturates sooner.

The threshold also acts as a safety net for alignment failures: a badly-aligned
checkpoint (e.g. a CNN whose `conv → flatten → linear` group is unlinked, which the
audit measured at 94% residual) is now stored as a full blob rather than as a "delta"
larger than the original file.

## 5. Also fixed: the mount could not serve any read

Two `memoryview`/`bytes` defects made every read fail through a real FUSE mount, while
in-process tests passed:

1. `VirtualSafetensorsReader.read()` returned `self.full_blob_bytes[offset:end]`. That
   buffer is a `memoryview` over an mmap, and slicing a memoryview yields another
   memoryview; fusepy passes the result to `ctypes.memmove`, which raised
   `ctypes.ArgumentError` → **EIO** on `read()` and **SIGBUS** on `mmap()`.
2. `fuse_mount` passed `memoryview` payload slices into `decompress_residual`. All four
   C++ codecs (`fmpp`, `range_cpp`, `bg_range`, `zigzag_bg_range`) are bound with
   `py::bytes` and reject them. Only the pure-Python `lzma`/`zstd` fallbacks accepted
   them — which is why the suite, which deliberately exercises those, never noticed.

Both are handled by `VirtualSafetensorsReader._as_bytes`, applied **at the point of
use** — never eagerly over the whole payload map, which would defeat the lazy mmap.

While in that code path, `fuse_mount` now also passes the container's stored
`compression_method` instead of assuming `fmpp`; previously an artifact written with any
other codec would have mounted as silently wrong bytes.

## 6. Measured results

| | Before | After |
|---|---|---|
| Bytes written to `tmp/` at mount | 1575758 (100% of checkpoint) | **0** (anchored repos; see §3 for legacy) |
| RSS cost of mounting | loads whole base blob into RAM | **+5 MB** (278 vs 273 baseline) |
| `read()` through a real FUSE mount | `EIO` | **byte-exact SHA-256** |
| `mmap()` through a real mount | **SIGBUS** (core dump) | works |
| `safetensors.torch.load_file` | **SIGBUS** (core dump) | works |
| 8 concurrent readers | n/a (reads failed) | 8/8 byte-correct |
| Reconstruction depth, 16 commits | up to 16 | **1** |
| Checkout time, v1 → v15 | grew ~12× with depth | **0.035 s → 0.044 s (flat)** |
| Write volume, delta commit (1 GB ckpt) | ~2.0 GB (incl. 1 GB temp base copy) | **~1.0 GB** |
| `pytest tests/` | 20 passed, **1 failed** | **50 passed** |

At 1 GB scale: mount + full sequential read writes **0 bytes**, reconstructs
byte-exactly, and `checkout == mount == original`.

## 7. Not fixed here (deliberate scope)

- **Peak RSS during sustained reads.** Mounting is now ~free, but at the time this was
  measured, a *full* read of a 470 MB checkpoint still peaked at 2316 MB (493%), from
  `LazySafetensorsReader.get_tensor` doing `bytearray(self.mm[a:b])` then `.clone()` —
  three copies per tensor. **Update:** that specific defect is fixed (M2, see
  `docs/benchmark_results.md` §5) — `get_tensor` now fills one `bytearray` from the mmap
  range and wraps it with `torch.frombuffer`, one copy instead of three. The 493% figure
  above predates that fix and has not been re-measured since; the codec still widens
  fp16 deltas to int32 and the LRU tensor cache still holds up to 256 MB per file, so
  sustained-read RSS remains elevated, just not by this specific mechanism anymore.
- **Chunk-level region decode.** A read still reconstructs a whole tensor; for a 262 MB
  embedding that is heavy for a 4 KB page fault. The `fmpp` payload already carries a
  self-describing chunk table (`[4B count][4B×n sizes][chunks]`) and chunks are already
  independently decodable, so this needs a range-decode binding plus storing the residual
  in **target** index order (permute the base rather than the target) so that output
  offsets map to contiguous chunks. No container change is needed for the offsets.
- **The pybind11 codec signatures.** `_as_bytes` fixes the mount, but `encode_*_cxx` /
  `decode_*_cxx` are still declared with `py::bytes` and reject `memoryview`, so any other caller
  passing a buffer gets a `TypeError`. Declaring them `py::buffer` would fix the root cause and
  remove a copy per tensor.
- **Legacy parent-chained repositories** still materialize the base at depth ≥ 2 on mount. The
  warning tells the user to re-commit to re-anchor; there is no automatic migration command.
- Everything else in the audit: the `zlib` import bug, `synapse checkout` crashing on
  `tree.blobs`, missing `push`/`pull`/`serve`/`mount`/`unmount` subcommands, unverified
  sync receipts, `config.json` being ignored, and the `conv → flatten → linear`
  permutation gap.

## 8. Test coverage

`tests/test_anchoring.py` (15 tests) and `tests/test_mount_compliance.py` (14 tests).

The audit's lesson was that the mount bug survived a green suite because tests called
`ops.read()` in-process and only ever diffed a file **against itself** (identity
permutation, all-zero residual). The new tests therefore:

- drive a **real `fusermount` mount** through the kernel, not just the Python objects;
- use a **non-identity permutation with a non-zero residual**, asserting the artifact
  actually contains a non-identity permutation before checking reconstruction;
- assert `.synapsefs/tmp/` stays at **0 bytes** across mount and full read — clause 3.e
  as an executable check;
- additionally make `.synapsefs/tmp/` **read-only**, so any reintroduced write fails
  loudly rather than silently succeeding;
- assert `base_commit` points at the anchor and that reconstruction depth is exactly 1;
- exercise the `ANCHOR_RATIO_THRESHOLD` branch **deterministically** by lowering the threshold.
  This matters: the branch is unreachable by simply drifting the weights, because a large drift
  trips the 0.40 correlation gate first and takes the exception path instead. Mutation-verified —
  disabling the threshold check fails exactly these two tests;
- assert the differ reads the anchor from `objects/` and not from `tmp/`;
- cover a forged **legacy parent-chained** repository, both that it still checks out and
  that committing onto it re-anchors.

Verified by mutation: restoring the pre-fix code makes **17 of the 29 new tests fail**.
Notably `test_mount_matches_checkout_and_original[c0]` still *passes* on the broken code
while its real-FUSE counterpart fails — the exact in-process blind spot that hid the
original defect.
