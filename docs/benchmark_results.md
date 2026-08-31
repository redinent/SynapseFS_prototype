# SynapseFS — Benchmark Results After the Audit Fixes

**Date:** 31 August 2026
**Scope:** Measures the behaviour that [`docs/prototype_audit.md`](prototype_audit.md)
quantified, after implementing the fixes for its open findings.

**Policy:** every number below was produced by running code in this repository on the
host described in §0. Nothing is hard-coded, estimated, or carried over from the audit
except the explicitly labelled "audit before" column, which is quoted from
`prototype_audit.md` for comparison. Where a claim could not be tested on this host it
is listed in §10 as unverified rather than asserted.

Reproduce with:

```bash
pip install -e . --no-build-isolation      # AOT-compiles the C++ extension
python3 benchmark_audit_fixes.py --big-mb 256 --json results.json
python3 benchmark_flatten_fix.py
pytest tests/                              # no flags needed
python3 tests/test_suite.py --generate
```

---

## 0. Environment

| | |
|---|---|
| Python | 3.11.15 |
| torch | 2.13.0+cu130 |
| CUDA available | **No** — CPU only |
| CPUs | 4 |
| RAM | 16 GB total |
| FUSE | `/dev/fuse` + `fusermount3` present — **all mount numbers are real kernel mounts**, not in-process calls |
| C++ extension | compiled AOT by `pip install -e .`; `range_coder_ext` imports |

The audit ran on a 32-core / 15 GB host. Wall-clock figures are therefore **not**
directly comparable to the audit's; ratios and correctness results are.

---

## 1. Test suite status

| Suite | At audit time | Now |
|---|---|---|
| `pytest tests/` (no flags) | **could not run** — 18 collection errors from `test_suite.py` | **141 passed, 0 failed, 0 errors** |
| `pytest tests/ --ignore=tests/test_suite.py` | 20 passed, **1 failed** (`test_consistency.py`) | 141 passed, 0 failed |
| `python3 tests/test_suite.py --generate` | 17 passed, **1 failed** (`compression_methods`) | **18 passed, 0 failed** |

The cross-cutting **consistency requirement** (checkout SHA-256 == mount SHA-256) passes
for both full-blob and delta commits, through a real FUSE mount, in
`tests/test_consistency.py` and again in `tests/test_audit_fixes.py`.

`pytest tests/` needing no flags is itself a fix: `tests/test_suite.py` is a standalone
runner whose `test_*` functions take positional `(results, fixtures)` arguments, which
pytest read as fixture requests. It is now excluded from collection (`tests/conftest.py`)
and driven as a subprocess by `tests/test_standalone_suite.py`, so it is covered rather
than merely skipped.

**New regression coverage:** `tests/test_audit_fixes.py` — 57 tests, one or more per
audit finding, deliberately exercising the layers where the audit found the failures
hiding: the FUSE boundary, the CLI as a subprocess, non-float dtypes, and config-driven
topology.

---

## 2. Codec input types (audit C2)

Every codec, every buffer type, 4096-element fp16 residual:

| codec | `bytes` | `memoryview` | `bytearray` | `memoryview` slice |
|---|---|---|---|---|
| `fmpp` | exact | **exact** | exact | exact |
| `range_cpp` | exact | **exact** | exact | exact |
| `bg_range` | exact | **exact** | exact | exact |
| `zigzag_bg_range` | exact | **exact** | exact | exact |
| `lzma` / `zstd` / `zlib` | exact | exact | exact | exact |

**Audit before:** the four C++ codecs raised
`TypeError: incompatible function arguments` on `memoryview`, which was the direct cause
of `EIO` on every syndiff read through the mount and of the one failing pytest test. The
earlier partial fix converted at the mount's call site only; the pybind11 signatures
still rejected every other caller.

**Now:** the decoders take `py::buffer` (`ByteInput` in `csrc/range_coder.cpp`), so any
C-contiguous single-byte buffer works. A **non**-contiguous buffer raises
`ValueError: expected a contiguous byte buffer` rather than being misread. The mount now
passes its mmap slices straight through — one fewer full copy of every payload per
tensor read.

`method="zlib"` and any unrecognised method name (audit H5) also work now: `import zlib`
is at module scope, and an unknown name raises
`ValueError: Unknown compression method '…'. Supported methods: …` instead of
`NameError: name 'zlib' is not defined`.

---

## 3. dtype coverage (audit M1)

A real `nn.Sequential` BatchNorm CNN, trained forward passes so `num_batches_tracked`
(int64) is populated, then perturbed and diffed:

| | |
|---|---|
| int64 tensors present | 2 (`1.num_batches_tracked`, `4.num_batches_tracked`) |
| codec chosen for them | `raw_lzma` (verbatim passthrough) |
| raw checkpoint | 841 872 B |
| `.syndiff` | 441 406 B (**52.4 %** of raw) |
| reconstruction | **byte-exact** (SHA-256 match) |

**Audit before:** `TypeError: Unsupported dtype for compression: torch.int64` — the whole
diff aborted, and under the VCS the checkpoint silently degraded to a full blob.

Dtypes with no monotonic float→int bijection (int8/16/32/64, uint8, bool) are now stored
verbatim per tensor, with the codec recorded in the container so decode never has to
re-derive the decision. fp16 / bf16 / fp32 are unchanged.

---

## 4. `config.json`-driven topology (audit H6, H1)

`load_config` was dead code and both `config` and `config_path` were accepted and
ignored. The config is now parsed and is authoritative for **layer succession and
flatten boundaries** — the two things shape heuristics cannot see. 1-D parameter binding
stays name/shape driven.

### 4.1 Where it matters: interleaved module paths

`features.*` / `classifier.*` (VGG/AlexNet convention). `conv 3→32`, `conv 32→64`,
flatten, `linear 4096→512`, fp16, with a function-preserving permutation of the
64-channel conv group that crosses the flatten:

| topology source | correlation | L2 reduction | artifact / raw | byte-exact |
|---|---|---|---|---|
| shape heuristic | 0.0543 | 2.74 % | **91.6 %** | ✅ |
| **`config.json`** | **1.0000** | **100.00 %** | **0.4 %** | ✅ |

A **247× smaller artifact** (3 878 642 B → 15 722 B) on the same pair. Both reconstruct
byte-exactly — the heuristic's failure costs compression, never correctness.

Two distinct defects caused the heuristic's 0.0543:

1. `_depth_sort_key` sorts on embedded integers, so `classifier.0` sorts *between* the
   two conv layers. No axis-1 link was formed at all, and the `deepest_conv` guard then
   suppressed the flatten link as designed (fail-safe, but useless).
2. PCD is coordinate descent, so a group solved against a still-scrambled neighbour
   settles on a wrong permutation. The classifier head was being solved *before* the
   layer feeding it. Groups are now emitted in the config's graph order.

### 4.2 Safety: the config can never make things worse

| check | result |
|---|---|
| shipped `mlp_sample` — config vs heuristic groups | **identical** |
| shipped `cnn_sample` — config vs heuristic groups | **identical** |
| a config that does not describe the checkpoint | ignored; falls back to the heuristic |
| a config whose flatten block size does not divide | refused; no block link invented |

### 4.3 Encode/decode can no longer disagree

The audit's follow-up deferred H6 precisely because a config-driven encode and a
shape-only decode could disagree about a block factor and silently corrupt output. The
`.syndiff` container now carries the **exact permutation groups** the permutations were
computed against (`permutation_groups`), and `apply_diff_artifact` and the FUSE mount
replay them rather than re-deriving topology. Containers without the field still decode
by re-derivation.

The encoding is interned (names once, axes by index): **578 B** for the `cnn_sample`
architecture, versus 1 225 B for the obvious dict-per-axis form.

### 4.4 The flatten fix itself, and the H2 gate

`benchmark_flatten_fix.py`, `cnn_sample_config.json` architecture, fp16, 16-channel conv
group permuted across the flatten. "legacy" reproduces the pre-fix topology:

| mode | codec | corr | L2 red | residual after | artifact / target | gate verdict |
|---|---|---|---|---|---|---|
| legacy | `fmpp` | 0.9530 | 50.92 % | 0.3067 | **108.87 %** | **REJECTED** |
| fixed | `fmpp` | **1.0000** | **100.00 %** | **0.0000** | **31.57 %** | accepted |
| legacy | `lzma` | 0.9530 | 50.92 % | 0.3067 | 96.35 % | accepted |
| fixed | `lzma` | **1.0000** | **100.00 %** | **0.0000** | **19.72 %** | accepted |

The legacy row is the audit's **H2** case verbatim: correlation **0.9530**, far above the
0.40 confidence gate, while emitting an artifact **larger than the checkpoint it
replaces**. Correlation saturates, so no threshold on it catches this.

`create_diff_artifact` now applies a **measured** gate on the artifact it actually
produced. Exceeding `max_payload_ratio` (default 1.0 — never claim a delta bigger than
the file) raises `DeltaNotWorthwhileError` and removes the artifact.
`DeltaNotWorthwhileError` subclasses `UnalignableCheckpointsError`, so `SynapseVCS.commit`
re-anchors with no change. The correlation gate is retained as a cheap pre-filter and is
documented as such.

The legacy `lzma` row at 96.35 % is deliberately *not* rejected by the default: it is a
bad delta but not an indefensible one. `SynapseVCS.ANCHOR_RATIO_THRESHOLD` (0.70) catches
it one level up and re-anchors.

---

## 5. Memory (audit M2, C4)

RSS **growth above a warm process** (fresh subprocess per operation; imports done, then
RSS sampled every 2 ms while the operation runs). 260 MB fp16 checkpoint, largest single
tensor 8 MB.

The warm baseline — interpreter + torch + synapsefs — is **541 MB** on this host and does
not scale with checkpoint size, so it is excluded; including it would swamp every figure.

| operation | RSS growth | × checkpoint | audit before |
|---|---|---|---|
| stream all tensors (pages held) | 245 MB | 0.94× | 3.52× (mmap residency + 3 copies/tensor) |
| **stream all tensors (pages released)** | **17 MB** | **0.07×** | — |
| **`create_diff_artifact`** (2 files open) | **162 MB** | **0.62×** | **3.52×** |
| **`vcs.commit`** (full blob) | **0.15 MB** | **0.001×** | **1.22×** |
| `vcs.commit` (delta vs anchor) | 158 MB | 0.61× | — |
| **`vcs.verify`** | **0.17 MB** | **0.001×** | bounded (already correct) |
| **`vcs.checkout`** (full blob) | **0.15 MB** | **0.001×** | whole blob into RAM |
| `vcs.checkout` (syndiff) | 138 MB | 0.53× | — |

Three changes produced this:

1. **One copy per tensor, not three.** `get_tensor` did
   `bytearray(self.mm[a:b])` → `torch.frombuffer(...)` → `.clone()`. It now fills one
   bytearray from the mmap range and wraps it.
2. **Pages released as each tensor is copied out.** A streaming sweep otherwise leaves
   the whole file resident — clean, file-backed, reclaimable pages, but they still count
   against a peak-RSS metric. `LazySafetensorsReader(..., drop_pages_after_read=True)`
   `madvise(MADV_DONTNEED)`s each tensor's range once copied. Measured in isolation:
   **1.03× → 0.04×** of checkpoint size, at **identical wall time** (0.06 s either way) —
   the re-faults are minor faults served from the page cache. Enabled in
   `create_diff_artifact`, `apply_diff_artifact`, `align_models_pcd_streaming` and the
   mount's base reader; off by default for callers that re-read the same tensors.
3. **Chunked blob I/O.** `commit`/`checkout` hash-and-copy in 64 KB chunks
   (`write_from_path` / `read_to_path`), verifying the digest on the way.

**Extrapolation, and its limits.** The remaining cost scales with the *largest tensor*
and the codec's working set, not with file size. On this fixture `create_diff_artifact`
grows 162 MB for an 8 MB largest tensor. A 7B fp16 model has ~130 MB largest tensors, so
a naive scale-up gives a few GB — but **this is an extrapolation, not a measurement.**
No multi-GB fixture was run on this host (23 GB free disk, 16 GB RAM). See §10.

---

## 6. Virtual filesystem (audit C1, C3, M7, L2, L6, L7)

Real kernel FUSE mount of a **delta (syndiff) commit**, 130 MB fp16 checkpoint:

| | measured | audit before |
|---|---|---|
| **bytes written to disk at mount time** | **0 B (0.0 %)** | 1 575 758 B = **100 % of the checkpoint**, before any read |
| SHA-256 through the mount | **matches** the original and `checkout` | `Input/output error` on every read |
| `mmap` whole file | **matches**, 0.39 s | **Bus error (core dumped)** |
| `safetensors.torch.load_file` | **130 tensors**, 0.045 s | core dumped |
| sequential read | 35.1 MB/s (3.70 s) | — |
| random 4 KB read | 0.120 ms | — |
| **8 concurrent readers** | **all 8 byte-correct**, 0.82 s | — |
| `st_uid` / `st_gid` | correct (mounting user) | omitted → files appeared `root:root` |
| `statfs` (`df`, space checks) | present | absent |
| FUSE daemon peak RSS | 849 MB | 295–316 MB for a 1.5 MB checkpoint |

Clause 3.e ("Strictly No Pre-materialization") is satisfied for anchored repositories:
a `full` blob in the object store is byte-identical to the original `.safetensors`, so
the mount hands its content-addressed path to `LazySafetensorsReader` and the kernel
faults in only the pages actually read. Legacy parent-chained repositories at depth ≥ 2
still reconstruct their base, deliberately, with a warning; re-committing re-anchors.

Also fixed here:

* **M7** — the reader hardcoded `method="fmpp"`. It now honours the container's
  `compression_method` *and* per-tensor codec overrides. Verified byte-exact through a
  real mount for `fmpp`, `lzma`, `zstd` and `zlib`.
* **L6** — LRU eviction popped the evicted tensor's lock, handing the next reader a
  different lock object so two threads could decompress the same tensor concurrently.
  Locks now outlive cache entries (bounded by tensor count).
* **L7** — `read()` linearly scanned every tensor range on every call, an
  O(#tensors) cost per 4 KB request. Ranges are disjoint and ordered, so a sorted index
  plus `bisect` finds the first candidate in O(log n) and stops early.
* Write operations return `EROFS` rather than fusepy's generic `ENOSYS`; `flush`,
  `fsync`, `opendir`, `releasedir` and `access` are implemented.
* A missing `libfuse` raises `OSError` at fusepy import, not `ImportError`. Catching only
  `ImportError` made the whole mount module unimportable on such a host — which broke
  test collection for three files. Both are now caught.

**Honest limitations.** 35 MB/s sequential is warm-page-cache and modest; the daemon's
849 MB peak RSS is 541 MB of torch import plus the 256 MB per-file LRU cache cap and
reconstruction buffers. Neither was optimised, and cold-page-cache throughput could not
be measured (`drop_caches` needs privileges this container lacks).

---

## 7. Storage, lineage and chain depth (audit M3, M5, M9, M4, L1)

Eight commits of a 66 MB fp16 checkpoint with increasing fine-tune drift:

| commit | stored as | reconstruction depth | blob size | % of raw |
|---|---|---|---|---|
| c0 | full | 0 | 69 230 064 B | 100.00 % |
| c1 | syndiff | **1** | 7 079 464 B | 10.23 % |
| c2 | syndiff | **1** | 9 916 570 B | 14.32 % |
| c3 | syndiff | **1** | 11 874 579 B | 17.15 % |
| c4 | syndiff | **1** | 13 382 107 B | 19.33 % |
| c5 | syndiff | **1** | 14 609 601 B | 21.10 % |
| c6 | syndiff | **1** | 15 644 240 B | 22.60 % |
| c7 | syndiff | **1** | 16 539 099 B | 23.89 % |

* **Repository total: 28.6 %** of eight full copies.
* **Every commit checks out byte-exactly** (SHA-256).
* **Reconstruction depth is 1 at every commit** — anchored deltas, not a parent chain.
  Checkout time still rises (0.41 s → 1.98 s), but that tracks delta *size*, which grows
  with drift, not history length. This is what closes audit **M3** (previously linear in
  depth, extrapolated at ~97 s *per level* at 14 GB).
* **Verification: 369 MB/s**, bounded memory, 8 commits / 8 blobs. (The audit measured
  1974 MB/s on a 32-core host; this box has 4 cores.)

Also fixed:

* **M5** — `.synapsefs/tmp` had no GC. `vcs.gc()` and `synapse gc` now sweep staging
  files (with a `--min-age` guard for in-flight operations) and optionally prune
  unreachable objects. Measured: 1 stranded file, 1.0 MB reclaimed, `verify()` still
  passes. `_checkout_file` also cleans up its temporaries on failure, not just on success.
* **M9** — `commit()` was an unlocked read-modify-write of a branch ref. It now holds an
  exclusive `flock` on `.synapsefs/repo.lock` for the whole sequence. Tested with 4
  concurrent committers: **all 5 commits reachable**, none lost.
* **M4** — committing a subset of files no longer drops the others from the tree.
* **L1** — `checkout(<commit-hash>)` now **detaches HEAD**. A commit made there parents
  off the restored state and moves no branch; `checkout(<branch>)` re-attaches.
* **M6** — merge no longer checks out as a side effect, takes `--strategy ours|theirs`,
  and raises a typed `MergeConflictError` carrying the conflicted filenames. The policy
  is written down in [docs/merge_policy.md](merge_policy.md), as the PS clarification
  requires.
* **M10** — schema divergence raises `SchemaMismatchError` rather than a raw `KeyError`
  or `RuntimeError`.

---

## 8. Peer synchronisation (audit C5, Module 4)

66 MB checkpoint, two commits, over the HTTP peer:

| | measured | audit before |
|---|---|---|
| first pull | 6 objects, 37.47 MB, 0.22 s | 12 objects (works) |
| second pull (differential) | **0 objects, 0 B** | 0 objects (works) |
| pulled repo checkout | **byte-exact** | byte-exact |
| **corrupted object from a peer** | **rejected; ref not advanced; 0 objects stored** | **stored under the wrong hash, ref advanced to a dangling commit** |
| **first push** | **6 objects, 37.47 MB, 0.43 s** | **push did not exist** |
| second push (idempotent) | **0 objects** | — |
| receiver `verify()` after push | **passes** | — |
| push to a read-only peer | **HTTP 403** | — |

`SynapseSyncClient.fetch` stages each object to disk in 1 MB chunks, hashing as it goes,
and publishes it only if the digest matches the content address it was requested under
(`write_stream_expecting`). The branch ref moves only after every object is present and
verified. A malicious peer that flips one byte now fails the transfer with
`ValueError: Object hash mismatch` and leaves the repository untouched — where before it
left 12 junk objects and a branch pointing at a commit the repo did not have.

`push` is the mirror image: ask what the peer has, send the difference in chunks, and
move its ref last. The **receiver** re-verifies every object's content address, so the
guarantee does not depend on the sender. A peer serves read-only unless started with
`allow_push=True` (`synapse serve --allow-push`), and refuses a non-fast-forward push.

Neither side buffers a whole object: a 14 GB base blob moves in 1 MB pieces in both
directions.

---

## 9. Command-line interface (audit H3, H4)

All **14** subcommands registered and exiting 0:

| | |
|---|---|
| worked before | `init`, `commit`, `branch`, `log`, `verify`, `merge` |
| **crashed before** | `checkout` — printed `len(tree.blobs)`; `Tree` has `.entries`, so every checkout raised `AttributeError` and **exited 1** *after* restoring the files |
| **absent before** | `push`, `pull`, `serve`, `mount`, `unmount` |
| added beyond the audit's list | `status`, `gc` |

Verified end-to-end as subprocesses, including a full `serve` → `pull` → commit →
`push` round trip between two repositories, and a real `mount` / `unmount` cycle with
`sha256sum`, `df` and `safetensors.torch.load_file` run against the mount point.

`synapse serve` binds `127.0.0.1:9418` read-only by default; `--host 0.0.0.0` and
`--allow-push` are explicit opt-ins.

---

## 10. Still open — measured limits and unverified claims

Stated plainly, because the audit's central complaint was documentation that claimed more
than it had shown.

**Not fixed, deliberately:**

* **Legacy parent-chained repositories** (written before anchoring) still reconstruct
  their base at mount time when depth ≥ 2. Retained for backward compatibility, with a
  warning. Re-committing re-anchors the file.
* **`_depth_sort_key` still sorts on embedded integers.** Interleaved module paths get an
  unreliable depth order *without* a `config.json`. The `deepest_conv` guard makes this
  fail safe — the boundary is left unlinked, so compression is suboptimal but never
  incorrect — and §4.1 shows a config removes the problem entirely. A full fix means
  graph-based topology inference.
* **ResNet skip-connection locking** remains heuristic. The PS clarification makes it
  optional; the shipped fixtures contain no multi-branch graphs.

**Unverified — needs an environment this host does not provide:**

| item | why | how to verify |
|---|---|---|
| **7B-scale behaviour** (RAM, wall clock, OOM) | largest fixture run here was 260 MB; 16 GB RAM, 23 GB free disk | generate a ~14 GB fp16 fixture; re-run §5 and §7 |
| **All GPU / CUDA Tensor-Core claims** | `torch.cuda.is_available() == False` on this host and on the audit's | re-run on a CUDA box; confirm the ≤8 GB VRAM budget |
| **Cold-page-cache mount throughput** (graded) | `drop_caches` needs privileges this container lacks | `sync; echo 3 > /proc/sys/vm/drop_caches`, then time `mmap` reads through the mount |
| **`transformers.AutoModel.from_pretrained` on the mount** | needs `transformers` + a real model directory | install and mount a converted checkpoint |
| **Concurrent peer syncs** | untested | two clients pulling while a third pushes |
| **`align_greedy` (N > 1024)** | no fixture reaches it | a >1024-wide hidden layer; compare against Hungarian |
| **Real evaluation-fixture topology** | only the two sample checkpoints exist | run against the actual graded fixtures |

**Measured but not optimised:**

* Mount sequential read **35 MB/s** (warm cache), FUSE daemon peak RSS **849 MB** of which
  541 MB is the torch import and 256 MB is the per-file LRU cache cap. Both are graded
  metrics and both have obvious headroom (a smaller default cache, a leaner daemon
  process that does not import torch eagerly).
* `create_diff_artifact` at **0.62×** checkpoint size is the largest remaining memory
  consumer; it scales with the largest tensor, not the file.
* Per-tensor `fmpp` overhead is ~272–294 B even for an all-zero delta. Negligible for a
  7B model (~300 tensors ⇒ ~90 KB) but it dominates the small fixtures, which is most of
  why the 24 KB CNN fixture reports 31.6 % rather than a few percent.

---

## 11. Defects found while fixing, not in the original audit

Two were found by making the tests actually run.

**The fixture generator emitted non-recoverable permutations.**
`tests/generate_fixtures.py::permute_checkpoint` ordered weights with `sorted()`, i.e.
alphabetically, so `head.weight` came **first**: its output was permuted with nothing
consuming it, and `layers.5`'s permutation never reached `head.weight`'s input axis. It
also permuted only `.running_mean`/`.running_var` sharing the weight's own prefix, so
`Sequential(Linear, BatchNorm)` layouts left the normalisation parameters behind. The
result was a "permuted" checkpoint that is not a relabelling of the base at all — no
aligner can undo it.

`test_suite.py::alignment_permuted` was reporting that as an alignment failure:

| fixture | before | after |
|---|---|---|
| permuted | corr 0.7881, L2 red 53.97 % | **corr 1.0000, L2 red 100.00 %** |
| fine-tuned + permuted (hardest) | — | **corr 1.0000, L2 red 99.65 %** |

`--generate` also documented itself as "Force regenerate fixtures" while only deciding
*whether to call* the generator, which then returned cached paths anyway — so the fix
appeared to do nothing until the fixture directory was deleted by hand. Both fixed.

**A BatchNorm heuristic mis-bound biases in plain MLPs.**
`infer_permutation_groups` bound `layers.N+1.bias` into layer N's group whenever the
index followed — a rule written for `Sequential(Linear, BatchNorm)`, where `layers.N+1`
is a normalisation with no weight of its own. In a plain MLP `layers.N+1` is the next
Linear, so its bias was pulled into the previous layer's group *as well as* its own,
contaminating that group's Hungarian cost. Now a 1-D parameter under a module that owns a
2D/4D weight can only be claimed by that layer.

**Also removed:** `synapsefs/vcs/stress_test.py` (audit L4). It was never imported and
re-implemented its own mock `Tree`/`Commit`/`TreeEntry` dataclasses, so it tested nothing
in the real codebase while duplicating model definitions that could drift.
`tests/test_suite.py` already stress-tests the real VCS (`many_commits`, `branch_stress`,
`crash_resilience`).

---

## 12. Summary against the audit's findings

| # | Finding | Status |
|---|---|---|
| **C1** | mount returns `memoryview` | fixed (was already) — verified through a real mount |
| **C2** | C++ codecs reject `memoryview` | **fixed at the signature**, not just the call site |
| **C3** | mount pre-materializes the base | fixed for anchored repos — **0 bytes** at mount, measured |
| **C4** | whole-blob RAM buffering | **fixed** — commit/checkout of a full blob now 0.001× checkpoint |
| **C5** | unverified sync receipts | fixed — corrupted object rejected, ref not advanced, 0 junk stored |
| **H1** | conv→flatten→linear unlinked | fixed (was already); config.json extends it to interleaved naming |
| **H2** | 0.40 gate passes unaligned pairs | **fixed** — measured artifact-size gate, `DeltaNotWorthwhileError` |
| **H3** | 5 of 12 CLI subcommands missing | **fixed** — 14 subcommands, all exit 0 |
| **H4** | `synapse checkout` crashes | **fixed** — `tree.blobs` → `tree.entries` |
| **H5** | `zlib` `NameError` | **fixed** — module-scope import + explicit method validation |
| **H6** | `config.json` never parsed | **fixed** — 247× smaller artifact where it matters; groups persisted |
| **M1** | int64 aborts the diff | **fixed** — verbatim passthrough, per-tensor codec |
| **M2** | peak RSS 352 % of checkpoint | **fixed** — 0.62× diffing, 0.07× streaming |
| **M3** | linear chain-depth cost | resolved — depth 1 at every commit, measured |
| **M4** | subset commit deletes files | fixed (was already) — regression test added |
| **M5** | orphaned `tmp/` files | **fixed** — `gc()` + `synapse gc` + cleanup on failure |
| **M6** | merge policy undocumented | **fixed** — `docs/merge_policy.md`, `--ours`/`--theirs`, no side-effect checkout |
| **M7** | mount ignores `compression_method` | fixed — verified through a real mount for 4 codecs |
| **M8** | docs contradict reality | **fixed** — `progress/*` corrected, hard-coded `[PASS]` verdicts replaced |
| **M9** | no locking on concurrent commits | **fixed** — `flock`; 4-way concurrent commit loses nothing |
| **M10** | raw errors on schema divergence | fixed (was already) — `SchemaMismatchError` |
| **L1** | no detached HEAD | **fixed** |
| **L2** | `getattr` omits uid/gid; no statfs | **fixed** — plus flush/fsync/opendir/access/EROFS |
| **L3** | ~280 B `fmpp` overhead per tensor | not fixed — inherent to the codec; quantified in §10 |
| **L4** | orphaned `stress_test.py` | **fixed** — removed |
| **L5** | dead MSVC monkey-patch in `setup.py` | not fixed — harmless on Linux |
| **L6** | LRU eviction pops in-use locks | **fixed** |
| **L7** | `read()` scans all ranges | **fixed** — sorted interval index |
| **L8** | `test_suite.py` not pytest-collectable | **fixed** — `pytest tests/` needs no flags |
