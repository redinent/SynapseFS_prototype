# Task 1 — Requirement Analysis: what `SynapseFS.md` actually demands

This is a line-by-line pass over the Problem Statement, extracting every clause that
states a **measurable** constraint or a **gradeable** metric. Each row gets a stable
requirement ID. `run_benchmarks.py` carries the same registry in code
(`REQUIREMENTS`), so every benchmark block names the ID it is testing and the JSON
report can be diffed against this table.

Three kinds of row appear:

* **HARD** — a pass/fail constraint. The PS states or implies a threshold, and
  violating it is a failure regardless of how good every other number is.
* **MEASURE** — a graded quantity with no stated threshold ("wall-clock time",
  "residual ratio"). We benchmark it and report; lower/higher is better, but there is
  no line to cross. Where a sensible line exists, the harness applies a *self-imposed*
  target and marks it with `*` so nobody mistakes our number for the PS's — and where
  it does not, the row carries no verdict at all rather than an invented one. The
  self-imposed targets are drawn from the system's own decision boundaries where
  possible (e.g. `SynapseVCS.ANCHOR_RATIO_THRESHOLD` for the residual ratio), so the
  benchmark and the implementation cannot drift apart.
* **STRUCTURAL** — a capability that either exists or does not (e.g. "the CLI must
  implement `serve`"). Verified by exercising it, not by timing it.

---

## Architecture scope, and which thresholds are enforced

The PS fixes the architecture scope twice, and the second time narrows it:

* *Architecture Scope*: "Solutions must support alignment and versioning for standard
  MLPs and CNN architectures (e.g. ResNet-style blocks with convolutional,
  batch-norm/layer-norm, and linear layers)."
* *New clarifications*: "mandatory fixtures will not contain ResNet-style skip
  connections, multi-branch graphs, `add`, or concatenation nodes. Supporting these
  remains optional."

So the harness benchmarks four architectures and enforces thresholds on two:

| Fixture | What it is | Thresholds |
|---------|-----------|-----------|
| `mlp` | `layers.{i}.weight/bias` stack plus a head | **enforced** |
| `cnn` | `conv{i}` / `bn{i}` / `fc`, ending `conv → flatten → linear`. Torchvision-ResNet naming, no skip connections — the mandatory CNN shape | **enforced** |
| `cnn_seq` | The same network under `nn.Sequential` positional naming (`features.0` conv, `features.1` batch-norm, `classifier`), as torchvision VGG and AlexNet emit | reported, not enforced |
| `resnet` | ResNet blocks *with* `downsample` shortcut convolutions — the multi-branch case the clarification declares optional | reported, not enforced |

The two unenforced fixtures are still run, and their real numbers are still reported
with the reason attached to every line. They exist to locate the edge of the topology
parser's coverage, which is more useful than a sweep that only contains cases known to
pass. `MANDATORY_ARCHS` in `bench/bench_alignment.py` is the single place this
distinction lives.

The `cnn` presets are narrower than the `mlp` presets sharing the same scale label
(convolution parameter counts grow with channel² not width²), so figures and tables key
off measured parameter counts rather than the label.

## Module 1 — Isomorphic Alignment Engine

| ID | PS clause | What it demands | Kind | Metric | Threshold |
|----|-----------|-----------------|------|--------|-----------|
| `M1.a` | 1.a | Recover the correspondence between hidden neurons of two checkpoints of the same architecture | HARD | Permutation-recovery accuracy = fraction of group elements whose recovered index equals the ground-truth index, over a fixture permuted by a known, function-preserving relabelling. Ground truth is recorded by the fixture generator, independently of the code under test; the convention is `target_row[i] == base_row[gt[i]]`, so a correct solver returns `argsort(gt)` | 100 % on the enforced architectures; reported for the optional ones |
| `M1.b` | 1.b | Parse topology from an accompanying `config.json`; design against that general shape | STRUCTURAL | Each architecture is aligned once per topology source and the results compared: a complete `config.json`, the name/shape heuristic with the config suppressed, and a `config.json` with the `flatten` node omitted. Grouping is compared on **axis sets**, not group ids and sizes — two derivations can agree on both while one has dropped an axis | config and heuristic must produce identical axis sets; an incomplete config must be caught by the confidence gate rather than silently mis-grouped |
| `M1.c` | 1.c | Correspondence must cover weight rows *and* columns, conv filter/channel indices, and the matching permutation of bias + BN/LN affine and running statistics | HARD | Coverage = fraction of permutable tensor axes that belong to some group; plus a structural check that every BN `weight`/`bias`/`running_mean`/`running_var` shares its producing layer's group | 100 % of BN params co-grouped; every hidden layer's output axis grouped with the next layer's input axis |
| `M1.d` | 1.d | Where the permutation is non-unique, any functionally valid one that reconstructs the target is acceptable | HARD | Byte-exact reconstruction on a checkpoint containing duplicated (tied) rows, where index-wise permutation accuracy is *not* well defined | SHA-256 match |
| `M1.e` | 1.e | The artifact captures only the genuine functional difference; it stays small when the models are semantically close **regardless of neuron indexing** | HARD | Two ratios: `r_perm` = artifact/checkpoint for a purely permuted pair, and the pair (`r_ft`, `r_ft_perm`) for a fine-tuned pair with and without an added permutation | `r_perm` near zero; `r_ft_perm` ≈ `r_ft` (permutation must add ~no cost) |
| `M1.f` | 1.f | Reconstruction is byte-for-byte identical to the target `.safetensors`, **including headers and metadata** | HARD | SHA-256(reconstructed) == SHA-256(target), and a separate byte-level compare of the header region | exact equality, every fixture, every scale |
| `M1.g` | 1.g | The artifact is self-sufficient: it stores the correspondence; alignment is **not** re-inferred at reconstruction time | HARD | Container carries `permutations` and `permutation_groups`; reconstruction succeeds with `infer_permutation_groups` monkey-patched to raise | reconstruction still byte-exact with topology inference disabled |
| `M1.h` | 1.h | Recognise non-alignable checkpoints and report explicitly, rather than forcing a low-confidence match | HARD | Confusion matrix over labelled pairs: unrelated pairs must raise `UnalignableCheckpointsError`; related pairs must not | 0 false accepts, 0 false rejects |
| `M1.i` | 1.i | Hold across meaningfully different scales in 50M–7B; demonstrate on a small *and* a large model of the same family; out-of-core when the checkpoint exceeds the RAM budget | HARD | Scale sweep: every metric above re-measured at each scale; peak RSS recorded per scale | all HARD rows pass at every scale; RSS bounded (see `EV1.a.ii`) |
| `EV1.a.ii` | Eval 1.a.ii | Must complete within 16 GB system RAM and 8 GB VRAM at fixture sizes up to ~7B; OOM is a fail | HARD | Peak RSS of the alignment/diff process (OS high-water mark, not a sample) | < 16 GiB absolute; self-imposed: peak RSS above interpreter baseline < 1.0x checkpoint size, demonstrating streaming rather than whole-file loading |
| `EV1.a.iii` | Eval 1.a.iii | fp16/bf16 precision; alignment must stream layer pairs from disk, not load whole checkpoints | HARD | Three measurements, and the verdict deliberately rests on the portable one. **(a) Structural working set** — arithmetic over the algorithm: the streaming path holds one float32 tensor pair plus one group's `N×N` similarity matrix, the in-memory variant holds both checkpoints plus the working copy it mutates. **(b) Measured head-to-head** — `align_models_pcd` actually run on the same fixture on the same host, peak RSS compared. **(c) Fitted slope** of peak-RSS-above-baseline against checkpoint size | The bound is governed by the *widest layer*, not the parameter count, so it is judged on the trend: the bound must fall as a fraction of the checkpoint as scale grows, and must be below the in-memory requirement at the largest scale. (b) and (c) are enforced only where `mmap.madvise` exists — see the caveats — and reported everywhere |
| `EV1.b` | Eval 1.b | Alignment wall-clock time | MEASURE | Seconds and seconds-per-GB per scale, plus the assignment-solve cost isolated on synthetic matrices so the O(n³) term can be separated from the O(n²d) Gram accumulation | **no threshold.** The PS states none, and the dominant term is the similarity matmul — precisely what the 8 GB of VRAM the PS budgets would accelerate. Inventing a pass mark on CPU-only hardware would be inventing a verdict, so the figure is reported with the device recorded beside it |
| `EV1.c` | Eval 1.c | Residual ratio — residual block size relative to original checkpoint | MEASURE | `artifact_bytes / checkpoint_bytes`, reported both as payload-only and whole-container | reported; self-imposed target < 0.70 (the value `SynapseVCS.ANCHOR_RATIO_THRESHOLD` uses to decide a delta was worth storing) |

## Module 2 — Verifiable Storage and Lineage

| ID | PS clause | What it demands | Kind | Metric | Threshold |
|----|-----------|-----------------|------|--------|-----------|
| `M2.a` | 2.a | Any tampering with any part of stored history is reliably detected | HARD | Detection rate over a tamper matrix (bit flip, truncation, append, whole-object substitution, tampered tree, tampered commit) | 100 % detected |
| `M2.b` | 2.b | Content-addressable storage rejecting both bit-rot **and** malicious block injection from a compromised peer | HARD | The tamper matrix above (bit-rot) plus an end-to-end hostile-peer test: a peer that serves wrong bytes under a correct hash | object rejected, not stored, local ref not advanced |
| `M2.c` | 2.c | Content addressing detects any mismatch between stored bytes and expected hash under the accepted lineage | HARD | Same as `M2.a`, evaluated through `verify()` rather than through the loader | 100 % detected |
| `M2.d` | 2.d | Verifying full lineage must be fast at multi-gigabyte scale | MEASURE | `verify()` throughput in MB/s over the whole reachable object set, plus absolute wall-clock; extrapolated to a stated multi-GB history | reported; self-imposed target ≥ 200 MB/s (SHA-256 streaming, 64 KiB chunks) |
| `M2.e` | 2.e | Enough lineage retained to reconstruct **any** previously stored version exactly | HARD | For an N-commit history, check out every commit and compare SHA-256 against the originally committed file | N/N exact |
| `M2.f` | 2.f | Branching (two commits sharing a parent); walk and verify any branch, not just a linear chain | HARD | Build a diverging DAG; `verify(branch)` on each branch; `log` on each branch | both branches verify; commit counts correct |
| `M2.g` | 2.g | Merge two branches by reconciling commit DAGs (three-way or fast-forward) | STRUCTURAL | Exercise fast-forward, clean three-way, and conflicting three-way merges | FF advances ref, clean merge produces a two-parent commit, conflict is reported not silently resolved |
| `M2.h` | 2.h | A crash/forced kill mid-write must never leave history corrupted or unverifiable; on restart, recover cleanly or safely refuse | HARD | Hard-kill a committing process at randomised offsets; then `verify()` and re-`commit()` in a fresh process | 0 corrupted repositories over the trial set; repository remains writable afterwards |

## Module 3 — Transparent Filesystem Access Layer

| ID | PS clause | What it demands | Kind | Metric | Threshold |
|----|-----------|-----------------|------|--------|-----------|
| `M3.a` | 3.a | Linux is the target OS for FUSE/mmap | STRUCTURAL | Recorded as a platform note; on non-Linux the harness drives `VirtualSafetensorsReader` directly, which is the same code path FUSE calls into | reported |
| `M3.b` | 3.b | Mount is POSIX-compliant enough that `safetensors.torch.load_file()` works unmodified | HARD | Feed the mount's byte stream to the stock `safetensors` library and compare every tensor against the original | all tensors bit-identical |
| `M3.c` | 3.c | Read-only; compliance graded on `open`, `read`, `mmap`, `lseek`, `stat`, `close` | STRUCTURAL | The FUSE operations object is constructed and each call **invoked**: `getattr` (size must be the reconstructed length, not the stored delta's), `open(O_RDONLY)` + `read` + `release`, `readdir`, `statfs`, and every mutating operation. `hasattr(ops, "write")` is deliberately *not* the test — the class defines all fourteen mutating ops precisely so they raise `EROFS` instead of fusepy's generic `ENOSYS`, so inspection would score correct behaviour as a failure | reads return correct data; `open(O_WRONLY)` and `access(W_OK)` return `EACCES`; a missing path returns `ENOENT`; all fourteen mutating operations return `EROFS`; mode bits carry no write permission; `statfs` reports zero free space |
| `M3.d` | 3.d | Reconstruct requested tensor **regions** on the fly from base + residual | HARD | Read a byte range covering exactly one tensor and count how many tensors got reconstructed | only the intersecting tensors reconstructed (locality ratio ≈ intersecting/total) |
| `M3.e` | 3.e | **Strictly no pre-materialization** — nothing reconstructed to disk on mount; benchmarked from a cold page cache | HARD | (a) bytes written to disk by the process across mount + full read; (b) any new file in the repo ≥ 1 MiB; (c) peak RSS during a full sequential read | 0 checkpoint-sized files created; write bytes ≈ 0; peak RSS bounded by the LRU cap, not by file size |
| `M3.f` | 3.f | Multiple concurrent readers all get correct data, no crashes, no races | HARD | N threads issuing randomised overlapping reads against a cold reader; every returned byte compared to ground truth | 100 % byte-correct, 0 exceptions |
| `EV2.b` | Eval 2.b | `mmap`/read throughput and latency under dynamic reconstruction load | MEASURE | Cold and warm sequential throughput (MB/s) at several block sizes; p50/p95/p99 latency for 4 KiB random reads | reported |
| `EV2.c` | Eval 2.c | Daemon peak RSS **and CPU utilisation** during sustained I/O | MEASURE / HARD | Peak RSS of the reader process during a sustained read loop, plus mean CPU % | RSS must stay under the 16 GB budget and under (LRU cap + baseline + one tensor); CPU reported |
| `RC` | Consistency Requirement | A checkpoint restored via checkout and the same checkpoint read through the mount must be byte-identical | HARD | SHA-256(checkout output) == SHA-256(streamed mount bytes) == SHA-256(original) | three-way equality |

## Module 4 — Distributed Networking

| ID | PS clause | What it demands | Kind | Metric | Threshold |
|----|-----------|-----------------|------|--------|-----------|
| `M4.a` | 4.a | Two peers sync history transferring only blocks the peer lacks | HARD | Bytes and object count transferred on (i) a first full sync, (ii) an immediately repeated sync, (iii) a sync after one new delta commit | (ii) must transfer 0 objects / 0 bytes; (iii) must transfer only the new objects |
| `M4.b` | 4.b | An interrupted sync leaves both peers recoverable; resuming must not re-transfer received data and must not corrupt history | HARD | Interrupt a fetch after *k* objects, then resume: count re-transferred objects; `verify()` both peers at every stage | re-transferred objects == 0; both peers verify at every stage; the interrupted peer's ref never advanced to an incomplete commit |
| `M4.c` | 4.c | Content-addressed block diffing implemented in-team, not delegated to `rsync`/`rclone` | STRUCTURAL | Static check that `compute_missing_objects` / `collect_reachable_objects` are the mechanism and no external sync tool is invoked | no external sync binary in the dependency or call graph |
| `EV4.b` | Eval 4.b | Efficiency of differential transfer | MEASURE | `transferred_bytes / full_checkpoint_bytes` for the incremental sync; sync throughput MB/s | reported; self-imposed target: incremental transfer < 0.70x of a full checkpoint |

## Deliverables — CLI

| ID | PS clause | What it demands | Kind | Metric | Threshold |
|----|-----------|-----------------|------|--------|-----------|
| `CLI` | Deliverables / Eval 4.a | A binary implementing `init`, `commit`, `checkout`, `branch`, `log`, `verify`, `push`, `pull`, `serve`, `merge`, `mount`, `unmount` | STRUCTURAL | Invoke the installed `synapse` entry point for each subcommand against a real repository and check exit status and effect | all 12 required subcommands present and functional (`status` and `gc` are extras) |
| `EV4.a` | Eval 4.a | Consistency of CLI operations across repository states, including recovery after a simulated mid-write crash | HARD | The CLI smoke matrix run against: empty repo, one-commit repo, multi-branch repo, and a post-crash repo | no non-zero exits outside the deliberately invalid cases |

---

## Metrics the PS does **not** name that we benchmark anyway

The PS grades outcomes, not mechanisms. These are the numbers that explain *why* the
outcomes come out the way they do, and they are what a reviewer will ask about in
Q&A. Each is measured by `run_benchmarks.py`.

| ID | Metric | Why it is load-bearing |
|----|--------|------------------------|
| `X.fmdelta` | Ablation: residual size with the FM-Delta float→ordered-int mapping vs a plain byte-wise diff of the same aligned tensors | Directly quantifies the PS's *first* stated problem ("a non-trivial update flips some of its bytes"). Without this number, "we use FM-Delta" is an assertion. |
| `X.perm` | Ablation: residual size with alignment vs with alignment disabled, on the same permuted pair | Quantifies the PS's *second* stated problem (permutation invariance). This is the single most important graph in the report. |
| `X.codec` | Codec matrix: `fmpp`, `range_cpp`, `zigzag_bg_range`, `bg_range`, `lzma`, `zlib` (and `zstd` when installed) — ratio, encode MB/s, decode MB/s | Justifies picking the C++ FM++ range coder over an off-the-shelf compressor, which Eval 5.a.ii explicitly asks teams to defend. |
| `X.hungarian` | Hungarian (Jonker–Volgenant) solve time vs group size, separated from similarity accumulation | Identifies which term dominates alignment wall-clock as models scale — the O(n³) LAP or the O(n²·d) Gram accumulation. |
| `X.chain` | Physical checkout wall-clock vs history depth | The storage design claims anchoring keeps reconstruction at one hop. A flat line proves it; a rising line would falsify it. |
| `X.amplify` | Total repository bytes for an N-version history vs N full copies (the Git-LFS/S3 baseline the PS opens with) | The end-user-visible payoff. Reported as a storage-amplification factor. |
| `X.decode` | Reconstruction (decode) throughput, separate from encode | Checkout and mount latency are decode-bound; encode cost is paid once per commit. |
| `X.verify` | SHA-256 verification throughput and its scaling with object count | Backs the `M2.d` extrapolation to multi-GB histories honestly. |
| `X.cold` | Cold- vs warm-page-cache read throughput through the mount | Clause 3.e says benchmarking is from a cold cache; reporting only warm numbers would overstate the mount. |
| `X.locality` | Fraction of the checkpoint reconstructed to serve a single-tensor read | The quantitative form of "reconstruct requested tensor regions" (3.d). |


---

## Measurement caveats that affect how the numbers should be read

Stated here rather than distributed through the output, so they cannot be missed.

**Peak memory is an OS high-water mark, not a sample.** Each measured operation runs in
a freshly spawned interpreter whose only job is that operation, and the child reads its
own `PeakWorkingSetSize` (Windows) or `VmHWM` (Linux) immediately before exiting. A
sampling loop can miss a transient allocation, and peak memory is exactly the metric
where a missed spike is the interesting event.

**Mapped-page accounting is platform-dependent, so the memory verdict is structural.**
`LazySafetensorsReader` releases each tensor's pages with `madvise(MADV_DONTNEED)` after
copying them out, but `mmap.madvise` is Unix-only. On Windows the call is unavailable and
clean mapped file pages stay in the working set, so RSS there tracks file size for reasons
unrelated to whether the algorithm streams.

An earlier version of this suite tried to route around that by comparing *two* RSS
figures — streaming against in-memory — on the assumption that a difference would cancel
the confound. It does not: both variants are inflated, by different amounts, and the
measured comparison came out at 0.90–0.99× on this host, i.e. apparently showing streaming
costing *more*. Nor does private commit charge help; `peak_pagefile` is commit, and
PyTorch's reservations make it larger than RSS.

So `EV1.a.iii` is decided on arithmetic over the algorithm instead, which no operating
system can distort: the streaming path's working set is one float32 tensor pair plus one
group's `N×N` similarity matrix, and both terms are set by the widest layer rather than by
the parameter count. Measured RSS and the fitted slope are still reported — RSS is what
the 16 GiB budget applies to — and are enforced where `madvise` works. On this host the
observed slope of ≈4 decomposes exactly as two mapped-and-unreleased checkpoints, each
upconverted fp16 → fp32 for the similarity accumulation.

One consequence is worth stating because it looks like a failure and is not: the
structural ratio is *unfavourable* at toy scale. On the smallest fixture the widest
permutation group is the 1000-way classifier, so the similarity matrix is 4 MiB against a
0.4 MiB checkpoint. The claim under test is that the bound does not grow with total
parameter count, which is a statement about scaling — hence the enforced form is the trend
across scales plus the comparison at the largest scale, not a pointwise inequality.

**Cold-cache figures are labelled with how the cache was dropped.** On Linux
`posix_fadvise(POSIX_FADV_DONTNEED)` reliably drops a file's clean pages and the label
reads "cold page cache". On Windows, reopening with `FILE_FLAG_NO_BUFFERING` asks the
cache manager to purge the section but reports nothing about whether it did, so the label
reads "best effort" and the cold/warm gap is a lower bound on the true cold penalty.

**Ratios are not enforced below the size at which they mean anything.** A 0.36 MiB
fixture aligns in 78 ms, essentially all of it assignment solves and header parsing;
normalised per gigabyte that is ~220 s/GB, which describes fixed overhead rather than
throughput. The same applies to "RSS growth below checkpoint size", which PyTorch's first
real allocation makes unsatisfiable at sub-MiB sizes. Such points are printed with the
reason stated and marked informational, rather than being quietly included or quietly
dropped.

**Fixtures are synthetic i.i.d. Gaussian weights with independent per-parameter drift.**
That is close to a worst case for entropy coding: real fine-tuning leaves most parameters
nearly untouched and concentrates change in a few layers, giving a residual with far more
mass at zero. Absolute residual ratios here should be read as an upper bound. The
*invariance* result — that adding a relabelling on top of the same drift costs nothing —
is a comparison between two bars from the same fixture and is unaffected.

**The `--quick` profile is for smoke-testing the harness, not for reporting.** It runs one
scale, shortens every loop, and reduces the crash-recovery trial count. Reported runs use
the default sweep.
