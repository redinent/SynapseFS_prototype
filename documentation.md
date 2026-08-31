# SynapseFS — Documentation

This is the single entry point for understanding SynapseFS: what it is, what it solves,
what has actually been built (versus what is still rough), how every piece works in
enough detail that a reader who has never seen the codebase can follow it, and an honest
read of the results. It supersedes several older, now-redundant status documents (see
§7); the design docs it leaves in place are cross-referenced throughout.

If you only read one section, read §1 (the problem) and §5 (the results) — everything
in between is "how", these two are "why" and "how well".

---

## 1. What problem is SynapseFS solving?

### 1.1 The setting

Training a neural network doesn't produce one file — it produces a *sequence* of them.
Every checkpoint, every fine-tune, every LoRA merge, every experiment branch is another
multi-gigabyte snapshot of the same underlying model, saved as a `.safetensors` file (a
flat key → tensor map: a JSON header describing names/shapes/dtypes, followed by raw
tensor bytes — see §4.1). A team iterating on a 7B-parameter model for a few months can
easily accumulate hundreds of gigabytes of checkpoints that are, numerically, almost the
same file over and over.

The tools people reach for — Git LFS, the Hugging Face Hub, S3 with versioning — all
treat a checkpoint as an opaque binary blob. They store a full (or near-full) copy of
every version, because the one trick that makes version control cheap for *text* —
line-based diffing — does not work here, for two distinct reasons.

### 1.2 Problem A — floating-point values don't diff like text

A checkpoint's weights are IEEE-754 floats. A routine fine-tuning step nudges a weight
from, say, `0.1234` to `0.1235` — a tiny numeric change — but the *bytes* that represent
those two floats can differ in almost every bit, because floating-point representations
don't vary smoothly with value the way text characters do. A byte-oriented diff tool
(the kind `git` uses) looks at the two files and sees near-total disagreement, even
though the model computes almost the same function. The fix isn't a smarter binary diff
— it's not diffing the *floats* at all, but diffing them in a representation where
"numerically close" reliably means "byte-close" (§4.4).

### 1.3 Problem B — permutation invariance

This is the more interesting problem, and the one that gives SynapseFS its name
("Synapse" ≈ the connection between neurons). Take a hidden layer with neurons
`[A, B, C]`. Swap it to `[C, A, B]`, and permute the very next layer's input weights the
same way to match — the network computes **exactly the same function**. Every output for
every input is identical. But on disk, every weight in both of those layers has moved to
a different offset, so a byte-level comparison says the two files are 100% different.

This means two checkpoints can be mathematically identical and still look like
completely unrelated files to any tool that doesn't know about the symmetry. Training
itself induces this: two runs of the same architecture from different random seeds, or
even the same run resumed on different hardware, can end up with a different but
functionally equivalent neuron ordering. **Before you can diff two checkpoints
meaningfully, you first have to *undo* this relabeling** — figure out which neuron in
checkpoint B corresponds to which neuron in checkpoint A, permute B back into A's
coordinate system, and only then subtract.

### 1.4 What SynapseFS promises

Build a system that:

1. **Discovers the neuron correspondence** between two checkpoints of the same
   architecture (an MLP or a CNN — the graded scope; transformers are explicitly out of
   scope for this problem statement) and uses it to produce a **tiny, exact diff** —
   small when the models are semantically close, regardless of how neurons happen to be
   indexed on disk (Module 1).
2. **Stores that history so it can be cryptographically trusted** — every stored byte is
   content-addressed, tampering is detectable, and a crash mid-write can never corrupt
   the repository (Module 2).
3. **Exposes any stored checkpoint as an ordinary read-only file** that unmodified
   PyTorch / `safetensors` / `transformers` code can `open()`, `read()`, and `mmap()`,
   without ever writing a reconstructed copy to disk (Module 3).
4. **Lets two machines exchange only the checkpoint data they don't already have**,
   using a block-diffing protocol the team wrote itself rather than delegating to
   `rsync` (Module 4).

All of it wrapped in a Git-shaped CLI (`init`, `commit`, `checkout`, `branch`, `log`,
`verify`, `merge`, `push`, `pull`, `serve`, `mount`, `unmount`, `status`, `gc`), and every
reconstruction — via `checkout` or via the mount — must be **byte-for-byte identical**
to the original file, headers and all. The full graded requirements live in
[SynapseFS.md](SynapseFS.md); this document explains what was built against them and
why.

---

## 2. System at a glance

```
base.safetensors ─┐
                  ├─> LazySafetensorsReader (mmap, one tensor at a time, never the whole file)
target.safetensors┘        │
                           ├─> topology.infer_permutation_groups   (graph from shapes/header, no framework needed)
                           ├─> engine.align_models_pcd_streaming   (per-group Hungarian, iterated — "PCD")
                           ├─> apply permutations to target, subtract base  (now an exact integer subtraction)
                           └─> compression.compress_residual       (int delta → range-coded bytes)
                                      │
                                .syndiff container  (self-describing: header JSON + payloads)
                                      │
              ┌───────────────────────┼───────────────────────┐
        vcs.SynapseVCS          mount/fuse_mount        net/sync
     (Merkle DAG, sha256,   (read-only virtual       (HTTP, content-addressed
      anchored diffs)        .safetensors mount)       block diffing, push/pull)
```

| Layer | File(s) | One-line job |
|---|---|---|
| Graph inference | `synapsefs/parser/topology.py` | Recover "which axes of which tensors move together" from a `.safetensors` header + optional `config.json` |
| Alignment | `synapsefs/alignment/engine.py`, `.../hungarian/` | Find the neuron relabeling that makes two checkpoints line up, via Permutation Coordinate Descent |
| Compression | `synapsefs/core/compression.py`, `.../csrc/range_coder.cpp` | Turn an aligned residual into a small, lossless byte stream |
| Diff container | `synapsefs/core/artifact.py` | Assemble/parse the `.syndiff` format; enforce byte-exactness |
| I/O primitive | `synapsefs/io/safetensors_stream.py` | The one shared, zero-dependency, out-of-core `.safetensors` reader everyone else uses |
| Storage & lineage | `synapsefs/vcs/*.py` | Content-addressed object store, Merkle DAG, commit/branch/merge/verify/gc, the CLI |
| Virtual filesystem | `synapsefs/mount/*.py` | FUSE mount that reconstructs tensors on demand, never pre-materializing |
| Networking | `synapsefs/net/*.py` | Hand-rolled peer sync over HTTP |

---

## 3. What was implemented, per module — problems, tools, and the tradeoffs

Each subsection follows the same shape: **the PS requirement**, **what was built against
it**, **the tools/libraries used and why**, and **the tradeoff that was made and what it
was traded for**.

### 3.1 Module 1 — Isomorphic Alignment Engine (clauses 1.a–1.i)

**Requirement.** Given two checkpoints of the same architecture, find the neuron
correspondence (row/column permutations, conv channels, bias/BatchNorm affine terms),
use it to produce a compact, self-sufficient diff, explicitly refuse to align
checkpoints that aren't meaningfully related, and do all of this out-of-core within a
16 GB RAM / 8 GB VRAM budget.

**What was built.**
- A **topology parser** (`topology.py`) that reads only the `.safetensors` JSON header
  (no PyTorch, no framework) and infers which tensor axes are "the same neuron
  dimension" from shapes, name substrings (`bn`, `norm`, `mean`, `var`, `downsample`,
  `shortcut`), and — when available — a `config.json` describing layer order.
- **Permutation Coordinate Descent (PCD)** (`engine.py`), an iterative algorithm that
  solves one group's optimal relabeling at a time via the Hungarian algorithm
  (`scipy.optimize.linear_sum_assignment`), holding every other group fixed, and repeats
  until nothing changes (§4.3).
- A **correlation-based alignability gate**: if post-alignment correlation is below
  `0.40`, the engine raises `UnalignableCheckpointsError` instead of returning a
  low-confidence guess (clause 1.h).
- A **measured artifact-size gate** (`DeltaNotWorthwhileError`, `max_payload_ratio`) as a
  second line of defense: correlation can look fine (0.93–0.95) while a real topology gap
  (an unlinked conv→flatten→linear boundary) still produces a "delta" bigger than the
  file it's supposed to replace. The gate checks the artifact actually produced, not just
  a proxy metric for it.
- A **custom C++ range coder** (pybind11 extension, AOT-compiled by `pip install -e .`)
  for the actual byte squeezing, because Python-level entropy coding of tens of millions
  of residual values per tensor is too slow to run per-commit.

**Tools and why.** `scipy` for the Hungarian solver (a well-tested, C++-backed shortest
augmenting-path implementation — no reason to hand-roll this); `numpy`/`torch` for
tensor algebra and optional CUDA (alignment auto-uses the GPU when present, permutations
move back to CPU before serialization); a bespoke C++11 `pybind11` extension for entropy
coding, because no existing Python compressor understands "this is a monotonic integer
delta between two IEEE-754 tensors" — the domain-specific transform (§4.4) is the actual
compression win, and it has to be paired with a codec that can exploit it.

**Tradeoffs, and what was prioritized.**
- **PCD over a fully joint optimization.** The true problem — find the single best
  permutation for every group simultaneously — is NP-hard (it's the sum of several
  linear assignment problems coupled through shared axes). PCD is the standard
  relaxation used in the "Git Re-Basin" line of work (§6): fix everything but one group,
  solve that group exactly, move to the next. It isn't guaranteed to find the global
  optimum, but it converges in a handful of iterations in practice and every sub-step is
  an exact, well-understood algorithm. **Correctness and speed were prioritized over
  theoretical optimality** — and empirically, on every synthetic fixture exercised (MLP
  and CNN, up to 67M parameters), it recovers the ground-truth permutation exactly.
- **Shape/name heuristics over full framework introspection.** `.safetensors` is
  deliberately a flat key-value store with no graph information. Rather than requiring a
  live PyTorch module (which the PS's own architecture scope doesn't guarantee is
  available), topology is inferred from tensor names and shapes, with `config.json`
  consulted only for the two things shapes truly cannot resolve — layer succession order
  and flatten-boundary block size — never for the axis linking itself, so a stale or
  wrong config can only fall back to the heuristic, never actively corrupt a group. This
  is why a config that doesn't match the checkpoint is *ignored*, not partially trusted.
- **ResNet skip connections are locked, not learned.** A shortcut/`downsample` branch's
  output permutation is pinned to match the main branch's output group by name+shape,
  rather than solved as its own optimization variable. The PS's own clarification exempts
  multi-branch/skip-connection graphs from the graded fixtures, so this was deliberately
  not over-built.
- **Out-of-core by re-reading, not by caching.** `align_models_pcd_streaming`
  deliberately re-reads each tensor pair from mmap on *every* PCD iteration rather than
  caching them in RAM. This trades some redundant disk I/O (mitigated by the OS page
  cache — re-faults are "minor faults" with no measurable wall-time cost) for a hard
  guarantee that peak memory tracks the *working set* (one group's tensors) rather than
  the *checkpoint size*. This is what makes the 16 GB RAM budget achievable regardless of
  total model size.

### 3.2 Module 2 — Verifiable Storage and Lineage (clauses 2.a–2.h)

**Requirement.** Every stored object must be cryptographically verifiable (tamper and
bit-rot detection), history must be branchable and mergeable, verification must be fast
even at multi-gigabyte scale, and a crash mid-write must never corrupt the repository.

**What was built.**
- A **content-addressed object store**: every blob, tree, and commit is named by its
  own `sha256`, sharded under `.synapsefs/objects/<2 hex>/<rest>`. Commits and trees are
  serialized with `json.dumps(..., sort_keys=True)` so the same logical content always
  hashes the same way.
- An **atomic write protocol** everywhere: `tempfile` → write → `fsync` → `os.replace`
  (including ref updates), so a process kill mid-write leaves either the old state or the
  fully-new state, never a torn file.
- **Anchored forward diffs**: every `.syndiff` is stored against a designated *anchor*
  commit (a full blob), never against the immediate parent, so reconstructing any commit
  is always exactly one hop. If a file's delta against its anchor grows past 70% of the
  raw checkpoint size, it is re-anchored (stored full again).
- **Branching and a documented three-way merge** with a real lowest-common-ancestor
  search, `ours`/`theirs`/`fail` conflict strategies, and no side-effect checkout.
- **`flock`-based commit locking** so concurrent writers can't race on the same branch
  ref, and a **`gc`** command that reclaims orphaned staging files and (optionally)
  unreachable objects.
- **Chunked, bounded-memory I/O** throughout: `verify()` streams every blob in 64 KB
  chunks rather than loading it, and `commit`/`checkout` never hold a whole checkpoint in
  RAM.

**Tools and why.** Nothing beyond the Python standard library (`hashlib`, `json`,
`fcntl`, `tempfile`, `os`) — this is deliberate: the storage layer's entire value
proposition is auditable simplicity. A Merkle DAG of content-addressed objects is the
same idea Git itself uses; there was no reason to reach for a database or an external
CAS library for what is fundamentally "hash it, shard it into a directory, write it
atomically."

**Tradeoffs, and what was prioritized.**
- **Anchored diffs instead of Git's parent-chained deltas — the opposite of how Git
  actually stores packfiles.** Git's model (and the naive approach here) is to diff
  against the immediate parent, so reconstructing commit N means walking and applying N
  deltas. Measurement showed that delta *size* saturates with distance from the anchor
  (residual size is dominated by low-mantissa entropy, which stops growing once drift
  exceeds float resolution), while chain *depth* cost is linear and unbounded — at 14 GB,
  one hop costs ~97 seconds, so a chain of depth 16 would cost ~26 minutes to first read.
  **Bounded reconstruction latency was prioritized over minimum total repository size**:
  anchoring costs a bit more storage on average (one file might be re-stored in full
  periodically) in exchange for every checkout and every mount always being exactly one
  hop, regardless of how long the branch's history is.
- **Whole-file merge granularity, not per-tensor.** A checkpoint's tensors are not
  independent regions the way lines in a text file are — permutation groups couple
  tensors together, and splicing layer 3 from one fine-tune into layer 4 of another
  produces a network that was never trained end-to-end and whose behavior is unrelated to
  either parent. The merge policy (documented in full in
  [docs/merge_policy.md](docs/merge_policy.md)) treats "which checkpoint wins" as an
  atomic choice per file, and never invents a third version. This was a correctness
  choice: a system that silently produced a spliced-together checkpoint would be *more*
  dangerous than one that just asks the user to pick a side.

### 3.3 Module 3 — Transparent Filesystem Access Layer (clauses 3.a–3.f)

**Requirement.** Expose reconstructed checkpoints through a read-only POSIX mount that
unmodified `safetensors`/`transformers` code can read via `open`/`read`/`mmap`, without
ever writing a reconstructed copy of the checkpoint to disk, and stay correct under
concurrent readers.

**What was built.**
- A **FUSE daemon** (`fuse_mount.py`, using `fusepy`/libfuse) exposing every tracked file
  in a commit as a virtual, read-only `.safetensors` file.
- A **virtual reconstruction reader** (`virtual_reader.py`) that answers `read(offset,
  size)` by mapping the requested byte range to the tensor(s) it overlaps (via a sorted
  offset index and binary search, not a linear scan) and reconstructing *only those
  tensors*, from the base (mmapped, not copied) plus the compressed residual, applying
  the inverse permutation, and handing back real `bytes`.
- A **256 MB LRU byte cache** plus **per-tensor double-checked locking**, so concurrent
  readers of different tensors don't block each other, concurrent readers of the *same*
  tensor share one decompression, and the cache never exceeds a fixed memory budget
  regardless of checkpoint size.
- The **anchored-blob fast path**: because every anchor commit's blob is byte-identical
  to the original `.safetensors` file, the mount hands the base reader a direct
  content-addressed path and lets the kernel fault in only the pages actually touched —
  genuinely zero bytes written and zero eager copies at mount time.
- Full POSIX surface for the read-only contract: correct `st_uid`/`st_gid`, `statfs`,
  `flush`/`fsync`/`opendir`/`access`, and every mutating call (`write`, `unlink`,
  `chmod`, ...) returning `EROFS` rather than a generic failure.

**Tools and why.** `fusepy` (a thin ctypes binding to libfuse) rather than a
kernel-module or a from-scratch 9P/NFS server — FUSE is the standard Linux mechanism for
exactly this ("let user-space code answer VFS calls"), and the PS scope is explicitly
Linux-only. `mmap` for reading the on-disk objects, so the OS page cache — not
application code — decides what's actually resident.

**Tradeoffs, and what was prioritized.**
- **Per-tensor reconstruction granularity, not per-chunk.** A single 4 KB page fault
  inside a 262 MB tensor currently decodes the *entire* tensor. The alternative — decode
  only the requested byte range using the codec's existing chunk table — needs the
  residual to be stored in target index order and a range-decode binding that doesn't
  exist yet. **Correctness and a working end-to-end mount were prioritized over
  fine-grained laziness**; this is an explicit, documented gap (§5.2), not an oversight.
- **Anchored fast path with a legacy fallback, not a rewrite of old repositories.**
  Pre-anchoring ("legacy") repositories still chain `syndiff → syndiff → … → full`; for
  those, the mount genuinely has no full file to point at for an intermediate base and
  must reconstruct it (with a warning). This was kept for backward compatibility rather
  than silently breaking old repositories or writing a migration tool; re-committing a
  file re-anchors it going forward.

### 3.4 Module 4 — Distributed Networking (clause 4)

**Requirement.** Two peers must sync checkpoint history, transferring only missing data
blocks; an interrupted sync must be resumable without corruption or redundant transfer;
and the block-diffing logic itself — deciding what a peer is missing — must be hand-rolled,
not delegated to `rsync`/`rclone`.

**What was built.**
- A **DAG-traversal-based missing-object computation** (`net/protocol.py`): starting from
  a head commit, walk `parents` links, collect every reachable commit/tree/blob hash,
  then set-diff against what the local (or remote) object store already has. This is the
  literal "content-addressed block-diffing" the PS asks for — it is a breadth-first walk
  over the same Merkle DAG the storage layer already builds, not a byte-level rolling-hash
  scheme like `rsync`.
- A **plain HTTP peer server** (`net/sync.py`, built on `http.server`) exposing `/refs`,
  `/manifest?head=<hash>`, and `/objects/<hash>` (GET to fetch, PUT to push), with pushes
  disabled unless the server opts in (`--allow-push`).
- **Receipt-verified, chunked transfer**: every fetched object is streamed in 1 MB
  chunks, hashed as it arrives, and only written under its content address if the hash
  matches what was requested — a corrupted or malicious peer's bytes are rejected before
  they ever touch the object store, and the branch ref only advances after every object
  in the pull has arrived and verified.
- Symmetric **`push`**: compute what the remote is missing (via the same DAG-diff, run
  against the remote's manifest), stream those objects up, then move the remote ref —
  rejected as `409` if any required object is still missing or if the push isn't a
  fast-forward.

**Tools and why.** Python's built-in `http.server` and `urllib` — deliberately no
networking framework, no gRPC, no third-party client library. The transport itself is
explicitly not graded by the PS; what's graded is that the *diffing logic* is original,
so there was no value in spending complexity on the transport layer.

**Tradeoffs, and what was prioritized.**
- **A stateless, resumable-by-construction protocol over a stateful sync session.**
  Because every transfer is "fetch object X, verify its hash, write it," resuming an
  interrupted sync is just re-running the same manifest diff — already-received objects
  are already present under their content address and are skipped automatically, with no
  separate resume/checkpoint bookkeeping needed. **Simplicity and correctness under
  interruption were prioritized over transfer efficiency** (e.g., no delta-compression of
  the objects being transferred themselves — a `.syndiff` is already small, and a full
  blob is sent whole).
- **HTTP over a binary protocol.** Easy to inspect with `curl`, easy to reason about
  failure modes (a normal HTTP status code per operation), at the cost of some framing
  overhead that would matter far more if the transport itself were the graded surface.

---

## 4. How it actually works — an explicit, step-by-step walkthrough

This section is written so that someone with no prior context on the codebase — and no
particular background in either compression or filesystems — can follow the whole
pipeline. Where something needs a bit of algorithm background, it's explained inline
before being used.

### 4.1 The `.safetensors` format, in 60 seconds

A `.safetensors` file is: an 8-byte little-endian integer (the length of what follows),
then that many bytes of JSON (the **header**: for every tensor, its name, dtype, shape,
and byte offsets into the data section, plus an optional `__metadata__` dict), then the
raw tensor bytes back-to-back in the order the header lists them. There is no compression
and no framework-specific pickling — it's designed to be `mmap`-able and safe to load
without executing arbitrary code. This is why `parse_safetensors_header`
(`topology.py`) can extract every tensor's shape and dtype in under a millisecond using
only `struct` and `json` from the standard library — no PyTorch needed at this stage.

### 4.2 Step 1 — Figuring out the graph from the header alone

Given just the shapes and names above, `infer_permutation_groups` (`topology.py`)
reconstructs enough of the model's graph structure to know which tensor axes must be
permuted together:

1. Every ≥2-D tensor whose name contains `weight`/`kernel` is treated as a layer. They're
   sorted into a depth order — normally by the integers embedded in their names
   (`layers.3.weight` before `layers.4.weight`); a classifier head with no embedded
   number (`fc.weight`) is deliberately sorted *last*, since an earlier version sorted it
   first and broke the layer-to-head link entirely.
2. Each layer's **output** dimension (`shape[0]`) becomes one **permutation group** — "the
   neurons of this layer can be freely relabeled." Its bias, and any BatchNorm/LayerNorm
   affine or running-stat tensor that matches it by size and by naming convention, are
   folded into the same group, because relabeling the layer's outputs must relabel its
   bias and normalization parameters identically or the network stops computing the same
   function.
3. Each layer's **input** dimension is linked to the *previous* layer's output group —
   because permuting layer N's outputs means layer N+1 must apply the same permutation to
   its inputs to cancel it out.
4. **The flatten problem.** After a conv stack feeds into a `Linear`, the input axis width
   is `channels × height × width`, not `channels` — a plain width match fails. When this
   is detected (a 4-D producer feeding a 2-D consumer whose input width is an exact
   multiple of the producer's channel count), the link becomes a **block permutation**: to
   relabel channel `i` to channel `j`, move the *entire contiguous run* of `H×W` columns
   that channel owns, not just one column (a flattened feature map is laid out
   channel-major, so each channel occupies a contiguous block, not a scattered one).
5. If a `config.json` is supplied and its declared layer sequence can be matched to the
   tensors purely by shape (never by trusting its layer names), it overrides the
   depth-ordering guess above — this is the only place the config is consulted; the
   bias/BatchNorm binding stays shape/name-driven either way. A config that doesn't match
   is ignored outright rather than partially trusted, so a wrong config can only ever
   fall back to the heuristic, never actively corrupt a group.

The output of this step is a list of `PermutationGroup`s — each one, "these axes, across
these tensors, must be permuted together by one shared permutation of this size."

### 4.3 Step 2 — Aligning two checkpoints (the actual "alignment engine")

**The intuition first.** Imagine two photographs of the same crowd, but every person is
wearing a numbered badge, and the two photos used different numbering. You want to figure
out "badge 7 in photo A is the same person as badge 12 in photo B" for everyone, so you
can then meaningfully compare "did person X's position change." That's exactly the
problem here: two checkpoints of the same architecture may have their hidden neurons
labeled — indexed — differently, even if they compute similar functions, and you need
the person-to-person (neuron-to-neuron) correspondence before a numeric comparison means
anything.

**Turning "best matching" into an assignment problem.** For one permutation group of size
N, comparing "how well would relabeling neuron *i* in A to position *j* line it up with B"
for every pair `(i, j)` gives an `N×N` similarity matrix — built from the actual weight
values (matrix inner products for Linear layers, matched over all spatial positions for
Conv2D, outer products for 1-D bias/BatchNorm terms). Finding the single best one-to-one
relabeling that maximizes total similarity is the **linear assignment problem**, an
extremely well-studied problem with an exact polynomial-time solution: the **Hungarian
algorithm** (here, `scipy.optimize.linear_sum_assignment`, an implementation of the
Jonker-Volgenant shortest-augmenting-path variant). Feed it the (negated) similarity
matrix, and it returns the provably-optimal permutation for *that one group*, in a
fraction of a second even for matrices with thousands of rows.

**But groups are coupled.** Solving one group's assignment perfectly requires knowing the
already-decided permutations of the groups feeding into it and out of it — which are
themselves being solved. This joint problem, across every group simultaneously, is
NP-hard in general. The practical answer, used here and in the "Git Re-Basin" line of
research it's drawn from (§6), is **Permutation Coordinate Descent (PCD)**: hold every
group's permutation fixed except one, solve that one group *exactly* via the Hungarian
algorithm, move to the next group, and repeat over all groups. Do this in a loop — an
"iteration" — until a full pass changes nothing (or a maximum of 10 iterations is hit).
Each individual step is exact; the overall procedure is an approximation of the joint
optimum, but one that in practice converges in 2–3 iterations and, on every fixture
tested here, recovers the exact ground-truth permutation.

**Deciding when two checkpoints simply aren't related.** After PCD converges, the
post-alignment correlation — essentially cosine similarity between the two checkpoints'
full parameter vectors, after B has been permuted into A's coordinate system — is
computed. If it's below `0.40`, the checkpoints are declared **not meaningfully
alignable** (`UnalignableCheckpointsError`) rather than silently returning a low-quality
match — this is a graded requirement (clause 1.h), not a nicety. A second, independent
gate exists after the diff is actually produced: correlation can be misleadingly high
(0.93+) while a real topology gap still makes the *artifact itself* larger than the file
it's meant to replace, so the artifact's actual size is checked too
(`DeltaNotWorthwhileError`).

**Doing all of this without loading the whole model into RAM.** The out-of-core version
of this algorithm (`align_models_pcd_streaming`) doesn't hold every tensor in memory at
once. Instead, for every group in every iteration, it re-opens the relevant tensor pair
from an `mmap`ped file, uses it, and releases it — so peak memory tracks the size of
*one group's tensors*, not the checkpoint. Re-reading the same bytes across iterations
sounds wasteful, but the operating system's page cache serves the repeat reads as "minor
faults" — effectively free, no measurable slowdown — while keeping the memory ceiling
genuinely bounded regardless of whether the checkpoint is 50 MB or (in principle) 14 GB.
GPU acceleration, when a CUDA device is available, plugs in transparently at the tensor
math step; the resulting permutations are always moved back to CPU before being written
out, since they're just index lists.

### 4.4 Step 3 — Turning an aligned residual into a small number of bytes

Once B's tensors are permuted into A's coordinate system, the two checkpoints occupy the
same "neuron space," and their difference is meaningful. But you still can't just
subtract two IEEE-754 floats and expect the result to compress well — floating point
subtraction doesn't behave like integer subtraction (rounding, denormals, different
exponents). The fix is a **monotonic bijection from floats to integers**:

- Reinterpret the float's bits as a signed integer of the same width (int16 for
  fp16/bf16, int32 for fp32) — no math, just relabeling the bits.
- XOR with a fixed pattern that flips the sign bit for non-negative numbers and flips
  every bit for negative numbers.

The result is an unsigned integer that increases exactly when the original float
increases — a genuine bijection, invertible with no rounding, no epsilon, no lossy step
anywhere. Now "the residual" is `unsigned_int(target) - unsigned_int(base)`, an ordinary
integer subtraction that is exactly invertible and — because a small numeric change in
the float produces a small change in this integer — genuinely compressible.

From there, several interchangeable codecs turn that integer delta array into bytes
(selectable per-artifact; `fmpp` is the default):

| Codec | Technique |
|---|---|
| `fmpp` | Splits the delta into independent 64 KB chunks, encodes each with a range coder across multiple CPU threads in parallel — the default, chosen for the best combination of ratio and multi-core throughput. |
| `range_cpp` | The same range coder, single-pass, no chunking/parallelism — a simpler reference implementation of the same idea. |
| `bg_range` / `zigzag_bg_range` | "Byte-grouping": transpose the tensor's raw bytes so all the least-significant bytes are contiguous, then all the second bytes, etc., which clusters similar-magnitude, similar-entropy bytes together for the entropy coder; the zigzag variant additionally folds signed values into unsigned ones (`0, -1, 1, -2, 2, ... → 0, 1, 2, 3, 4, ...`) before grouping. |
| `lzma` / `zstd` / `zlib` | The same byte-grouping transform, finished off with a standard general-purpose compressor instead of the custom range coder — useful fallbacks that don't need the C++ extension. |

A **range coder**, for readers unfamiliar with entropy coding: it's a generalization of
Huffman coding that assigns each symbol a number of bits proportional to `-log2(its
probability)`, but without being restricted to a whole number of bits per symbol — so it
can get arbitrarily close to the theoretical entropy of the data, which matters here
because after the integer-delta transform, most values cluster tightly around zero (a
highly skewed, low-entropy distribution) and a coarser scheme like Huffman would waste
a meaningful fraction of that opportunity.

**Not every tensor is a float.** BatchNorm's `num_batches_tracked` is an `int64`
counter; masks can be `bool`/`uint8`. These have no meaningful "monotonic delta" — so
they're stored **verbatim per tensor**, losslessly compressed on their own (the
`raw_lzma` passthrough), rather than aborting the whole diff or forcing the entire
checkpoint into a full-blob fallback over one incompatible tensor.

### 4.5 Step 4 — The `.syndiff` container

The diff artifact itself is a flat binary file: the magic bytes `SYNDIFF\x01`, then an
8-byte length, then a JSON header, then the compressed payload for every tensor
concatenated back-to-back in the order the header lists them. The header carries:

- `target_header_raw` — the target file's **raw, original header bytes**, verbatim.
  This single field is what guarantees byte-for-byte reconstruction: nothing is ever
  regenerated from parsed metadata, so the reconstructed file's JSON key order,
  whitespace, and `__metadata__` come back exactly as they were.
- `permutations` — the group-id → permutation-index mapping discovered during alignment,
  so reconstruction never needs to re-run alignment, only invert and apply it.
- `permutation_groups` — the exact permutation-group structure the permutations were
  computed against (interned/compactly encoded), so an encoder that used a `config.json`
  and a decoder that would otherwise re-derive topology from shapes alone can never
  silently disagree about which axes belong to which group.
- `tensor_entries` — per-tensor name, compressed length, dtype, shape, and codec, in
  payload order, so a reader can walk the list once, accumulating offsets, to find any
  tensor's bytes.
- `compression_method` and `metrics` (the alignment correlation/L2 numbers) for the
  container as a whole.

Reconstruction (`apply_diff_artifact`) is exactly the inverse: read a tensor's base
bytes, decompress its residual with the recorded codec, undo the integer-delta
transform, apply the *inverse* permutation (computed via `argsort` of the stored one, and
applied to the axes in the opposite order from encoding), and write the raw bytes
straight after the previously-written raw header. No parsing-and-regenerating step ever
touches the header.

### 4.6 Step 5 — Making the storage trustworthy (the VCS)

This part deliberately looks like Git, because Git already solved "verifiable,
branchable history" well: every object — a blob (the raw file or a `.syndiff`), a tree
(the set of files at a commit), a commit (a tree plus parent links plus a message) — is
named by the SHA-256 hash of its own contents. Two commits sharing a parent is a branch;
walking parent links from a branch tip is the whole history. Verifying a repository means
walking every reachable object and recomputing its hash — if a single byte anywhere was
corrupted or tampered with, the hash it's stored under stops matching, and `verify()`
reports it immediately (streamed in 64 KB chunks, so this stays fast even for a
multi-gigabyte blob).

The one deliberate departure from Git is **anchoring**: instead of diffing each commit
against its immediate parent (so reconstructing commit 50 means replaying 50 deltas),
every file is diffed against a designated **anchor** commit that stores it as a full,
uncompressed blob. Reconstructing *any* commit is therefore always exactly one
diff-application, regardless of how deep the branch's history is — the tradeoff being
made and why is spelled out in §3.2 and measured in §5.

### 4.7 Step 6 — Reading a checkpoint you never fully reconstructed (the mount)

`synapse mount <commit> <dir>` starts a FUSE daemon that makes `<dir>` *look* like it
contains ordinary `.safetensors` files, without ever writing them. Here's what happens
when, say, PyTorch calls `mmap()` and then touches a specific tensor:

1. The kernel notices the touched page isn't resident and asks the mounted filesystem
   ("FUSE") to satisfy a `read(offset, size)` for that range — this is a page fault, the
   exact same mechanism that lets a normal 14 GB `.safetensors` file be `mmap`ed without
   ever fully loading into RAM in the first place; SynapseFS's mount is intercepting that
   same kind of request, just backed by something other than a plain file.
2. The virtual reader looks up which tensor(s) that byte range belongs to (a binary
   search over a precomputed sorted list of tensor offsets — not a linear scan, which
   would cost O(number of tensors) on every single 4 KB read).
3. For each tensor touched: read its base bytes (from the anchor's blob, mmapped — no
   copy, no temp file), decompress its residual, undo the permutation, and hand back the
   exact slice of bytes that was asked for. Nothing beyond that one tensor is touched.
4. A small LRU cache (capped at 256 MB total, not a fixed tensor count) keeps
   recently-reconstructed tensors around so a second read of the same tensor is free; a
   per-tensor lock ensures that if two threads ask for the same not-yet-cached tensor at
   once, only one of them actually does the decompression work — the second simply waits
   and then reads the now-cached result, rather than the two racing to decompress the
   same bytes independently or corrupting shared state.

Because the anchor's blob **is** the original file byte-for-byte, step 3's "read the base"
never has to reconstruct anything — it's a direct mmap read. This is what makes "zero
bytes written to disk at mount time" achievable rather than aspirational: there is
nothing to build in the first place until an actual read forces a specific tensor to be
reconstructed **in RAM**, which is exactly what the "no pre-materialization" rule asks
for (it forbids eager, whole-file disk writes; it does not forbid RAM reconstruction —
that's the required mechanism).

### 4.8 Step 7 — Talking to another peer (networking)

`synapse serve` starts a small HTTP server exposing three things: `/refs` (what commit
each branch points to), `/manifest?head=<hash>` (every object hash reachable from that
commit — computed by literally walking the same parent-link graph the VCS already
understands), and `/objects/<hash>` (fetch or, if allowed, push one object's bytes).

A `pull` is: ask the peer for its refs and manifest, diff that hash list against what's
already stored locally (a plain set difference — this is the entire "block-diffing"
step, and it's built directly on the DAG walk, not on any external sync tool), fetch each
missing object in 1 MB chunks while hashing it as it arrives, and only write it to the
object store if the hash matches what was asked for. Only after every object has arrived
and verified does the local branch ref move — so an interrupted pull simply leaves the
ref where it was; re-running the pull re-diffs (now against a partially-filled local
store) and only fetches what's still actually missing. A `push` is the same idea run in
reverse. A peer refuses to accept pushes at all unless started with `--allow-push`, and
refuses non-fast-forward pushes outright.

### 4.9 The CLI, end to end

| Command | What it does |
|---|---|
| `init` | Create a new repository (`.synapsefs/objects`, `refs`, `tmp`) |
| `status` | Show the active branch/HEAD and each tracked file's storage type |
| `commit <files> -m <msg>` | Align + diff + compress against the anchor, write the tree/commit |
| `checkout <branch\|commit>` | Reconstruct files to disk; a bare commit hash detaches HEAD |
| `branch [name]` | List branches, or create one |
| `log` | Print commit history (DAG-aware, shows merge parents) |
| `verify` | Walk and cryptographically verify the current lineage |
| `merge <branch>` | Three-way merge (`--strategy ours\|theirs\|fail`, `--checkout` to also update the working dir) |
| `gc` | Clean up orphaned temp files, optionally prune unreachable objects |
| `serve` | Start a peer's HTTP sync endpoint (`--allow-push` to accept pushes) |
| `pull <url>` | Fetch and merge-in a branch's missing objects from a peer |
| `push <url>` | Send a branch's missing objects to a peer |
| `mount <target> <dir>` | Mount a commit/branch read-only via FUSE |
| `unmount <dir>` | Release a mount |

---

## 5. Results — what's strong, and what's still rough

All figures below are quoted from the repository's own recorded, reproducible runs —
[docs/benchmark_results.md](docs/benchmark_results.md) (the audit-fix pass) and the
in-repo audit summary — not re-run for this document. Reproduce with the commands listed
at the top of that file.

### 5.1 What's genuinely strong

- **Alignment correctness is not approximate in practice.** Across every synthetic
  fixture exercised — MLPs and CNNs from 1.8M to 67.1M parameters, plain permutations,
  fine-tuned-and-permuted (the hardest combined case), and a CNN with a flatten boundary
  — permutation recovery is **100.00%**, with L2 distance reductions of 98.9–100% and a
  byte-exact SHA-256 match on every reconstruction. This isn't a cherry-picked result: an
  explicit ablation comparing PCD against naive isolated per-layer Hungarian matching
  shows the difference is the algorithm, not the fixtures — isolated matching gets
  **50.2%** permutation accuracy on the same problem PCD solves exactly.
- **The `config.json` topology fix is a 247× artifact-size difference on realistic
  naming.** On an interleaved VGG/AlexNet-style module layout (`features.*` /
  `classifier.*`), shape-only heuristics fail to link the classifier to its feeding conv
  layer (correlation 0.05, artifact 91.6% of the raw checkpoint); with the config
  consulted for layer order, correlation is 1.0000 and the artifact drops to **0.4%** of
  raw — both paths reconstruct byte-exactly, so the heuristic's failure mode costs
  compression, never correctness.
- **Verification is effectively free.** Cryptographic lineage verification runs at
  **1.5–1.7 GB/s** on a 4-core host (1.97 GB/s measured on a 32-core host), with
  **zero** measurable RSS growth — it streams every blob in fixed-size chunks rather than
  loading it.
- **Tamper and corruption handling actually holds up under a real attack simulation, not
  just a unit test.** A peer sending a corrupted object is rejected before the bytes ever
  reach the object store and before the branch ref advances (0 junk objects stored) — a
  direct fix over the prior behavior, which stored 12 junk objects and advanced a branch
  ref to a commit the repository didn't actually have.
- **The mount genuinely satisfies "no pre-materialization," measured, not just argued.**
  Mounting and fully reading a checkpoint through a real kernel FUSE mount writes **0
  bytes** to disk before or during reads, `mmap()` and `safetensors.torch.load_file()`
  work completely unmodified against it, and 8 concurrent readers all get byte-correct
  data.
- **Differential sync deduplicates perfectly.** A first pull transfers every object; an
  immediate second pull of the same branch transfers **0 objects, 0 bytes**; push is
  symmetric and idempotent the same way.
- **Anchoring actually bounds reconstruction cost.** Across 8 sequential commits of a
  drifting 66 MB checkpoint, every single commit's reconstruction depth is exactly
  **1**, and checkout time tracks delta size, not history length — the whole 8-commit
  repository totals **28.6%** of what 8 independent full copies would cost.
- **Crash and concurrency safety were actually fault-injected, not just asserted.**
  SIGKILL at five different points during a commit never left a corrupted or unverifiable
  repository; four concurrent committers under the `flock` produced five commits, all
  reachable, none silently dropped.
- **All 14 CLI subcommands work end-to-end as real subprocesses**, including a full
  `serve → pull → commit → push` round trip between two independent repositories and a
  real `mount`/`unmount` cycle exercised with `sha256sum`, `df`, and
  `safetensors.torch.load_file`.

### 5.2 What's honestly still rough

- **Nothing has been run at the graded 7B-parameter scale.** The largest fixture
  exercised on the hosts used so far is ~470 MB; RAM/latency figures at 7B are stated
  explicitly as an *extrapolation* from smaller measurements, not a measurement, because
  no host with enough free disk (a 7B fp16 checkpoint is ~14 GB) and RAM headroom to
  safely test was available. The out-of-core code path is architected to be size-
  independent (§4.3), but that claim is unverified at the scale that matters most for
  grading.
- **No CUDA/GPU hardware has been available on any host used**, so every VRAM/Tensor-Core
  claim in the code (alignment auto-detects and uses CUDA when present) is currently
  unverified in practice — only the CPU path has actually been exercised.
- **A sustained full read through the mount was memory-heavy, and the exact current cost
  is unverified.** Reading an entire 470 MB checkpoint through a real mount was once
  measured peaking around 493% of its size in RSS, traced to `get_tensor` making three
  copies of every tensor. That specific defect is since fixed (one copy, not three —
  §5.1's memory numbers), but the 493% figure itself predates the fix and hasn't been
  re-measured, and the codec still widens fp16 deltas to int32 while the LRU cache still
  holds up to 256 MB per file — both of which still cost RSS during sustained reads.
  Mounting itself is essentially free (+5 MB); it's sustained reading that needs a fresh
  measurement and, likely, further work.
- **A 4 KB page fault decodes a whole tensor, however large.** The `fmpp` payload already
  stores an independently-decodable chunk table, so a range-decode binding could serve a
  small read without touching the rest of a 262 MB tensor — this just hasn't been wired
  up yet.
- **Mount sequential throughput is modest** (~35 MB/s, warm page cache) and the FUSE
  daemon's peak RSS (849 MB) is mostly fixed overhead — 541 MB of it is simply importing
  `torch` at daemon startup, plus the 256 MB cache cap. Neither has been tuned; both have
  obvious, unexplored headroom (a leaner daemon process, a smaller default cache).
- **Per-tensor codec overhead (~272–294 bytes for `fmpp`, even for an all-zero delta)
  dominates small checkpoints.** It's negligible at 7B scale (~300 tensors ≈ 90 KB) but is
  most of why a 24 KB synthetic CNN fixture reports a 31.6% artifact ratio instead of
  something close to 0%.
- **Topology inference without a `config.json` is still fragile for interleaved naming
  schemes** (two independently-numbered module paths, e.g. VGG/AlexNet's `features.*` /
  `classifier.*`). The failure mode is deliberately fail-safe — the ambiguous link is left
  unformed rather than guessed wrong, so compression is suboptimal but reconstruction is
  never incorrect — but it means the 247× improvement in §5.1 is conditional on a config
  being available.
- **ResNet-style skip connections are handled by a name-matching heuristic**
  (`downsample`/`shortcut` substrings), not a real graph-based dependency solve. The
  problem statement's own clarification exempts multi-branch/skip-connection graphs from
  the graded fixtures, so this was a deliberate scope decision rather than an oversight —
  but it means the heuristic hasn't been stress-tested against real ResNet checkpoints.
- **The greedy fallback for permutation groups wider than 1024** (used instead of the
  cubic-time Hungarian algorithm above that size, to keep alignment fast on very wide
  layers) has never actually been exercised — no fixture used so far has a group that
  wide.
- **Legacy (pre-anchoring) repositories still pay the old cost.** A repository whose
  history predates the anchoring change still chains deltas and still materializes an
  intermediate base at mount time for commits at depth ≥ 2. This is retained deliberately
  for backward compatibility (re-committing a file re-anchors it), not a bug, but it means
  the "zero pre-materialization" and "depth-1 reconstruction" guarantees in §5.1 apply to
  repositories created under the current code, not to every repository that could exist.
- **Cold-page-cache mount throughput — an explicitly graded scenario — has not been
  measured on any host used so far**, because dropping the page cache
  (`/proc/sys/vm/drop_caches`) needs privileges the available containers didn't grant.

---

## 6. Academic grounding

The alignment and compression design isn't ad hoc; each piece is a direct application of
a specific published method:

| Idea used | Source |
|---|---|
| Formulating alignment as coupled linear assignment problems, solved via Permutation Coordinate Descent | *Git Re-Basin: Merging Models Modulo Permutation Symmetries* — Ainsworth, Hayase, Srinivasa, ICLR 2023 ([arXiv:2209.04836](https://arxiv.org/abs/2209.04836)) |
| Monotonic float→integer mapping + prefix range coding for compressing model deltas | *FM-Delta: Compressing Model Deltas with Floating-Point Mapping and Prefix Range Coding* (2024) |
| Byte-plane grouping to separate low-entropy and high-entropy byte positions before entropy coding | *ByteGrouping: Exploring Grouping and Representation for Neural Network Compression* (2024) |
| Correlation-based confidence metric for alignment quality | *PLeaS: Merging Models with Permutations and Least Squares* — Abbas, Tirumala, Ghosh, Zettlemoyer, Morcos, CVPR 2024 ([arXiv:2311.03099](https://arxiv.org/abs/2311.03099)) |
| The Jonker-Volgenant shortest-augmenting-path linear assignment solver | Jonker & Volgenant, *Computing* 38 (1987); Crouse, *IEEE Trans. Aerospace and Electronic Systems* (2016) — both underlie `scipy.optimize.linear_sum_assignment` |
| The `.safetensors` container format itself | Hugging Face, *Safetensors: Fast and Safe Tensor Storage* — [github.com/huggingface/safetensors](https://github.com/huggingface/safetensors) |

The original reference PDFs live in `References/`.

---

## 7. Documentation map, and what this cleanup changed

SynapseFS accumulated several audit/status documents over its development that either
fully duplicate each other or were overtaken by later fixes and left unrevised. As part
of writing this document, the stale ones were corrected or removed rather than left to
mislead a reader (documentation accuracy is itself part of the graded scope). What
remains, and what to read for what:

| Document | Purpose |
|---|---|
| **`documentation.md`** (this file) | Start here: the problem, the architecture, the tradeoffs, the mechanics, the results. |
| [`SynapseFS.md`](SynapseFS.md) | The verbatim graded problem statement — the source of truth for requirements. |
| [`CLAUDE.md`](CLAUDE.md) | Working notes for anyone (human or AI) modifying the codebase: invariants, gotchas, commands. |
| [`docs/storage_and_mount_design.md`](docs/storage_and_mount_design.md) | Deep dive on the anchoring policy and the mount's zero-pre-materialization design, with before/after measurements. |
| [`docs/merge_policy.md`](docs/merge_policy.md) | The normative statement of how `synapse merge` resolves conflicts. |
| [`docs/bug_fixes.md`](docs/bug_fixes.md) | Per-defect description and resolution for the critical/high bugs found in the audit. |
| [`docs/benchmark_results.md`](docs/benchmark_results.md) | The full measured-numbers record this document's §5 is drawn from. |
| [`docs/prototype_audit.md`](docs/prototype_audit.md) | The original, dated audit that found the C1–C5/H1–H6/M1–M10/L1–L8 issues later docs reference by ID. Kept as the archival "before" baseline — do not treat its status claims as current; see `benchmark_results.md` for what's fixed. |
| [`mount_and_networking_guide.md`](mount_and_networking_guide.md) | A from-scratch, analogy-heavy explainer of FUSE and the sync protocol for readers with no systems background — complements §4.7–4.8 above with worked examples. |
| [`tests/TESTING.md`](tests/TESTING.md) | Fixture sizes/variants and the standalone stress-test category reference. |

**Removed as fully superseded** (their content is either duplicated above/elsewhere or
was a stale status snapshot with nothing unique left to preserve):

- `module1-status.md` — an earlier Module 1 status report; its unique content (the
  literature citations and the correlation/bijection formulas) is now in §6 and §4.3–4.4
  above, and its benchmark claims are superseded by `docs/benchmark_results.md`.
- `module3.md` — an earlier, shorter draft of the FUSE explainer; fully subsumed by
  `mount_and_networking_guide.md` and `docs/storage_and_mount_design.md`.
- `progress/gameplan.md`, `progress/finished.md`, `progress/unfinished.md` — pre-audit
  planning and status checklists. Both status files had already had to be hand-annotated
  with "this is stale, see X" corrections (e.g. claiming Modules 3–4 were "0% — not
  started" after they were substantially built); `docs/benchmark_results.md` §12 ("Summary
  against the audit's findings") is the current, accurate version of exactly the same
  information.
- `claude_synapsefs_audit_prompt.md` — a scratch prompt used to drive an earlier audit
  pass; not documentation of the system itself.
- `References/pdf2txt.py`, `References/ByteGrouping.txt`, `References/FM-Delta.txt`,
  `References/pipeline_for_compression/`, `References/pipeline_for_compression.zip` — a
  one-off PDF-to-text script, its redundant plaintext output (the PDFs themselves remain
  in `References/`), and an unreferenced export of early research notes.
- `summary.md` — a prior, uncommitted scratch audit output covering the same ground as
  `docs/benchmark_results.md` and this document; its one piece of content not duplicated
  elsewhere (a two-device manual networking walkthrough) is folded into §4.8 above.
- `prototype1_model.md` — an early architecture scratchpad, superseded by `SynapseFS.md`
  and `docs/storage_and_mount_design.md`.

**Corrected in place** (kept, because they have unique, still-relevant content, but
contained claims the audit-fix pass made false):

- `CLAUDE.md`'s "Known rough edges" — three bullets described bugs (`config.json` fully
  ignored, `checkout` crashing, three copies per tensor during streaming) that
  `docs/benchmark_results.md` records as fixed; updated to reflect the current, correct
  state and to stop pointing at the now-removed files above.
- `mount_and_networking_guide.md` — described the LRU cache as capping "8 tensors,"
  which was true of an earlier version but is now a 256 MB byte budget; and stated the
  no-pre-materialization guarantee without the documented legacy-repository exception.
- `tests/TESTING.md` — stated "<0.1 compression ratio is excellent" as the expectation,
  where the measured, realistic figure across fixtures is ~35–45%; and described `serve`
  as not yet implemented, which is no longer true.
