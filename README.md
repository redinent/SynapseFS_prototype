# SynapseFS

**Permutation-aware, cryptographically verifiable version control and a virtual
filesystem for neural-network checkpoints.**

Git-like operations (`commit`, `checkout`, `branch`, `merge`, `push`, `pull`) over
`.safetensors` checkpoints, storing near-identical versions as tiny deltas:

- **Isomorphic Alignment Engine** — recovers neuron/channel permutations between two
  checkpoints (MLPs and CNNs, incl. BatchNorm and conv→flatten→linear boundaries),
  fully out-of-core (<16 GB RAM / <8 GB VRAM even for 7B-class fp16 checkpoints).
- **FM++ residual compression** — a monotonic float→int mapping plus a chunk-parallel
  range coder turns numerically-small weight drift into small artifacts, with
  **byte-for-byte exact** reconstruction (headers and metadata included).
- **Verifiable Merkle storage** — SHA-256 content-addressed DAG; any bit-rot or
  injected block anywhere in history is detected. Crash-safe by construction
  (atomic tmpfile→fsync→rename everywhere).
- **FUSE virtual mount** — read a delta commit as a regular `.safetensors` file with
  zero pre-materialization; `safetensors.torch.load_file()` and
  `transformers.AutoModel.from_pretrained()` work unmodified, including `mmap` and
  concurrent readers.
- **Peer-to-peer sync** — HTTP peers exchange only missing content-addressed blocks;
  interrupted syncs resume without re-transfer and can never corrupt either side.

Deep technical documentation (architecture, math, storage format, trade-offs):
**[documentation.md](documentation.md)**. Audit + benchmarks: **[report.md](report.md)**.

---

## Setup from scratch

Target platform: **Linux** (FUSE and mmap behavior are Linux-only by scope).
Requirements: Python ≥ 3.9, a C++17 compiler (g++), and libfuse for mounting.

```bash
# 1. System packages (Debian/Ubuntu; on Arch: pacman -S fuse3 base-devel)
sudo apt-get install -y fuse3 libfuse2 build-essential

# 2. Python environment
python -m venv .venv && source .venv/bin/activate
pip install torch safetensors numpy scipy fusepy pytest

# 3. Build + install SynapseFS (compiles the C++ FM++ range coder)
#    --no-build-isolation is required: setup.py uses torch's C++ extension builder.
pip install -e . --no-build-isolation

# 4. Sanity check
synapse --help
```

> If the compiled extension is missing at runtime, the coder falls back to a JIT
> build via `torch.utils.cpp_extension.load` on first use (slower first call only).
> After editing `synapsefs/core/csrc/range_coder.cpp`, re-run step 3.

## Quick start

```bash
mkdir my-model && cd my-model
synapse init

# First commit stores the checkpoint as the full anchor blob.
synapse commit model.safetensors -m "base checkpoint"

# ... fine-tune, overwrite model.safetensors ...
# Second commit aligns against the anchor and stores a compact .syndiff delta.
synapse commit model.safetensors -m "after epoch 1"

synapse log
synapse verify                    # cryptographically walks and verifies the lineage
synapse status
```

Restore any version, byte-exact:

```bash
synapse checkout main --output-dir ./restored       # branch tip
synapse checkout <commit-hash> --output-dir ./old   # any commit (detaches HEAD)
```

Branch and merge:

```bash
synapse branch lr-sweep            # create from current HEAD
synapse checkout lr-sweep          # switch (pre-2.23 git semantics)
synapse commit model.safetensors -m "lr=1e-5"
synapse checkout main
synapse merge lr-sweep                         # ff or three-way; conflicts fail
synapse merge lr-sweep --strategy theirs       # or: ours   (whole-file granularity)
```

## Virtual mount

Read a stored commit as a real file — reconstructed on the fly in RAM, never
written to disk:

```bash
synapse mount main /tmp/ckpt          # background daemon (add --foreground to stay)
python -c "from safetensors.torch import load_file; \
           sd = load_file('/tmp/ckpt/model.safetensors'); print(len(sd))"
synapse unmount /tmp/ckpt
```

The mount is strictly read-only (`EROFS` on any mutation) and safe under many
concurrent readers.

## Peer sync (serve / pull / push)

On the machine holding the repository:

```bash
synapse serve --host 0.0.0.0 --port 9418 --allow-push
# read-only sharing: omit --allow-push
```

On a peer:

```bash
mkdir clone && cd clone && synapse init
synapse pull http://server:9418 --branch main    # full clone: all reachable objects
# ... server commits a new version ...
synapse pull http://server:9418 --branch main    # transfers ONLY the new blocks

synapse commit model.safetensors -m "peer work"
synapse push http://server:9418 --branch main    # fast-forward enforced server-side
```

Diverged histories: `pull` refuses (use `--force` to discard local commits), `push`
is rejected with HTTP 409. An interrupted transfer resumes without re-sending
already-received blocks.

## `config.json` topology

Alignment quality is best when a `config.json` describing the layer graph sits next
to the checkpoint (`model_config.json` or `config.json`), as the evaluation fixtures
provide:

```json
{ "layers": [
    {"type": "conv2d", "in_channels": 3, "out_channels": 16, "kernel_size": 3},
    {"type": "batchnorm2d", "num_features": 16},
    {"type": "relu"},
    {"type": "flatten"},
    {"type": "linear", "in_features": 1024, "out_features": 10}
] }
```

Without one, a shape-based heuristic infers the graph (works for standard MLP/CNN
naming). A config that doesn't match the checkpoint is ignored, never half-trusted.

## Tests and benchmarks

Everything is generated on the fly — no large fixtures are committed.

```bash
pytest                                   # full suite (~2 min; FUSE tests
                                         #  auto-skip if /dev/fuse is absent)
pytest tests/test_mount.py -q            # one area
pytest tests/test_vcs.py::test_verify_detects_bit_rot_in_every_object -q  # one test

python benchmarks/run_benchmarks.py --quick     # small models, ~2 min
python benchmarks/run_benchmarks.py             # up to a 490M-param / 1 GB model
```

The benchmark harness writes markdown tables to `benchmarks/results.md` (also
embedded in [report.md](report.md)) covering: permutation-recovery accuracy,
alignment wall time and peak RSS/VRAM, residual ratios, out-of-core reconstruction,
verify throughput, FUSE sequential/random/concurrent read performance, daemon RSS,
and differential-sync efficiency.

## CLI reference

| Command | Description |
|---|---|
| `synapse init [path]` | Create a repository (`.synapsefs/`) |
| `synapse status` | Current branch/HEAD and tracked files |
| `synapse commit <files…> -m <msg>` | Snapshot files (globs OK); auto delta vs anchor |
| `synapse checkout <branch\|commit> [--output-dir D]` | Restore files; switches branch or detaches HEAD |
| `synapse branch [name] [--from src]` | List or create branches |
| `synapse log [--branch B] [--max N]` | Commit history |
| `synapse verify [--branch B]` | Cryptographically verify the full lineage |
| `synapse merge <branch> [--strategy fail\|ours\|theirs] [--checkout]` | Merge into current branch |
| `synapse gc [--prune-objects] [--min-age S]` | Sweep crash leftovers / unreachable objects |
| `synapse mount <target> <dir> [--foreground] [--allow-other]` | Read-only virtual mount |
| `synapse unmount <dir>` | Release a mount |
| `synapse serve [--host H] [--port P] [--allow-push]` | Serve objects to peers (default 127.0.0.1:9418) |
| `synapse pull <url> [--branch B] [--force]` | Fetch missing blocks + advance ref |
| `synapse push <url> [--branch B]` | Send missing blocks + advance remote ref |

## Repository layout

```
synapsefs/
  parser/topology.py      config/shape → permutation groups (incl. flatten blocks)
  alignment/engine.py     out-of-core PCD alignment (Hungarian per group)
  core/compression.py     FM-Delta mapping + codec selection
  core/csrc/range_coder.cpp   FM++ chunk-parallel range coder (C++17)
  core/artifact.py        .syndiff container: create / apply (byte-exact)
  io/safetensors_stream.py    mmap lazy reader with page-dropping
  vcs/storage.py          sha256 CAS, atomic writes, repo lock
  vcs/vcs.py              commits, branches, merge, verify, gc, anchoring policy
  vcs/synapseclient.py    the `synapse` CLI
  mount/                  FUSE daemon + on-demand virtual reader
  net/                    HTTP peer server + differential sync client
tests/                    85-test suite (pytest)
benchmarks/               reproducible benchmark harness
```
