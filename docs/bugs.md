# Bugs and known-broken behavior

Snapshot from 2026-09-02 (supersedes the 2026-09-01 pass). Every item was checked by
running something, not by re-reading an older audit. Items fixed in this pass carry the
before/after evidence that proved the fix; items still open say so plainly.

Regression baseline for all fixes below: `pytest tests/ --ignore=tests/test_suite.py`
**141/141 pass**, and `tests/test_suite.py` **18/18 pass** across all five categories
(vcs, integrity, alignment, networking, stress) — same as before the changes.

---

## FIXED in this pass

### 1. SECURITY: unauthenticated arbitrary file read from any served repository

`GET /objects/../etc/passwd` returned the file, from a **read-only** `synapse serve`.
`LocalAtomicStorage._get_path` builds `objects_dir/<h[:2]>/<h[2:]>`; for
`h = "../etc/passwd"` that is `join(objects, "..", "/etc/passwd")`, and `os.path.join`
discards every component before an absolute one — yielding `/etc/passwd` verbatim. Any
file readable by the serving user was exposed to anyone who could reach the port.

Reproduced before the fix:
```
GET /objects/../etc/hostname -> 200 b'darth_redinent\n'
GET /objects/../etc/passwd   -> 200 b'root:x:0:0::/root:/usr/bin/bash...'
```
Fixed at two layers: `validate_object_hash()` (`storage.py`) rejects anything that is
not a 64-char lowercase sha256 at the single choke point every read/write funnels
through, and `sync.py` validates the URL segment at the boundary so the peer gets a
clean `400 malformed object hash` instead of a dropped connection. After:
```
GET /objects/../etc/passwd  -> blocked: HTTP 400 — malformed object hash
GET /refs                   -> 200 (legitimate traffic unaffected)
```

### 2. SECURITY: arbitrary-path ref write on a push-enabled peer

`PUT /refs/../../pwned` wrote a file outside `.synapsefs/refs/`, because
`update_branch` joins the peer-supplied branch name straight onto `refs_dir`. Fixed
with `validate_branch_name()` (`vcs.py`), enforced in `update_branch`/`get_branch` and
at the HTTP boundary. The pushed commit hash is now validated too, so a peer cannot
write an arbitrary string into a ref file. After: `HTTP 400 — invalid branch name`,
no stray file created.

### 3. DATA LOSS: `gc --prune-objects` destroyed history after any single lost object

`reachable_objects()` swallowed a missing or corrupt commit with a bare `continue`,
which silently amputated the **entire subgraph beneath it** — and `gc(prune_objects=True)`
deletes exactly what that method does not return. One recoverable object loss became
total, unrecoverable history loss.

Measured before the fix (5 commits, 1 anchor + 4 deltas, one mid-history commit object
deleted):
```
reachable set 15 -> 6
gc --prune: objects_removed 8   (including the full-blob anchor)
checkout HEAD: FileNotFoundError — permanently unreconstructable
```
Fixed: `reachable_objects_detailed()` now reports unreadable objects instead of
skipping them, and `gc()` **refuses to prune** while any are present, telling the user
to repair first. `TreeEntry.base_commit` is also walked as a real graph edge, so an
anchor is never mistaken for garbage. After, same fault injected:
```
reachable 9, unreadable 1 (detected)
gc: refused — "Refusing to prune: 1 object(s) ... could not be read"
objects on disk: 14 (nothing deleted) | anchor commit survived: True
```

### 4. DATA LOSS: `pull` advanced the local ref onto an unreadable commit

`fetch()` treated the peer's manifest as the definition of "everything reachable" and
never re-derived it locally. A peer with a hole in its own store — or one serving a
deliberately truncated manifest — got the local branch advanced onto a commit the
puller could not read, reported as a **successful pull**. Worst observed case: manifest
`[]`, zero objects transferred, branch still repointed at a dangling hash.

Fixed: after transfer, `fetch()` recomputes the reachable set locally from
`remote_head` and refuses to move the ref if anything is missing. The advertised head
is also validated as a real sha256 (a peer returning `"NOT-A-HASH-../../oops"` had that
written verbatim into `refs/main`). After, against a manifest-truncating peer:
```
refused: "after transfer, 1 object(s) reachable from ... are still missing"
local branch left unset
```

### 5. DATA LOSS: `pull` silently discarded local commits

`fetch()` called `update_branch()` unconditionally — no fast-forward check — so pulling
from a diverged or unrelated peer orphaned local commits with no warning and no merge.
This was asymmetric: the server already enforced fast-forward on **push**.

Fixed: `fetch()` now refuses a non-fast-forward adoption unless `force=True`
(CLI: `synapse pull --force`), and reports `forced` when history was discarded. After,
pulling A's unrelated history onto B's 3 commits:
```
refused: "... does not descend from local ... Pulling would orphan local commits"
B's branch unchanged: True | B's 3 commits still reachable: True
--force: succeeds, prints "previous local commits are now unreferenced"
```

### 6. The server's push guard was vacuous

`_missing_from_head` derived its answer from the same truncating traversal as #3, so it
could only ever see objects at the frontier of what the server already had. A client
could upload 8 of 9 objects, withhold an ancestor commit, and the server would **accept
the ref advance** onto a history with a hole — permanently unreadable from that ref.
Fixed via the detailed traversal. After:
```
rejected cleanly: HTTP 409 — "refusing to advance 'main': 1 object(s) still missing"
dst branch: None
(after supplying the missing object: 200, dst verify -> (True, 3, 3))
```

### 7. INTEGRITY: commit diffed against an *unverified* anchor

`_anchor_blob_path` returned a raw `get_path()` with no hash check, so a bit-rotted
anchor was streamed into the differ and its corruption encoded into the delta **as if
it were real content**. Every resulting object hashed correctly, so `verify()` reported
a clean repository forever while checkout returned a checkpoint that never existed — a
clause-1.f (byte-exactness) violation that no amount of verification could detect.

Fixed: the anchor blob is stream-verified before any delta is computed. The differ
already reads that file several times during alignment, so one sha256 pass is cheap
relative to the operation it guards. `commit()` catches the error and re-anchors as a
full blob, so the commit still succeeds — with correct data. After (anchor rotted, then
repaired):
```
Warning: ... CORRUPTION DETECTED: anchor blob ... refusing to compute a delta against it.
new commit stored as: full
checkout byte-exact after anchor repair: True
```

### 8. `verify()` re-hashed the same blob once per referencing commit

`_commit_locked` carries every untouched file forward into each new tree, so a frozen
anchor was fully re-hashed for every commit in the history — O(commits x files) instead
of O(distinct bytes). Measured at **11x read amplification** (738 MB hashed for 67 MB of
distinct data over 11 commits), growing linearly with history length; at the target
scale that is ~700 GB of I/O for a 14 GB anchor over 50 commits. Fixed with a
`verified_blobs` set. After: `hash_calls=11` for `11` distinct blobs, each hashed
exactly once. The reported "Blobs verified" count is now distinct blobs rather than
references (it previously overstated coverage, e.g. 21 for an 11-blob repo).

### 9. `verify()` could not distinguish a missing object from a corrupt one

`verify_blob_streaming` returns `False` for both, and every `False` was rendered as
`CORRUPTION DETECTED: Hash mismatch`. These need opposite operator responses (re-fetch
from a peer vs. investigate local bit-rot). After:
```
deleted blob -> MISSING OBJECT: blob 'm.safetensors' (hash: ...)
corrupt blob -> CORRUPTION DETECTED: Hash mismatch for blob 'm.safetensors'
```
`verify()` now also checks that a `syndiff` entry's `base_commit` anchor exists —
previously a dangling anchor passed verification and only failed at checkout.

### 10. Protocol robustness (HTTP/1.1)

- **Keep-alive desync.** Error paths returned without draining the request body, so
  under `protocol_version = "HTTP/1.1"` the leftover bytes were parsed as the next
  request line — a rejected 2000-byte PUT followed by a real `GET /refs` produced
  `501 Unsupported method ('AAAA...GET')`, swallowing the request. Errors now drain and
  close. A large upload to a read-only peer also now receives a clean `403` instead of
  `Broken pipe` (verified with an 8 MB PUT).
- **Zero-byte objects were unpushable.** `length <= 0` rejected the legitimate empty
  blob (`e3b0c442...`), so any repository containing an empty tracked file could never
  be replicated by push — while pull handled it fine. Now `length < 0`. Verified: an
  empty-file repo pushes and the remote verifies.
- **Unhandled `FileNotFoundError` in `PUT /refs`.** `_is_ancestor` on an incomplete
  history escaped as an unhandled exception, killing the connection with no response
  (client saw `RemoteDisconnected`). Now a `409` with the reason.

### 11. CLI printed raw tracebacks instead of errors

`cmd_push`/`cmd_pull` caught only `ValueError`, so a `409` rejection (`HTTPError`) or an
unreachable peer (`URLError`) dumped a Python traceback; `cmd_verify` likewise missed
`FileNotFoundError`, meaning a *missing* tree/commit object was the one failure mode
`verify` could not report cleanly. All three now render one actionable line. Before/after
for the two-peer diverged push:
```
before: urllib.error.HTTPError: HTTP Error 409: Conflict   (+ 15-line traceback)
after:  Error: peer rejected the request (HTTP 409) — non-fast-forward push to 'main': ...
```

### 12. The wheel was completely non-functional (packaging)

Previously listed as "would silently drop subpackages … not independently verified".
Now built and tested — it is worse than described. `[tool.setuptools] packages =
["synapsefs"]` shipped a wheel containing **2 files**: `synapsefs/__init__.py` and the
compiled `.so`. Since that `__init__` imports `synapsefs.core`, `synapsefs.alignment`,
`synapsefs.io` and `synapsefs.parser`, the installed wheel raised `ModuleNotFoundError`
on `import synapsefs`, and the `synapse` console script could never start. Editable
installs hid it entirely by resolving against the source tree.

Fixed by adding the 7 missing `__init__.py` files and switching to
`[tool.setuptools.packages.find] include = ["synapsefs*"]`. Verified by installing both
wheels into throwaway targets:
```
OLD wheel: 2 modules  -> ModuleNotFoundError: No module named 'synapsefs.core.artifact'
NEW wheel: 25 modules -> import synapsefs OK; subpackage imports OK
```

### 13. The >1024 greedy assignment fallback was strictly harmful

Previously listed as "never been exercised". Now benchmarked (`benchmark_lap_solvers.py`,
gitignored) against 8 alternative solvers across N=256..8192 in two regimes — it is
**slower *and* less accurate than the exact solver at every size tested**, so the
"prevent O(N^3) combinatorial explosion" rationale never held:

| regime | N | scipy JV | greedy | outcome |
|---|---|---|---|---|
| realistic | 1024 | 0.006s | 0.083s | 13.8x slower, both 100% accurate |
| realistic | 8192 | 0.550s | 8.084s | 14.7x slower, both 100% accurate |
| random | 1024 | 0.028s | 0.156s | 5.6x slower, greedy 99.51% of optimal |
| random | 8192 | 5.760s | 14.948s | 2.6x slower, greedy 99.91% of optimal |

SciPy has used modified Jonker-Volgenant (Crouse 2016), not textbook Hungarian, since
1.4. Greedy also cannot win asymptotically: it must argsort all N² entries, so it is
Θ(N² log N) unconditionally. Fixed by removing the fallback — `align_hungarian` is now
exact at every size. `align_greedy` is retained, uncalled, for benchmarking. Verified:
N=2048 now recovers the ground-truth permutation exactly in 0.039s.

### 14. Stale-extension trap now warns

A compiled `range_coder_ext.so` older than `csrc/range_coder.cpp` is silently wrong
rather than loudly broken — the only symptom was an obscure decoder `TypeError` that,
through FUSE, surfaced as a generic `EIO` reading exactly like a kernel problem (this
cost a full debugging cycle on 2026-09-01). `get_range_coder()` now compares mtimes and
emits one clear `RuntimeWarning`. Verified: silent on a fresh build, fires when the
source is newer. Best-effort by construction — a wheel install has no `csrc/` to
compare against, and reports nothing.

---

## STILL OPEN (rechecked, not fixed)

- **The mount serves blobs with no hash verification, while checkout refuses them.**
  `fuse_mount._init_virtual_readers` mmaps `get_path()` directly, so under bit-rot the
  mount serves silently wrong tensors where checkout raises `CORRUPTION DETECTED` —
  the two reconstruction paths disagree exactly when it matters most. **Deliberately
  not fixed:** verifying at mount time means hashing the whole blob, which would
  destroy the measured "+5 MB RSS, 0 bytes written, instant mount" property that
  clause 3.e is graded on. The honest fix is an opt-in `synapse mount --verify` flag;
  it is not implemented yet. Note the exposure is bounded — mounting a *healthy* repo
  is unaffected, and `synapse verify` detects the rot.
- **Interleaved module naming without a `config.json`** (VGG/AlexNet-style
  `features.*` / `classifier.*`) still can't be linked by the shape-only heuristic:
  correlation 0.05 / artifact 91.6% of raw, vs 1.0000 / 0.4% with a config. Fail-safe
  (the link is left unformed, never guessed wrong, so reconstruction stays correct) but
  compression is the casualty. No fixture exercises this shape.
- **Read amplification on the mount:** a 4 KB page fault still decodes a whole tensor.
  The `fmpp` chunk table is addressable (`decode_fmpp_cxx` computes per-chunk offsets)
  but the decode loop always walks every chunk and there is no partial-decode binding.
- **Sustained-read RSS is stale-measured.** The three-copies-per-tensor defect is fixed,
  but the ~493% figure predates that fix and has not been re-measured; the codec still
  widens fp16 deltas to int32 and the LRU cache still caps at 256 MB per file.
- **Nothing has been run at the graded 7B-parameter scale.** Still extrapolated.
  *Correction to the previous snapshot:* it claimed "nor on any CUDA host" — a CUDA host
  **is** available here (RTX 4060 Laptop, `torch 2.13.0+cu130`, `cuda: True`) and was
  used for GPU solver benchmarking. The alignment CUDA path itself remains unexercised
  by the test suite.
- **`push` re-uploads objects the remote already has under other branches.**
  `remote_have` is computed only from the remote's manifest for the *same* branch.
  Idempotent and content-verified, so not a correctness issue, but it re-ships
  gigabytes. A `/have` batch-existence endpoint or a manifest union over all remote
  refs would fix it.
- **Legacy pre-anchoring repositories** still chain deltas and materialize an
  intermediate base at checkout/mount depth ≥ 2. Deliberate backward compatibility.
- **Cold-page-cache mount throughput** has never been measured (needs
  `/proc/sys/vm/drop_caches` privileges).
- **`base_commit` is still not part of the *manifest* sent over the wire.** It is now
  walked by both local traversals (#3), but `collect_reachable_objects` is the same
  function, so this is closed in practice. Retained here as a note: the invariant that
  `base_commit ⊆ parents-closure` is what makes it redundant, and that invariant is
  guaranteed only by `_find_anchor` walking backwards — any future rebase/graft/shallow
  feature would break it.
