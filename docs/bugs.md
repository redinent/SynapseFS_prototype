# Bugs and known-broken behavior

Snapshot from 2026-09-01. Verified by actually running the suites listed under each
item, not just re-reading old audits. Where an item turned out to already be fixed or
to be an environment artifact rather than a code defect, that's stated explicitly —
this file is for what's *actually* still wrong, not a restatement of history.

## Not a code bug: a stale compiled C++ extension can make the FUSE mount look broken

`pytest tests/ --ignore=tests/test_suite.py` initially showed 5 failures, all real-FUSE
mount tests (`test_mount_compliance.py`, `test_flatten_alignment.py::test_real_fuse_mount_of_flatten_cnn_matches_checkout`),
every one with `OSError: [Errno 5] Input/output error` on read.

Root cause: `synapsefs/core/csrc/range_coder.cpp` was edited (commit `ce1cedc`) to widen
`decode_cxx`/`decode_fmpp_cxx`/`decode_byte_grouped_cxx` from `py::bytes` to `py::buffer`,
so the mount can hand a `memoryview` slice of the mmap'd `.syndiff` straight to the
decoder without copying (`synapsefs/mount/virtual_reader.py:139-143`). The locally
built `synapsefs/core/range_coder_ext.cpython-314-x86_64-linux-gnu.so` predated that
source change (still built against the `py::bytes` signature), so any mount read that
hit the `fmpp` decode path raised
`TypeError: decode_fmpp_cxx(): incompatible function arguments ... Invoked with: <memory at ...>, [8]`
inside the FUSE daemon, which fusepy turns into `EINVAL` → the kernel reports `EIO` to
the reading process. Non-FUSE code paths (checkout, `apply_diff_artifact`, the pytest
in-process mount fixture) never hit this because they don't feed a raw `memoryview`
through this specific call site the same way.

Rebuilding (`pip install -e . --no-build-isolation`) fixed all 5 failures; the full
suite (141 tests) and `tests/test_suite.py` (all categories) now pass clean, including
`test_real_fuse_mount_of_flatten_cnn_matches_checkout`.

**Residual risk, still open:** there is no build-freshness check anywhere in the repo.
`synapsefs/core/range_coder_ext*.so` is gitignored and nothing in `setup.py`,
`pyproject.toml`, or the test suite detects "csrc is newer than the compiled
extension." Editing `range_coder.cpp` and forgetting to reinstall silently leaves a
stale extension in place that passes every test *except* the handful of real-FUSE
tests that pass a raw `memoryview` all the way to `fmpp`/`range_cpp`/byte-grouped
decode — and even those only fail if a read actually reaches that tensor's decode path
in that process. This is a real trap for local development: the failure mode is a
generic-looking `EIO`/`Input/output error`, not an import error or a version mismatch
message, so it reads exactly like a FUSE/kernel problem instead of a stale build.

## CNN flatten-boundary alignment (audit H1/H2) — confirmed fixed, not regressed

Re-tested directly, not just read about. `python benchmark_flatten_fix.py` on the
`conv->bn->conv->bn->flatten->linear` fixture: legacy topology stalls at correlation
0.9530 / artifact 108.87% of target (rejected by the payload-ratio gate); current
topology reaches correlation 1.0000 / artifact 31.58% (fmpp) or 19.72% (lzma), and both
paths stay byte-exact. `tests/test_flatten_alignment.py` (31 tests, including PCD
ground-truth recovery, fine-tune-noise robustness, artifact round-trip, virtual-reader
reconstruction, VCS anchoring, and the real-FUSE-mount test above) all pass after the
extension rebuild.

The `corr = 1.0000` / `residual_after = 0.0000` numbers in that benchmark are not
suspicious once you know what the benchmark constructs: `target` is built as an exact,
function-preserving permutation of `base` (`permute_conv2_function_preserving`), i.e.
the "difference" between them is *only* the permutation, with no numerical noise added.
Undoing a permutation exactly is expected to be exact — this is a correctness proof
(can PCD find the ground-truth permutation with zero residual?), not a claim about real
checkpoints. The suite also has a separate, more realistic case,
`test_pcd_recovers_permutation_under_fine_tune_noise`, which adds Gaussian noise
(`std=0.001`) on top of the permutation before aligning; there, correlation lands at
`>0.99`, not exactly `1.0`, which is the expected signature for a real
permute-then-fine-tune commit. So: not a bug, and the suite already has the noisy case
that would have exposed one.

## Confirmed still-open limitations (not regressions — pre-existing, documented gaps)

These are called out already in `documentation.md` §5.2 and `CLAUDE.md`'s "Known rough
edges"; listed here because they're still true as of this snapshot, re-checked rather
than assumed:

- **Interleaved module naming without a `config.json` is still fragile.** Two
  independently-numbered module paths (VGG/AlexNet-style `features.*` / `classifier.*`)
  can't be linked by the shape-only heuristic; `documentation.md` §5.1 measures this at
  correlation 0.05 / artifact 91.6% of raw without a config, vs. 1.0000 / 0.4% with one.
  Fail-safe (link is left unformed, never guessed wrong — reconstruction stays correct),
  but compression is the casualty. No fixture or test exercises this shape currently.
- **Read amplification on the mount:** a 4 KB page fault decodes an entire tensor,
  however large, because there is no range-decode binding into the `fmpp` chunk table
  yet. Documented, not yet implemented.
- **Sustained-read RSS through the mount is stale-measured.** The 3-copies-per-tensor
  bug in `get_tensor` is fixed (one copy now), but the previously-measured ~493% RSS
  figure predates that fix and hasn't been re-measured; the codec still widens fp16
  deltas to int32 and the LRU cache still caps at 256 MB/file, both of which still cost
  RSS on a sustained full read.
- **Nothing has been run at the graded 7B-parameter scale or on any CUDA host.** All
  RAM/VRAM claims at that scale are extrapolated, not measured, for lack of a suitable
  host.
- **The >1024-wide greedy permutation-group fallback has never been exercised** — no
  fixture used so far produces a group that wide.
- **Legacy pre-anchoring repositories still chain deltas and materialize an
  intermediate base at checkout/mount depth ≥ 2.** Deliberate backward-compat
  retention, not a bug, but it means the depth-1/zero-materialization guarantees are
  conditional on the repo being created under current code.
- **Cold-page-cache mount throughput has never been measured** (needs
  `/proc/sys/vm/drop_caches`, which no available host granted privileges for).
- **Packaging:** only `synapsefs/` and `synapsefs/io/` carry `__init__.py`, but
  `setup.py`'s `find_packages()` / `pyproject.toml`'s `packages = ["synapsefs"]` assume
  full subpackage discovery. Editable installs (`pip install -e .`) work fine (verified
  above); a real wheel build would silently drop subpackages. Not exercised in this
  session because no wheel build was attempted — flagged as inherited from CLAUDE.md,
  not independently re-verified today.

## Everything else checked in this pass and found working

For completeness — verified today by running the suites listed, not assumed from
history:

- `pytest tests/ --ignore=tests/test_suite.py` — 141/141 pass (post extension rebuild).
- `python tests/test_suite.py --test vcs|alignment|networking|stress|integrity` — all
  pass, including the unalignable-checkpoint rejection path
  (`UnalignableCheckpointsError` correctly raised and caught with correlations as low as
  -0.0288 in the stress category).
- The two-gate unalignability check (clause 1.h) — correlation pre-filter in
  `align_models_pcd_streaming`/`align_models_pcd`, payload-ratio gate in
  `create_diff_artifact` — both fire correctly and independently.
