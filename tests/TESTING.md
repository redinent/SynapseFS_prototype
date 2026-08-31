# SynapseFS Testing Guide

## Quick Start

```bash
# 1. Install dependencies
pip install -e .

# 2. Generate test fixtures (synthetic checkpoints)
python tests/generate_fixtures.py --all --output tests/fixtures

# 3. Run the full stress test suite
python tests/test_suite.py --generate
```

## Test Fixture Generator (`tests/generate_fixtures.py`)

Generates synthetic `.safetensors` checkpoint files at configurable scales.
No real trained models are needed — fixtures are randomly initialized with
controlled seeds for reproducibility.

### Usage

```bash
# Generate a small MLP fixture set
python tests/generate_fixtures.py --arch mlp --size small --output tests/fixtures

# Generate a ResNet fixture set at 50M parameters
python tests/generate_fixtures.py --arch resnet --size 50M --output tests/fixtures

# Generate ALL arch × size combinations
python tests/generate_fixtures.py --all --output tests/fixtures
```

### Size Presets

| Preset  | MLP (hidden × layers)     | ResNet (channels × blocks)         | ~File Size (fp16) |
|---------|---------------------------|------------------------------------|--------------------|
| `tiny`  | 128 × 4                   | [32, 64, 128] × 2                 | ~0.2 MB            |
| `small` | 512 × 6                   | [64, 128, 256, 512] × 2           | ~3 MB              |
| `50M`   | 2048 × 6                  | [64, 128, 256, 512] × 3           | ~96 MB             |
| `100M`  | 4096 × 6                  | [128, 256, 512, 1024] × 3         | ~384 MB            |
| `500M`  | 8192 × 8                  | [256, 512, 1024, 2048] × 4        | ~1.5 GB            |

### Generated Variants

For each arch × size combination, four checkpoint files are created:

1. **`_base.safetensors`** — The original random checkpoint.
2. **`_finetuned.safetensors`** — Base + small Gaussian noise (simulates fine-tuning).
3. **`_permuted.safetensors`** — Base with hidden neurons randomly permuted (tests alignment).
4. **`_finetuned_permuted.safetensors`** — Fine-tuned + permuted (hardest case).

---

## Stress Test Suite (`tests/test_suite.py`)

### Usage

```bash
# Run ALL tests with auto-generated small fixtures
python tests/test_suite.py --generate

# Run only VCS tests
python tests/test_suite.py --test vcs

# Run only alignment tests
python tests/test_suite.py --test alignment

# Run with larger fixtures for realistic benchmarking
python tests/test_suite.py --size 50M --generate

# Run only networking tests
python tests/test_suite.py --test networking
```

### Test Categories

#### 1. VCS Operations (`--test vcs`)
| Test                              | What It Verifies |
|-----------------------------------|-----------------|
| `vcs_init`                        | Repository structure creation (`.synapsefs/`, HEAD, refs, objects) |
| `vcs_commit_checkout_roundtrip`   | Commit a .safetensors file, checkout, verify byte-identical |
| `vcs_multiple_commits`            | Multiple commits, checkout by hash, log correctness |
| `vcs_branching`                   | Branch creation, switching, isolation between branches |
| `vcs_merge_fast_forward`          | Fast-forward merge when target is a direct ancestor |
| `vcs_merge_three_way`             | Three-way merge with non-conflicting divergent changes |

#### 2. Cryptographic Integrity (`--test integrity`)
| Test                   | What It Verifies |
|------------------------|-----------------|
| `verify_lineage`       | Full DAG walk, all commits and blobs hash-verified |
| `tamper_detection`     | Single-byte corruption in a stored blob triggers verification failure |
| `crash_resilience`     | Partial files in `tmp/` don't corrupt the repository state |

#### 3. Alignment & Compression (`--test alignment`)
| Test                              | What It Verifies |
|-----------------------------------|-----------------|
| `alignment_identity`              | Self-alignment produces identity permutations and correlation > 0.99 |
| `alignment_permuted`              | Recovers meaningful permutations from shuffled checkpoints (corr > 0.85) |
| `alignment_unalignable_detection` | Two completely random checkpoints raise `UnalignableCheckpointsError` |
| `diff_artifact_roundtrip`         | `create_diff_artifact` → `apply_diff_artifact` = byte-identical reconstruction |

#### 4. Networking (`--test networking`)
| Test          | What It Verifies |
|---------------|-----------------|
| `peer_sync`   | Server → client sync transfers only missing blocks; second sync transfers 0 |

#### 5. Stress Tests (`--test stress`)
| Test                   | What It Verifies |
|------------------------|-----------------|
| `many_commits`         | 20 rapid commits, log correctness, full DAG verification |
| `branch_stress`        | 10 branches from a common ancestor, verify each independently |
| `verification_speed`   | Benchmark: verification throughput in MB/s |

---

## Manual CLI Testing

For testing the compiled CLI binary directly:

```bash
# Initialize a repository
synapse init ./test_repo
cd ./test_repo

# Commit a checkpoint
synapse commit model.safetensors -m "initial checkpoint"

# View history
synapse log

# Branch and modify
synapse branch experiment
synapse checkout experiment
synapse commit model_v2.safetensors -m "fine-tuned"

# Merge back
synapse checkout main
synapse merge experiment -m "merge experiment"

# Verify integrity
synapse verify

# Start sync server (on machine A)
synapse serve --port 8765 --allow-push

# Pull from remote (on machine B)
synapse pull http://machineA:8765 --branch main

# Push back to machine A (on machine B)
synapse push http://machineA:8765 --branch main

# Mount a commit/branch read-only
synapse mount main /tmp/mnt_synapse --foreground
synapse unmount /tmp/mnt_synapse
```

## Interpreting Results

The test suite prints a color-coded summary:

```
━━━ VCS TESTS ━━━
  ✓ PASS vcs_init (0.01s)
  ✓ PASS vcs_commit_checkout_roundtrip (0.15s)
  ✗ FAIL tamper_detection (0.03s)
         Verification passed despite tampering!

===========================================================
Test Summary
===========================================================
  Total:   16
  Passed:  15
  Failed:  1
  Skipped: 0
```

- **✓ PASS**: Test passed.
- **✗ FAIL**: Test failed — the error message explains what went wrong.
- **⊘ SKIP**: Test was skipped (e.g., missing dependency like FUSE on Windows).

### Performance Benchmarks

For the `alignment` and `stress` tests, timing information is printed alongside results.
Key metrics to watch:

- **Alignment wall-clock time**: Should be < 30s for `small` fixtures, < 5min for `50M`.
- **Verification throughput**: Should be > 100 MB/s on SSD.
- **Compression ratio**: Printed during `diff_artifact_roundtrip` (lower is better). In practice, expect roughly **35-45%** of the raw checkpoint size for typical fine-tuning drift with the default `fmpp` codec — not the sub-10% one might naively hope for, since the residual's compressibility is bounded by how much of the mantissa the fine-tuning step actually perturbed. See `docs/benchmark_results.md` for measured figures across model sizes.
