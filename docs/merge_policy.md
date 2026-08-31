# SynapseFS Merge Policy

This document is the normative statement of how `synapse merge` reconciles two
branches. It exists because the policy was previously implicit in code only.

## 1. Unit of conflict: one checkpoint file

SynapseFS merges at **whole-file granularity**. A branch either changed a given
`.safetensors` file or it did not; there is no per-tensor or per-layer merge.

This is deliberate, not a simplification:

* A checkpoint is not a text file whose regions are independent. Two branches that
  fine-tuned the same model produce weights that are individually valid but jointly
  meaningless — splicing layer 3 from one run into layer 4 of another yields a model
  that has never been trained end to end and whose accuracy is unrelated to either
  parent. A merge that produced such a file would be *silently* wrong.
* Permutation groups couple tensors. `layers.4.weight`, its bias, its BatchNorm
  statistics and `layers.9.weight`'s input axis all share one channel ordering. A
  per-tensor merge would have to keep every member of a group on the same side of the
  merge anyway, which is file granularity with more machinery.

So: the merge decides *which whole checkpoint wins*, and never invents a third one.

## 2. Resolution rules

Let `base` be the lowest common ancestor commit (found by ancestor-set intersection),
`ours` the current branch tip, `theirs` the source branch tip. For every filename in
`base ∪ ours ∪ theirs`:

| Case | Result |
|---|---|
| `ours == theirs` | that version (includes "both deleted") |
| `ours == base`, `theirs` differs | **theirs** — only they changed it |
| `theirs == base`, `ours` differs | **ours** — only we changed it |
| all three differ | **conflict** |
| present in `ours` only | ours (added on this branch) |
| present in `theirs` only | theirs (added on that branch) |

Comparison is by **content-addressed blob hash**, not by timestamp or commit order.

### Identical content never conflicts

Compression is deterministic: the same checkpoint bytes committed on two branches
produce the same `.syndiff` bytes and therefore the same blob hash. Such a file lands
in the `ours == theirs` row and merges cleanly. Two branches that independently
produced the same model do *not* generate a false conflict.

## 3. Conflict handling

`merge()` takes a `strategy` (CLI: `--strategy`):

| Strategy | Behaviour |
|---|---|
| `fail` (default) | Raise `MergeConflictError` listing every conflicted file. **Nothing is written** — no merge commit, no ref move. The repository is exactly as it was. |
| `ours` | Keep the current branch's version of every conflicted file; non-conflicted files still merge normally. |
| `theirs` | Take the source branch's version of every conflicted file; non-conflicted files still merge normally. |

`MergeConflictError` subclasses `ValueError` (so existing handlers keep working) and
carries the conflicted filenames on `.conflicts`.

There is no interactive or three-way content resolution, for the reason in §1: there
is no meaningful "combination" of two checkpoints of the same file. Resolution is a
choice between two whole artifacts, and both choices are expressible.

Manual resolution, when neither side is right, is: check the desired file into the
working directory yourself and `synapse commit` it, then merge — the file then matches
on both sides, or `ours` selects it.

## 4. Fast-forward and no-op

* `theirs` is an ancestor of `ours` → **already up to date**; nothing is written.
* `ours` is an ancestor of `theirs` → **fast-forward**; the branch ref moves to
  `theirs` and no merge commit is created.
* Otherwise a merge commit is created with **two parents** (`[ours, theirs]`) and the
  merged tree.

## 5. Side effects

`merge()` **does not touch the working directory.** It computes a merge commit and
moves the current branch ref, nothing more. Pass `checkout_result=True` (CLI:
`--checkout`) to materialise the merged tree afterwards.

Earlier versions called `checkout()` unconditionally at the end of a merge, silently
overwriting whatever was in the working directory.

## 6. Detached HEAD

Merging requires a branch to move. With a detached HEAD, `merge()` raises rather than
guessing which branch was meant. Create a branch at the detached commit first.

## 7. Concurrency

`commit()` and `gc()` take an exclusive `flock` on `.synapsefs/repo.lock` for the whole
read-parent → write-objects → move-ref sequence, so two concurrent writers cannot both
read the same parent and have the second one drop the first commit off the branch. The
lock is advisory and only observed by this codebase.
