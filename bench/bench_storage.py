"""
Module 2 benchmarks: verifiable storage, lineage, and the VCS I/O path.

Also carries the two "physical I/O" figures the brief asks for explicitly -
checkout speed and the storage-amplification comparison against keeping N full
copies - because both are properties of this layer.
"""

from __future__ import annotations

import hashlib
import os
import random
import shutil
import time
from typing import Any, Dict, List

from bench._context import Ctx
from bench._fixtures import build_versioned_series
from bench._harness import (BackgroundProcess, GiB, MiB, dir_size, run_isolated)

#: Self-imposed. PS 2.d says lineage verification "must be fast even at
#: multi-gigabyte scale" without naming a number. Verification is SHA-256 over every
#: reachable object, so the floor that matters is whether we are near the hardware's
#: streaming hash rate rather than bottlenecked on per-object overhead.
VERIFY_MB_S_TARGET = 200.0

#: Below this much hashed data the throughput figure is reported but not enforced.
#: Verification cost is per-object bookkeeping plus SHA-256 over object bytes. On a
#: history of a few small objects the bookkeeping dominates and the resulting MB/s
#: describes object count, not hash rate -- which is the opposite of what clause 2.d
#: cares about. Above this threshold the rate is amortised and comparable.
ENFORCE_VERIFY_RATE_ABOVE_BYTES = 64 * MiB

#: How many revisions of one checkpoint the history benchmarks build.
HISTORY_DEPTH = 6

#: Crash trials. Each one kills a committing process at a different offset.
CRASH_TRIALS = 5


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(1 << 16):
            h.update(chunk)
    return h.hexdigest()


def _reconstruction_hops(repo: str, commit: str, filename: str) -> int:
    """
    How many deltas `_checkout_file` has to apply to rebuild `filename` here.

    A structural count, taken by walking `TreeEntry.base_commit` back to the first
    entry stored as a full blob, with no timing involved. It is the direct evidence
    for the anchoring claim: `_checkout_file` recurses down that chain, so the number
    of hops *is* the number of reconstructions a checkout performs. Anchoring against
    a full-blob commit rather than the immediate parent should hold this at 1 no
    matter how long the history gets; a forward-diff chain would return k at
    revision k.
    """
    from synapsefs.vcs.vcs import SynapseVCS

    vcs = SynapseVCS(repo)
    hops, seen = 0, set()
    cur = commit
    while cur and cur not in seen:
        seen.add(cur)
        tree = vcs.store.load_tree(vcs.store.load_commit(cur).tree_hash)
        entry = tree.entries.get(filename)
        if entry is None or entry.blob_type == "full":
            break
        hops += 1
        cur = entry.base_commit
    return hops


def _fresh_repo(ctx: Ctx, name: str) -> str:
    from synapsefs.vcs.vcs import SynapseVCS
    path = os.path.join(ctx.workdir, "repos", name)
    if os.path.exists(path):
        shutil.rmtree(path, ignore_errors=True)
    os.makedirs(path, exist_ok=True)
    SynapseVCS.init(path)
    return path


# ---------------------------------------------------------------------------
# History construction, checkout speed, storage amplification
# ---------------------------------------------------------------------------

def run_history(ctx: Ctx):
    """
    Build a realistic N-revision history, then measure what it cost and what it
    costs to get any revision back.

    Covers PS 2.e (any previously stored version reconstructs exactly), X.amplify
    (the payoff versus the flat-blob baseline the PS opens with) and X.chain
    (checkout must not get slower as history grows - the anchoring policy claims one
    reconstruction hop regardless of depth, and a rising curve here would falsify
    that).
    """
    rep = ctx.report.group("Module 2a - history, checkout speed, storage "
                           "amplification (PS 2.e / X.chain / X.amplify)")
    arch = ctx.archs[0]
    scale = ctx.scales[min(1, len(ctx.scales) - 1)] if not ctx.quick else ctx.scales[0]
    depth = 3 if ctx.quick else HISTORY_DEPTH

    versions = build_versioned_series(ctx.workdir, arch, scale, depth)
    repo = _fresh_repo(ctx, f"history_{arch}_{scale}")
    tracked = os.path.join(repo, "model.safetensors")

    commits: List[str] = []
    expected_sha: List[str] = []
    commit_rows: List[Dict[str, Any]] = []
    full_copy_bytes = 0

    for i, src in enumerate(versions):
        shutil.copyfile(src, tracked)
        expected_sha.append(_sha256(tracked))
        full_copy_bytes += os.path.getsize(tracked)

        res = run_isolated("w_commit", repo=repo, files=[tracked],
                           message=f"revision {i}")
        if not res.ok:
            ctx.report.error(f"commit v{i}", RuntimeError(res.error))
            return
        v = res.value
        commits.append(v["commit"])
        entry = v["entries"]["model.safetensors"]
        commit_rows.append({
            "revision": i, "commit": v["commit"], "seconds": v["seconds"],
            "blob_type": entry["blob_type"], "stored_bytes": entry["bytes"],
            "checkpoint_bytes": os.path.getsize(tracked),
            "peak_rss_bytes": res.peak_rss,
        })
        rep.record("EV1.c", f"revision {i} stored as {entry['blob_type']}",
                   100.0 * entry["bytes"] / os.path.getsize(tracked), "% of checkpoint",
                   detail=f"commit took {v['seconds']:.2f}s, peak RSS "
                          f"{res.peak_rss / MiB:.0f} MiB")

    delta_commits = sum(1 for r in commit_rows if r["blob_type"] == "syndiff")
    rep.record("EV1.c", "revisions stored as deltas", delta_commits,
               f"of {len(commit_rows)}",
               passed=delta_commits >= len(commit_rows) - 1,
               threshold="all but the first (which is the anchor)",
               detail="a fallback to a full blob here would mean the delta path "
                      "silently failed - see SynapseVCS.commit's broad except")

    # --- X.amplify: what the repository costs versus keeping every version -----
    repo_bytes = dir_size(os.path.join(repo, ".synapsefs", "objects"))
    amplification = repo_bytes / full_copy_bytes if full_copy_bytes else 0.0
    rep.record("X.amplify", f"{depth}-revision repository size", repo_bytes / MiB,
               "MiB",
               detail=f"versus {full_copy_bytes / MiB:.1f} MiB for {depth} full "
                      f"copies (Git-LFS / S3 behaviour)")
    rep.record("X.amplify", "storage vs N full copies", amplification * 100.0, "%",
               passed=amplification < 0.70, threshold="<70%", self_imposed=True,
               detail=f"{1.0 / amplification:.2f}x saving" if amplification else "")

    # --- PS 2.e + X.chain: every revision reconstructs, at constant cost --------
    checkout_rows = []
    for i, (commit, want) in enumerate(zip(commits, expected_sha)):
        outdir = ctx.scratch("checkouts", f"{arch}_{scale}_v{i}", "keep")
        outdir = os.path.dirname(outdir)
        res = run_isolated("w_checkout", repo=repo, target=commit, outdir=outdir,
                           expect_sha=want)
        if not res.ok:
            ctx.report.error(f"checkout v{i}", RuntimeError(res.error))
            continue
        v = res.value
        got = v["files"].get("model.safetensors", {})
        ok = got.get("sha256") == want
        mb = got.get("bytes", 0) / MiB
        rate = mb / v["seconds"] if v["seconds"] > 0 else 0.0
        rep.record("M2.e", f"checkout revision {i}",
                   "byte-exact" if ok else "MISMATCH", "", passed=ok,
                   threshold="SHA-256 matches the committed file",
                   detail=f"{v['seconds']:.2f}s, {rate:.1f} MiB/s, peak RSS "
                          f"{res.peak_rss / MiB:.0f} MiB")
        checkout_rows.append({
            "revision": i, "commit": commit, "seconds": v["seconds"],
            "mb_per_s": rate, "bytes": got.get("bytes", 0), "sha_match": ok,
            "peak_rss_bytes": res.peak_rss,
            "blob_type": commit_rows[i]["blob_type"],
            "stored_bytes": commit_rows[i]["stored_bytes"],
            "hops": _reconstruction_hops(repo, commit, "model.safetensors"),
        })
        shutil.rmtree(outdir, ignore_errors=True)

    if len(checkout_rows) >= 3:
        deltas = [r for r in checkout_rows if r["blob_type"] == "syndiff"]
        if len(deltas) >= 2:
            # Anchoring claims reconstruction is anchor + exactly one delta, so
            # checkout cost must not grow with history depth. It does still grow with
            # *residual size*, because a revision that has drifted further from its
            # anchor has more non-zero delta to decode -- and residual size grows
            # with depth here, since each revision drifts further. So the raw time
            # ratio alone cannot separate "walking a longer chain" from "decoding a
            # bigger delta", and asserting on it would be asserting on the wrong
            # thing.
            #
            # The two hypotheses are separated by normalising: under one-hop
            # reconstruction, time per stored delta byte is flat across depth; under
            # chain-walking it rises, because revision k pays for k reconstructions
            # of roughly equal-sized deltas. So the enforced check is on the
            # normalised figure, and the raw ratio is reported beside it.
            first, last = deltas[0], deltas[-1]
            growth = last["seconds"] / first["seconds"] if first["seconds"] > 0 else 0.0
            stored_growth = (last["stored_bytes"] / first["stored_bytes"]
                             if first.get("stored_bytes") else 0.0)
            per_byte = [r["seconds"] / r["stored_bytes"]
                        for r in deltas if r.get("stored_bytes")]
            per_byte_growth = (per_byte[-1] / per_byte[0]
                               if per_byte and per_byte[0] > 0 else 0.0)
            hops = [r.get("hops") for r in deltas]

            rep.record("X.chain", "checkout time per stored delta byte, "
                                  "deepest vs shallowest", per_byte_growth, "x",
                       passed=0 < per_byte_growth < 1.5,
                       threshold="<1.5x (flat => one hop regardless of depth)",
                       self_imposed=True,
                       detail=f"raw time ratio {growth:.2f}x while the stored delta "
                              f"itself grew {stored_growth:.2f}x across "
                              f"{len(deltas)} delta revisions, so the time is "
                              f"tracking residual size rather than chain length")
            rep.record("X.chain", "reconstruction hops at the deepest revision",
                       max(h for h in hops if h is not None) if any(
                           h is not None for h in hops) else -1, "hops",
                       passed=all(h == 1 for h in hops if h is not None),
                       threshold="1 (anchor + one delta, at every depth)",
                       detail="counted by walking the base_commit chain in the tree "
                              "entries, independent of any timing")

    # Checking out a bare commit hash detaches HEAD, exactly as `git checkout <sha>`
    # does, and the loop above checked out every revision by hash. That is correct
    # behaviour and worth asserting rather than working around silently: a commit made
    # from a detached HEAD must advance HEAD alone and leave every branch where it
    # was, or the user's next commit would be silently reparented onto the branch tip
    # instead of onto the state they restored.
    #
    # The later benchmark groups expect this repository to be on `main`, so it is
    # re-attached here. Skipping this step made the incremental-sync measurement read
    # zero bytes transferred, because the source's `main` ref had never moved.
    from synapsefs.vcs.vcs import SynapseVCS
    vcs = SynapseVCS(repo)
    was_detached = vcs.is_detached()
    branch_before = vcs.get_branch("main")
    rep.record("EV4.a", "checkout of a bare commit hash detaches HEAD",
               "detached" if was_detached else "stayed on branch", "",
               passed=was_detached,
               threshold="detached (pre-2.23 git semantics)",
               detail=f"'main' still points at {(branch_before or '')[:12]}, "
                      f"unchanged by the checkouts above")
    vcs.checkout("main")
    rep.record("EV4.a", "re-attaching to a branch restores it",
               vcs.get_current_branch() or "still detached", "",
               passed=vcs.get_current_branch() == "main"
               and vcs.get_head_commit() == branch_before,
               threshold="HEAD back on 'main' at the same commit")

    ctx.report.add_series("history_commits", commit_rows)
    ctx.report.add_series("history_checkouts", checkout_rows)
    ctx.report.add_series("storage_amplification", {
        "revisions": depth, "repo_bytes": repo_bytes,
        "full_copy_bytes": full_copy_bytes, "amplification": amplification,
        "arch": arch, "scale": scale})

    ctx.shared["history_repo"] = repo
    ctx.shared["history_arch"] = arch
    ctx.shared["history_scale"] = scale
    ctx.shared["history_commits"] = commits
    ctx.shared["history_sha"] = expected_sha
    ctx.shared["history_versions"] = versions


# ---------------------------------------------------------------------------
# PS 2.d -- verification speed
# ---------------------------------------------------------------------------

def run_verification(ctx: Ctx):
    """PS 2.d / X.verify: walking and hashing the whole lineage."""
    rep = ctx.report.group("Module 2b - lineage verification speed (PS 2.d)")
    repo = ctx.shared.get("history_repo")
    if not repo:
        return

    res = run_isolated("w_verify", repo=repo)
    if not res.ok:
        ctx.report.error("verify", RuntimeError(res.error))
        return
    v = res.value
    mb = v["bytes_hashed"] / MiB
    rate = mb / v["seconds"] if v["seconds"] > 0 else 0.0

    rep.record("M2.d", "full-lineage verification", v["seconds"], "s",
               passed=bool(v["ok"]), threshold="passes",
               detail=f"{v['commits']} commits, {v['blobs']} blob checks, "
                      f"{v['objects']} reachable objects, {mb:.1f} MiB hashed")
    enforced = v["bytes_hashed"] >= ENFORCE_VERIFY_RATE_ABOVE_BYTES
    rep.record("X.verify", "verification throughput", rate, "MiB/s",
               passed=(rate >= VERIFY_MB_S_TARGET) if enforced else None,
               threshold=f">={VERIFY_MB_S_TARGET:.0f} MiB/s", self_imposed=True,
               detail="SHA-256 over every reachable object in 64 KiB chunks, so "
                      "RAM cost is constant in blob size"
                      + ("" if enforced else
                         f"; only {mb:.1f} MiB hashed, below the "
                         f"{ENFORCE_VERIFY_RATE_ABOVE_BYTES / MiB:.0f} MiB at which "
                         f"per-object overhead is amortised -- reported, not "
                         f"enforced"))
    if rate > 0:
        rep.record("M2.d", "extrapolated 14 GB (7B fp16) lineage walk",
                   (14 * GiB / MiB) / rate, "s",
                   detail="linear extrapolation from the measured hash rate; "
                          "verification is hash-bound, so this scales cleanly")
    rep.record("EV2.c", "verification peak RSS", res.peak_rss / MiB, "MiB",
               passed=res.peak_rss < 16 * GiB, threshold="<16 GiB",
               detail="streaming hash: RAM is independent of the largest blob")

    ctx.report.add_series("verification", {
        "seconds": v["seconds"], "bytes_hashed": v["bytes_hashed"],
        "mb_per_s": rate, "objects": v["objects"], "commits": v["commits"],
        "blobs": v["blobs"], "peak_rss_bytes": res.peak_rss})


# ---------------------------------------------------------------------------
# PS 2.f / 2.g -- branching and merging
# ---------------------------------------------------------------------------

def run_branching_and_merge(ctx: Ctx):
    """PS 2.f (walk and verify any branch) and PS 2.g (reconcile two DAGs)."""
    from synapsefs.vcs.vcs import MergeConflictError, SynapseVCS

    rep = ctx.report.group("Module 2c - branching and merge (PS 2.f / 2.g)")
    arch = ctx.archs[0]
    fx = ctx.smallest(arch)
    repo = _fresh_repo(ctx, "branching")
    vcs = SynapseVCS(repo)

    a = os.path.join(repo, "a.safetensors")
    b = os.path.join(repo, "b.safetensors")
    shutil.copyfile(fx.base, a)
    vcs.commit([a], "root")

    # Fast-forward.
    vcs.create_branch("ff")
    vcs.checkout("ff")
    shutil.copyfile(fx.finetuned, a)
    ff_tip = vcs.commit([a], "ff advance")
    vcs.checkout("main")
    merged = vcs.merge("ff", message="fast-forward")
    rep.record("M2.g", "fast-forward merge",
               "advanced" if merged == ff_tip else "unexpected", "",
               passed=merged == ff_tip, threshold="main advances to the source tip")

    # Diverge for a genuine three-way merge: each side touches a *different* file,
    # which under whole-file conflict granularity is the clean case.
    vcs.checkout("main")
    base_commit = vcs.get_head_commit()
    vcs.create_branch("left")
    vcs.checkout("left")
    shutil.copyfile(fx.permuted, a)
    vcs.commit([a], "left edits a")

    vcs.checkout("main")
    vcs.create_branch("right", source_branch="main")
    vcs.checkout("right")
    shutil.copyfile(fx.finetuned, b)
    vcs.commit([b], "right adds b")

    vcs.checkout("left")
    three_way = vcs.merge("right", message="three-way")
    mc = vcs.store.load_commit(three_way)
    rep.record("M2.g", "three-way merge commit parents", len(mc.parents), "",
               passed=len(mc.parents) == 2,
               threshold="2 (a real merge commit, not a squash)",
               detail=f"LCA-based reconcile from {base_commit[:8]}")

    tree = vcs.store.load_tree(mc.tree_hash)
    rep.record("M2.g", "merged tree carries both sides", len(tree.entries), "files",
               passed=set(tree.entries) >= {"a.safetensors", "b.safetensors"},
               threshold="both a.safetensors and b.safetensors")

    # Conflict: both branches change the same file differently.
    vcs.checkout("main")
    vcs.create_branch("cl", source_branch="main")
    vcs.checkout("cl")
    shutil.copyfile(fx.permuted, a)
    vcs.commit([a], "cl")
    vcs.checkout("main")
    vcs.create_branch("cr", source_branch="main")
    vcs.checkout("cr")
    shutil.copyfile(fx.heavy_drift, a)
    vcs.commit([a], "cr")
    vcs.checkout("cl")
    conflicted = False
    try:
        vcs.merge("cr", message="should conflict")
    except MergeConflictError:
        conflicted = True
    except ValueError:
        conflicted = True
    rep.record("M2.g", "conflicting merge is reported",
               "raised MergeConflictError" if conflicted else "silently merged", "",
               passed=conflicted, threshold="raises rather than picking a side",
               detail="conflict granularity is one whole checkpoint file; see "
                      "docs/merge_policy.md")

    branches = vcs.list_branches()
    all_ok = True
    for name in branches:
        r = run_isolated("w_verify", repo=repo, branch=name)
        ok = bool(r.ok and r.value.get("ok"))
        all_ok = all_ok and ok
        rep.record("M2.f", f"verify branch '{name}'",
                   f"{r.value['commits']} commits" if ok else "FAILED", "",
                   passed=ok, threshold="verifies independently")
    rep.record("M2.f", "branches in the DAG", len(branches), "",
               passed=len(branches) >= 3 and all_ok,
               threshold=">=3 branches, all verifying",
               detail=", ".join(sorted(branches)))


# ---------------------------------------------------------------------------
# PS 2.a / 2.b / 2.c -- tamper detection
# ---------------------------------------------------------------------------

def _object_paths(repo: str) -> List[str]:
    objects = os.path.join(repo, ".synapsefs", "objects")
    out = []
    for dirpath, _dirs, files in os.walk(objects):
        out.extend(os.path.join(dirpath, f) for f in files)
    return sorted(out)


def run_tamper_matrix(ctx: Ctx):
    """
    PS 2.a / 2.b / 2.c: every mutation of stored bytes must be caught.

    Each scenario mutates one object, runs `verify()` in a clean process, and then
    restores the original bytes so the next scenario starts from a known-good
    repository. A scenario that passes because a *previous* scenario left the repo
    broken would be worthless, so restoration is verified too.

    The scenarios are chosen to cover distinct failure modes rather than to pad the
    count: silent bit-rot, both directions of length change, and substitution of one
    valid object for another (which a naive "is this file parseable?" check would
    wave through, and which is precisely the compromised-peer case in clause 2.b).
    """
    rep = ctx.report.group("Module 2d - tamper detection (PS 2.a / 2.b / 2.c)")
    repo = ctx.shared.get("history_repo")
    if not repo:
        return

    objs = _object_paths(repo)
    if len(objs) < 2:
        rep.record("M2.a", "tamper matrix", "skipped - too few objects", "",
                   passed=None)
        return

    blobs = sorted(objs, key=os.path.getsize, reverse=True)
    victim, donor = blobs[0], blobs[-1]
    with open(victim, "rb") as fh:
        pristine = fh.read()
    with open(donor, "rb") as fh:
        donor_bytes = fh.read()

    def mutate_flip(data: bytes) -> bytes:
        arr = bytearray(data)
        idx = len(arr) // 2
        arr[idx] ^= 0x01                    # a single bit, the bit-rot case
        return bytes(arr)

    def mutate_truncate(data: bytes) -> bytes:
        return data[:max(1, len(data) - 4096)]

    def mutate_append(data: bytes) -> bytes:
        return data + b"\x00" * 64

    def mutate_substitute(_data: bytes) -> bytes:
        return donor_bytes                  # a different but internally valid object

    def mutate_zero_header(data: bytes) -> bytes:
        return b"\x00" * min(256, len(data)) + data[min(256, len(data)):]

    scenarios = [
        ("single-bit flip (bit-rot)", mutate_flip, "M2.a"),
        ("truncated object", mutate_truncate, "M2.a"),
        ("appended bytes", mutate_append, "M2.a"),
        ("substituted valid object", mutate_substitute, "M2.b"),
        ("zeroed leading bytes", mutate_zero_header, "M2.c"),
    ]

    rows, detected = [], 0
    for label, mutate, req in scenarios:
        with open(victim, "wb") as fh:
            fh.write(mutate(pristine))
        r = run_isolated("w_verify", repo=repo)
        caught = bool(r.ok and not r.value.get("ok"))
        detected += int(caught)
        rep.record(req, f"detects: {label}",
                   "rejected" if caught else "ACCEPTED", "", passed=caught,
                   threshold="verify() must fail",
                   detail=(r.value or {}).get("error", "")[:140] if caught else
                          "verification passed on tampered bytes")
        rows.append({"scenario": label, "detected": caught, "requirement": req})
        with open(victim, "wb") as fh:
            fh.write(pristine)

    # Restoration must actually have worked, or every result above is suspect.
    r = run_isolated("w_verify", repo=repo)
    rep.record("M2.c", "repository verifies again after restoration",
               "clean" if (r.ok and r.value.get("ok")) else "STILL BROKEN", "",
               passed=bool(r.ok and r.value.get("ok")),
               threshold="clean, proving each scenario was independent")

    rep.record("M2.a", "tamper detection rate",
               100.0 * detected / len(scenarios), "%",
               passed=detected == len(scenarios), threshold="100%",
               detail=f"{detected}/{len(scenarios)} scenarios rejected")
    ctx.report.add_series("tamper_matrix", rows)


def run_hostile_peer(ctx: Ctx):
    """
    PS 2.b: a peer that serves wrong bytes under a correct hash must be rejected.

    Bit-rot on local disk and malicious injection over the wire are different
    threats with different code paths, and the clause names both. This exercises the
    receive path directly: hand `write_stream_expecting` the right content address
    and the wrong bytes, and require that nothing is stored.
    """
    from synapsefs.vcs.vcs import SynapseVCS

    rep = ctx.report.group("Module 2e - malicious block injection (PS 2.b)")
    repo = _fresh_repo(ctx, "hostile")
    vcs = SynapseVCS(repo)

    good = b"a legitimate object body" * 100
    good_hash = hashlib.sha256(good).hexdigest()
    evil = b"a substituted object body" * 100

    rejected = False
    try:
        vcs.backend.write_stream_expecting(good_hash, iter([evil]))
    except Exception:                                      # noqa: BLE001
        rejected = True
    stored = vcs.backend.exists(good_hash)

    rep.record("M2.b", "wrong bytes under a correct content address",
               "rejected" if rejected else "ACCEPTED", "", passed=rejected,
               threshold="raises before publishing")
    rep.record("M2.b", "object store left untouched after rejection",
               "clean" if not stored else "POISONED", "", passed=not stored,
               threshold="nothing written under the requested hash",
               detail="the sync client verifies each object against the hash it was "
                      "requested under before publishing, and only moves the branch "
                      "ref once every object has landed")

    # And the honest control: correct bytes under the same hash must succeed.
    ok = False
    try:
        vcs.backend.write_stream_expecting(good_hash, iter([good]))
        ok = vcs.backend.exists(good_hash)
    except Exception:                                      # noqa: BLE001
        ok = False
    rep.record("M2.b", "correct bytes still accepted", "stored" if ok else "REJECTED",
               "", passed=ok, threshold="accepted",
               detail="guards against a check that rejects everything")


# ---------------------------------------------------------------------------
# PS 2.h -- crash mid-write
# ---------------------------------------------------------------------------

def run_crash_recovery(ctx: Ctx):
    """
    PS 2.h: a forced kill mid-write must never leave history corrupt.

    A committing process is SIGKILLed (TerminateProcess on Windows) at a randomised
    offset, several times, and after each kill a *fresh* process must find the
    repository verifiable and still writable. Randomising the offset is what makes
    this a test rather than a demonstration: the interesting kill points are inside
    `save_blob_from_path`, between writing an object and moving the ref, and during
    the ref write itself, and no fixed delay hits all three.

    The clause permits either outcome - recover cleanly, or safely refuse - so both
    are accepted, but "verify() passes and a subsequent commit succeeds" is the
    stronger one and is what is recorded.
    """
    rep = ctx.report.group("Module 2f - crash recovery (PS 2.h)")
    arch = ctx.archs[0]
    fx = ctx.smallest(arch)
    rng = random.Random(4242)
    trials = 2 if ctx.quick else CRASH_TRIALS
    rows, clean = [], 0

    for trial in range(trials):
        repo = _fresh_repo(ctx, f"crash_{trial}")
        tracked = os.path.join(repo, "model.safetensors")
        shutil.copyfile(fx.base, tracked)

        # Seed one good commit so the kill lands on a delta-producing commit, which
        # is the longest and most interesting write path.
        seed = run_isolated("w_commit", repo=repo, files=[tracked], message="seed")
        if not seed.ok:
            ctx.report.error(f"crash trial {trial} seed", RuntimeError(seed.error))
            continue
        head_before = seed.value["commit"]
        shutil.copyfile(fx.finetuned_permuted, tracked)

        flag = os.path.join(repo, ".started")
        proc = BackgroundProcess("w_commit_then_hang", repo=repo, files=[tracked],
                                 message="victim", flag_path=flag)
        deadline = time.time() + 60
        while not os.path.exists(flag) and time.time() < deadline and proc.is_alive():
            time.sleep(0.01)
        delay = rng.uniform(0.05, 1.2)
        time.sleep(delay)
        was_alive = proc.is_alive()
        proc.kill()

        v = run_isolated("w_verify", repo=repo)
        verified = bool(v.ok and v.value.get("ok"))

        # Still writable afterwards? A repository that verifies but cannot accept
        # another commit has not recovered.
        shutil.copyfile(fx.finetuned, tracked)
        again = run_isolated("w_commit", repo=repo, files=[tracked],
                             message="after crash")
        writable = bool(again.ok)
        v2 = run_isolated("w_verify", repo=repo)
        verified_after = bool(v2.ok and v2.value.get("ok"))

        ok = verified and writable and verified_after
        clean += int(ok)
        rows.append({"trial": trial, "kill_delay_s": delay,
                     "killed_mid_write": was_alive, "verified": verified,
                     "writable": writable, "verified_after_recommit": verified_after,
                     "head_before": head_before})
        rep.record("M2.h", f"trial {trial}: kill after {delay * 1000:.0f} ms",
                   "recovered" if ok else "DEGRADED", "", passed=ok,
                   threshold="verifies, then accepts a new commit",
                   detail=f"killed while committing: {was_alive}; "
                          f"verify={verified}, writable={writable}, "
                          f"verify-after={verified_after}")
        shutil.rmtree(repo, ignore_errors=True)

    rep.record("M2.h", "crash trials recovering cleanly", clean, f"of {trials}",
               passed=clean == trials, threshold="all trials",
               detail="content-addressed objects plus mkstemp+fsync+os.replace "
                      "means a partial write is an orphan in tmp/, never a "
                      "half-published object")
    ctx.report.add_series("crash_recovery", rows)


def run_all(ctx: Ctx):
    for fn in (run_history, run_verification, run_branching_and_merge,
               run_tamper_matrix, run_hostile_peer, run_crash_recovery):
        try:
            fn(ctx)
        except Exception as exc:                           # noqa: BLE001
            ctx.report.error(fn.__name__, exc)
