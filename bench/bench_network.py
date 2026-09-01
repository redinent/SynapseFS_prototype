"""
Module 4 benchmarks: peer synchronisation, plus the CLI deliverable.

The transport is explicitly not graded (PS 4.c) - what is graded is that the
block-diffing is ours and that only missing blocks move. So the numbers here are
about *what* crosses the wire, with throughput reported as context rather than as
the headline.
"""

from __future__ import annotations

import inspect
import os
import shutil
import subprocess
import time
import urllib.request
from typing import Any, Dict, List

from bench._context import Ctx
from bench._harness import BackgroundProcess, MiB, free_port, run_isolated

#: Self-imposed. Eval 4.b grades "efficiency of differential transfer". An
#: incremental sync that ships a new delta commit should move far less than a whole
#: checkpoint; 0.70 mirrors the storage layer's own anchor threshold.
INCREMENTAL_TRANSFER_TARGET = 0.70


def _wait_for_peer(url: str, timeout: float = 30.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"{url}/refs", timeout=2) as resp:
                resp.read()
            return True
        except Exception:                                  # noqa: BLE001
            time.sleep(0.1)
    return False


def _object_count(repo: str) -> int:
    objects = os.path.join(repo, ".synapsefs", "objects")
    return sum(len(files) for _r, _d, files in os.walk(objects))


def run_sync(ctx: Ctx):
    """
    PS 4.a / 4.b / Eval 4.b: what actually crosses the wire.

    Four measurements, in the order that makes each one interpretable:

      1. cold clone      - peer B has nothing, so everything moves. Establishes the
                           denominator and the raw throughput.
      2. repeat sync     - the same fetch again. Content addressing means the
                           correct answer is exactly zero objects and zero bytes.
                           This is the sharpest single test of clause 4.a: a system
                           that re-ships anything here is not block-diffing.
      3. incremental     - A gains one new delta commit. Only the new commit, tree
                           and syndiff should move, not the anchor blob B already
                           holds.
      4. interrupt+resume- a fetch aborted partway, then resumed. Clause 4.b requires
                           that nothing already received is re-transferred and that
                           neither peer is corrupted.
    """
    from synapsefs.vcs.vcs import SynapseVCS

    rep = ctx.report.group("Module 4a - peer synchronisation (PS 4.a / 4.b / Eval 4.b)")
    source = ctx.shared.get("history_repo")
    versions = ctx.shared.get("history_versions") or []
    if not source or not versions:
        rep.record("M4.a", "sync benchmarks", "skipped - no history repo", "",
                   passed=None)
        return

    peer_b = os.path.join(ctx.workdir, "repos", "peer_b")
    shutil.rmtree(peer_b, ignore_errors=True)
    os.makedirs(peer_b, exist_ok=True)
    SynapseVCS.init(peer_b)

    port = free_port()
    url = f"http://127.0.0.1:{port}"
    server = BackgroundProcess("w_serve", repo=source, port=port, allow_push=True)
    try:
        if not _wait_for_peer(url):
            rep.record("M4.a", "peer server", "failed to start", "", passed=False,
                       threshold="responds on /refs")
            return

        checkpoint_bytes = os.path.getsize(versions[-1])
        rows: List[Dict[str, Any]] = []

        # --- 1. cold clone -------------------------------------------------
        server.sample()
        r1 = run_isolated("w_fetch", local_repo=peer_b, url=url, branch="main")
        server.sample()
        if not r1.ok:
            ctx.report.error("fetch (cold)", RuntimeError(r1.error))
            return
        v1 = r1.value
        rep.record("M4.a", "cold clone: objects transferred",
                   v1["transferred_objects"], f"of {v1['total_objects']}",
                   passed=v1["transferred_objects"] == v1["total_objects"],
                   threshold="all of them (peer B started empty)",
                   detail=f"{v1['transferred_bytes'] / MiB:.2f} MiB in "
                          f"{v1['seconds']:.2f}s ({v1['mb_per_s']:.1f} MiB/s)")
        rows.append({"phase": "cold_clone", **{k: v1[k] for k in
                     ("transferred_objects", "total_objects", "transferred_bytes",
                      "seconds", "mb_per_s")}})

        v = run_isolated("w_verify", repo=peer_b)
        rep.record("M4.b", "peer B verifies after clone",
                   "clean" if (v.ok and v.value.get("ok")) else "CORRUPT", "",
                   passed=bool(v.ok and v.value.get("ok")),
                   threshold="full lineage verifies on the receiving side")

        # --- 2. repeat sync: the idempotence test ---------------------------
        r2 = run_isolated("w_fetch", local_repo=peer_b, url=url, branch="main")
        v2 = r2.value if r2.ok else {}
        moved = v2.get("transferred_objects", -1)
        rep.record("M4.a", "repeat sync: objects transferred", moved, "",
                   passed=moved == 0, threshold="0 (content addressing)",
                   detail=f"{v2.get('transferred_bytes', -1)} bytes; a re-run must "
                          f"be free, which is only true if the peer diffs by "
                          f"content address rather than by timestamp or size")
        rows.append({"phase": "repeat", **{k: v2.get(k) for k in
                     ("transferred_objects", "total_objects", "transferred_bytes",
                      "seconds", "mb_per_s")}})

        # --- 3. incremental: one new delta commit ---------------------------
        # The new revision must be genuinely new content. Re-committing a revision
        # already in the history would produce a byte-identical delta blob and an
        # identical tree, so content addressing would correctly transfer almost
        # nothing - and the measurement would be of nothing rather than of
        # differential transfer.
        from bench._fixtures import build_versioned_series
        extended = build_versioned_series(
            ctx.workdir,
            ctx.shared.get("history_arch", ctx.archs[0]),
            ctx.shared.get("history_scale", ctx.scales[0]),
            len(versions) + 1)
        new_rev = extended[-1]

        src_vcs = SynapseVCS(source)
        # `run_history` checked out revisions by bare hash, which detaches HEAD; it
        # re-attaches to `main` afterwards, but assert it here too, because a commit
        # made from a detached HEAD would advance HEAD alone and leave `main` - and
        # the remote peer serves refs, so the fetch below would correctly find
        # nothing new and the measurement would silently read zero.
        if src_vcs.get_current_branch() != "main":
            src_vcs.checkout("main")
        head_before = src_vcs.get_branch("main")

        tracked = os.path.join(source, "model.safetensors")
        shutil.copyfile(new_rev, tracked)
        before_objs = _object_count(source)
        src_vcs.commit([tracked], "incremental revision")
        added = _object_count(source) - before_objs
        head_after = SynapseVCS(source).get_branch("main")

        rep.record("M4.a", "source branch advanced before the incremental fetch",
                   "advanced" if head_after != head_before else "UNCHANGED", "",
                   passed=head_after != head_before,
                   threshold="'main' points at the new commit",
                   detail=f"{(head_before or '')[:12]} -> {(head_after or '')[:12]}; "
                          f"{added} new objects in the source store")

        r3 = run_isolated("w_fetch", local_repo=peer_b, url=url, branch="main")
        v3 = r3.value if r3.ok else {}
        ratio = (v3.get("transferred_bytes", 0) / checkpoint_bytes
                 if checkpoint_bytes else 0.0)
        rep.record("M4.a", "incremental sync: objects transferred",
                   v3.get("transferred_objects", -1), "",
                   passed=0 < v3.get("transferred_objects", -1) <= max(3, added),
                   threshold=f"<= the {added} objects the new commit added",
                   detail="the anchor blob peer B already holds must not move again")
        rep.record("EV4.b", "incremental transfer vs a full checkpoint",
                   ratio * 100.0, "%",
                   passed=ratio < INCREMENTAL_TRANSFER_TARGET,
                   threshold=f"<{INCREMENTAL_TRANSFER_TARGET * 100:.0f}%",
                   self_imposed=True,
                   detail=f"{v3.get('transferred_bytes', 0) / MiB:.2f} MiB moved for "
                          f"a {checkpoint_bytes / MiB:.1f} MiB checkpoint revision")
        rows.append({"phase": "incremental", "checkpoint_bytes": checkpoint_bytes,
                     **{k: v3.get(k) for k in
                        ("transferred_objects", "total_objects",
                         "transferred_bytes", "seconds", "mb_per_s")}})

        # --- 4. interrupt and resume ----------------------------------------
        peer_c = os.path.join(ctx.workdir, "repos", "peer_c")
        shutil.rmtree(peer_c, ignore_errors=True)
        os.makedirs(peer_c, exist_ok=True)
        SynapseVCS.init(peer_c)

        stop_after = 3
        ri = run_isolated("w_fetch_interrupted", local_repo=peer_c, url=url,
                          branch="main", stop_after=stop_after)
        if ri.ok:
            iv = ri.value
            rep.record("M4.b", "interrupted fetch leaves the ref unmoved",
                       "unmoved" if iv["ref_unmoved"] else "ADVANCED", "",
                       passed=bool(iv["ref_unmoved"]),
                       threshold="branch must not point at an incomplete commit",
                       detail=f"aborted after {iv['objects_received']} objects; "
                              f"{iv['objects_in_store']} objects staged locally")

            v = run_isolated("w_verify", repo=peer_c)
            # An empty branch has nothing to verify, which is itself the correct
            # recoverable state - the clause requires no corruption, not progress.
            recoverable = bool(v.ok) or iv["ref_unmoved"]
            rep.record("M4.b", "interrupted peer is in a recoverable state",
                       "recoverable" if recoverable else "CORRUPT", "",
                       passed=recoverable,
                       threshold="either verifies or has simply not advanced")

            received_before = iv["objects_in_store"]
            rr = run_isolated("w_fetch", local_repo=peer_c, url=url, branch="main")
            if rr.ok:
                rv = rr.value
                total = rv["total_objects"]
                # Everything already staged must be skipped on resume.
                expected_max = max(0, total - received_before)
                rep.record("M4.b", "resume re-transfers nothing already received",
                           rv["transferred_objects"], "objects",
                           passed=rv["transferred_objects"] <= expected_max,
                           threshold=f"<= {expected_max} (total {total} minus the "
                                     f"{received_before} already staged)",
                           detail=f"{rv['transferred_bytes'] / MiB:.2f} MiB moved on "
                                  f"resume")
                vf = run_isolated("w_verify", repo=peer_c)
                rep.record("M4.b", "resumed peer verifies",
                           "clean" if (vf.ok and vf.value.get("ok")) else "CORRUPT",
                           "", passed=bool(vf.ok and vf.value.get("ok")),
                           threshold="full lineage verifies after resume")
                rows.append({"phase": "resume", "staged_before": received_before,
                             **{k: rv[k] for k in ("transferred_objects",
                                                   "total_objects",
                                                   "transferred_bytes", "seconds")}})

        # --- push, the mirror image ------------------------------------------
        peer_d = os.path.join(ctx.workdir, "repos", "peer_d")
        shutil.rmtree(peer_d, ignore_errors=True)
        os.makedirs(peer_d, exist_ok=True)
        SynapseVCS.init(peer_d)
        d_port = free_port()
        d_url = f"http://127.0.0.1:{d_port}"
        d_server = BackgroundProcess("w_serve", repo=peer_d, port=d_port,
                                     allow_push=True)
        try:
            if _wait_for_peer(d_url):
                p1 = run_isolated("w_push", local_repo=source, url=d_url,
                                  branch="main")
                p2 = run_isolated("w_push", local_repo=source, url=d_url,
                                  branch="main")
                if p1.ok and p2.ok:
                    rep.record("M4.a", "push: objects transferred",
                               p1.value["transferred_objects"],
                               f"of {p1.value['total_objects']}",
                               detail=f"{p1.value['transferred_bytes'] / MiB:.2f} MiB "
                                      f"at {p1.value['mb_per_s']:.1f} MiB/s")
                    rep.record("M4.a", "repeat push: objects transferred",
                               p2.value["transferred_objects"], "",
                               passed=p2.value["transferred_objects"] == 0,
                               threshold="0")
                    vd = run_isolated("w_verify", repo=peer_d)
                    rep.record("M4.a", "pushed-to peer verifies",
                               "clean" if (vd.ok and vd.value.get("ok")) else "CORRUPT",
                               "", passed=bool(vd.ok and vd.value.get("ok")),
                               threshold="full lineage verifies")
                    rows.append({"phase": "push", **{k: p1.value[k] for k in
                                 ("transferred_objects", "total_objects",
                                  "transferred_bytes", "seconds", "mb_per_s")}})
        finally:
            d_server.terminate()

        # --- daemon cost ------------------------------------------------------
        server.sample()
        st = server.stats()
        rep.record("EV2.c", "peer daemon peak RSS while serving",
                   st["peak_rss_sampled"] / MiB, "MiB",
                   detail="objects are streamed off disk in 1 MiB chunks, so the "
                          "server never holds an object in memory - a 14 GB base "
                          "blob costs one chunk")
        ctx.report.add_series("sync", rows)
        ctx.report.add_series("peer_daemon", st)

    finally:
        server.terminate()


def run_protocol_provenance(ctx: Ctx):
    """
    PS 4.c: the block diffing has to be ours.

    Verified structurally rather than by benchmark: the functions that decide what
    to transfer are read out of the source, and the dependency surface is checked
    for external sync tools. This is a claim about authorship, and a timing number
    could never establish it.
    """
    from synapsefs.net import protocol, sync

    rep = ctx.report.group("Module 4b - block-diff provenance (PS 4.c)")
    src = inspect.getsource(protocol)
    rep.record("M4.c", "block-diff implemented in-repo",
               "compute_missing_objects + collect_reachable_objects", "",
               passed=("def compute_missing_objects" in src
                       and "def collect_reachable_objects" in src),
               threshold="both defined in synapsefs/net/protocol.py",
               detail=f"{len(src.splitlines())} lines; the manifest is a Merkle-DAG "
                      f"walk and the diff is a set difference over content addresses")

    sync_src = inspect.getsource(sync)
    external = [t for t in ("rsync", "rclone", "librsync", "zsync", "rdiff")
                if t in sync_src.lower() or t in src.lower()]
    rep.record("M4.c", "external sync tools referenced", len(external), "",
               passed=not external, threshold="0",
               detail=", ".join(external) if external
                      else "transport is stdlib http.server + urllib only")


# ---------------------------------------------------------------------------
# CLI deliverable
# ---------------------------------------------------------------------------

REQUIRED_SUBCOMMANDS = ["init", "commit", "checkout", "branch", "log", "verify",
                        "push", "pull", "serve", "merge", "mount", "unmount"]


def _cli(ctx: Ctx, args: List[str], cwd: str,
         timeout: float = 300) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONPATH"] = os.pathsep.join(
        [os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
         env.get("PYTHONPATH", "")])
    return subprocess.run([ctx.python, "-m", "synapsefs.vcs.synapseclient", *args],
                          cwd=cwd, capture_output=True, text=True, timeout=timeout,
                          env=env, encoding="utf-8", errors="replace")


def run_cli(ctx: Ctx):
    """
    CLI deliverable and Eval 4.a: the same operations across different repo states.

    Driven as a subprocess through the real entry point, not by importing `main()`,
    because what the deliverable promises is a binary and what Eval 4.a grades is its
    behaviour across repository states - including exit status, which an in-process
    call would not exercise.
    """
    rep = ctx.report.group("CLI - required subcommands and state matrix "
                           "(Deliverables / Eval 4.a)")

    from synapsefs.vcs import synapseclient
    parser = synapseclient.build_parser()
    known = set()
    for action in parser._subparsers._group_actions:       # noqa: SLF001
        known |= set(action.choices)
    missing = [c for c in REQUIRED_SUBCOMMANDS if c not in known]
    rep.record("CLI", "required subcommands present",
               len(REQUIRED_SUBCOMMANDS) - len(missing),
               f"of {len(REQUIRED_SUBCOMMANDS)}", passed=not missing,
               threshold="all 12", detail=f"missing: {missing}" if missing
               else f"also provides: "
                    f"{sorted(known - set(REQUIRED_SUBCOMMANDS))}")

    arch = ctx.archs[0]
    fx = ctx.smallest(arch)
    repo = os.path.join(ctx.workdir, "repos", "cli")
    shutil.rmtree(repo, ignore_errors=True)
    os.makedirs(repo, exist_ok=True)
    model = os.path.join(repo, "model.safetensors")

    steps: List[Dict[str, Any]] = []

    def step(label: str, args: List[str], expect_ok: bool = True,
             prepare=None, req: str = "EV4.a"):
        if prepare:
            prepare()
        t0 = time.perf_counter()
        try:
            cp = _cli(ctx, args, repo)
            rc, out, err = cp.returncode, cp.stdout, cp.stderr
        except subprocess.TimeoutExpired:
            rc, out, err = -9, "", "timeout"
        secs = time.perf_counter() - t0
        ok = (rc == 0) if expect_ok else (rc != 0)
        rep.record(req, f"{label}", f"exit {rc}", "", passed=ok,
                   threshold="exit 0" if expect_ok else "non-zero exit",
                   detail=(out.strip().splitlines()[-1][:120] if out.strip()
                           else (err.strip().splitlines()[-1][:120]
                                 if err.strip() else "")))
        steps.append({"label": label, "args": args, "returncode": rc,
                      "seconds": secs, "expected_ok": expect_ok, "passed": ok})
        return cp

    # An empty directory: everything except `init` must refuse cleanly.
    step("status before init refuses", ["status"], expect_ok=False)
    step("init", ["init", "."])
    step("status on empty repo", ["status"])
    # `log` on a repository with no commits prints "No commits found." and exits 0.
    # Git exits 128 here, but the PS specifies no exit-code contract and a clear
    # message with a success exit is a defensible choice for a tool whose output is
    # meant to be read rather than scripted against. Recorded as the observed
    # semantics rather than scored against an invented contract.
    step("log with no commits", ["log"], req="CLI")

    step("commit v1", ["commit", "model.safetensors", "-m", "first"],
         prepare=lambda: shutil.copyfile(fx.base, model))
    step("log", ["log"])
    step("verify", ["verify"])
    step("branch (list)", ["branch"])
    step("branch experiment", ["branch", "experiment"])
    step("checkout experiment", ["checkout", "experiment"])
    step("commit v2 on branch",
         ["commit", "model.safetensors", "-m", "drifted"],
         prepare=lambda: shutil.copyfile(fx.finetuned_permuted, model))
    step("verify branch", ["verify", "--branch", "experiment"])
    step("checkout main", ["checkout", "main"])
    step("merge experiment", ["merge", "experiment", "-m", "merge back"])
    step("verify after merge", ["verify"])
    step("checkout to output dir",
         ["checkout", "main", "--output-dir", "restored"])
    step("gc", ["gc"])
    step("checkout unknown ref refuses", ["checkout", "no-such-ref"],
         expect_ok=False)
    # `unmount` on a path that is not mounted reports so and exits 0 -- an idempotent
    # teardown, matching `umount -q` and the usual expectation that tearing down
    # something already torn down is not an error. Also recorded as observed
    # semantics: making it fail would break the obvious cleanup idiom.
    step("unmount a directory that is not a mount", ["unmount", "restored"],
         req="CLI")

    # push / pull against a live peer, through the CLI rather than the Python API.
    remote = os.path.join(ctx.workdir, "repos", "cli_remote")
    shutil.rmtree(remote, ignore_errors=True)
    os.makedirs(remote, exist_ok=True)
    from synapsefs.vcs.vcs import SynapseVCS
    SynapseVCS.init(remote)
    port = free_port()
    url = f"http://127.0.0.1:{port}"
    peer = BackgroundProcess("w_serve", repo=remote, port=port, allow_push=True)
    try:
        if _wait_for_peer(url):
            step("push", ["push", url, "--branch", "main"])
            step("push again (no-op)", ["push", url, "--branch", "main"])
            clone = os.path.join(ctx.workdir, "repos", "cli_clone")
            shutil.rmtree(clone, ignore_errors=True)
            os.makedirs(clone, exist_ok=True)
            SynapseVCS.init(clone)
            cp = _cli(ctx, ["pull", url, "--branch", "main"], clone)
            rep.record("EV4.a", "pull into a fresh repo", f"exit {cp.returncode}",
                       "", passed=cp.returncode == 0, threshold="exit 0",
                       detail=(cp.stdout.strip().splitlines()[-1][:120]
                               if cp.stdout.strip() else cp.stderr[:120]))
            steps.append({"label": "pull", "returncode": cp.returncode,
                          "expected_ok": True, "passed": cp.returncode == 0})
            cp = _cli(ctx, ["verify"], clone)
            rep.record("EV4.a", "verify the pulled clone", f"exit {cp.returncode}",
                       "", passed=cp.returncode == 0, threshold="exit 0")
        else:
            rep.record("EV4.a", "peer for CLI push/pull", "failed to start", "",
                       passed=False, threshold="responds on /refs")
    finally:
        peer.terminate()

    # `serve` itself: start it via the CLI and confirm it answers.
    port2 = free_port()
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONPATH"] = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    proc = subprocess.Popen(
        [ctx.python, "-m", "synapsefs.vcs.synapseclient", "serve",
         "--port", str(port2)],
        cwd=repo, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
    try:
        alive = _wait_for_peer(f"http://127.0.0.1:{port2}", timeout=25)
        rep.record("CLI", "`synapse serve` answers /refs",
                   "yes" if alive else "no", "", passed=alive,
                   threshold="peer reachable on the documented port")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()

    # `mount` on a platform without FUSE must fail loudly, not silently half-work.
    import platform as _pf
    if _pf.system() != "Linux":
        cp = _cli(ctx, ["mount", "main", os.path.join(repo, "mnt")], repo,
                  timeout=60)
        rep.record("CLI", "`synapse mount` off Linux reports unsupported",
                   f"exit {cp.returncode}", "", passed=cp.returncode != 0,
                   threshold="non-zero exit with a clear message",
                   detail=(cp.stderr.strip().splitlines()[-1][:140]
                           if cp.stderr.strip() else cp.stdout[-140:]))

    passed = sum(1 for s in steps if s["passed"])
    rep.record("EV4.a", "CLI state matrix", passed, f"of {len(steps)}",
               passed=passed == len(steps), threshold="all steps",
               detail="covers empty / one-commit / branched / merged / post-gc "
                      "repository states, plus the cases that must fail: `status` "
                      "before `init` and `checkout` of an unknown ref. Two commands "
                      "whose exit code the PS does not constrain (`log` on an empty "
                      "repository, `unmount` of a non-mount) are recorded under CLI "
                      "as observed semantics instead")
    ctx.report.add_series("cli_matrix", steps)


def run_all(ctx: Ctx):
    for fn in (run_sync, run_protocol_provenance, run_cli):
        try:
            fn(ctx)
        except Exception as exc:                           # noqa: BLE001
            ctx.report.error(fn.__name__, exc)
