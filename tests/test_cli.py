"""End-to-end CLI: every subcommand as a subprocess, plus kill -9 crash recovery."""
import os
import signal
import subprocess
import sys
import time

import pytest
import torch

from synapsefs.io.safetensors_stream import file_sha256

from fixture_models import make_mlp, permute_mlp, perturb, save_checkpoint

CKPT = "model.safetensors"


def _cli(args, cwd, check=True, timeout=300):
    proc = subprocess.run(
        [sys.executable, "-m", "synapsefs.vcs.synapseclient", *args],
        cwd=cwd, capture_output=True, text=True, timeout=timeout)
    if check and proc.returncode != 0:
        raise AssertionError(
            f"synapse {' '.join(args)} failed ({proc.returncode}):\n"
            f"stdout: {proc.stdout}\nstderr: {proc.stderr}")
    return proc


@pytest.fixture()
def cli_repo(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _cli(["init", "."], cwd=str(repo))
    assert (repo / ".synapsefs").is_dir()
    return repo


def _versions(tmp_path, n=2, width=64, seed=600):
    sd, cfg = make_mlp(depth=3, width=width, dtype=torch.float16, seed=seed)
    out = []
    cur = sd
    for i in range(n):
        d = tmp_path / f"cli_v{i}"
        d.mkdir(exist_ok=True)
        out.append(save_checkpoint(cur, str(d / CKPT), cfg))
        cur, _ = permute_mlp(perturb(cur, scale=1e-3, seed=seed + i + 1), seed=seed + 30 + i)
    return out


def test_full_cli_lifecycle(cli_repo, tmp_path):
    versions = _versions(tmp_path, n=2)
    repo = str(cli_repo)

    p = _cli(["commit", versions[0], "-m", "v0"], cwd=repo)
    assert "1 file(s) committed" in p.stdout
    _cli(["commit", versions[1], "-m", "v1"], cwd=repo)

    p = _cli(["status"], cwd=repo)
    assert "main" in p.stdout and "syndiff" in p.stdout

    p = _cli(["log"], cwd=repo)
    assert p.stdout.count("commit ") == 2 and "v0" in p.stdout and "v1" in p.stdout

    p = _cli(["verify"], cwd=repo)
    assert "Verification passed" in p.stdout

    p = _cli(["branch"], cwd=repo)
    assert "* main" in p.stdout
    _cli(["branch", "exp"], cwd=repo)
    p = _cli(["branch"], cwd=repo)
    assert "exp" in p.stdout

    out = tmp_path / "restored"
    _cli(["checkout", "main", "--output-dir", str(out)], cwd=repo)
    assert file_sha256(str(out / CKPT)) == file_sha256(versions[1])

    # Checkout the first commit by hash (detached HEAD).
    log = _cli(["log"], cwd=repo).stdout
    first_hash = log.strip().splitlines()[-3].split()[-1] if "commit" in log else None
    hashes = [l.split()[1] for l in log.splitlines() if l.startswith("\x1b[33mcommit") or l.startswith("commit")]
    v0_hash = hashes[-1].replace("\x1b[0m", "")
    out0 = tmp_path / "restored0"
    p = _cli(["checkout", v0_hash, "--output-dir", str(out0)], cwd=repo)
    assert "detaches HEAD" in p.stdout
    assert file_sha256(str(out0 / CKPT)) == file_sha256(versions[0])

    # Back to a branch; merge exp (already up to date after ff considerations).
    _cli(["checkout", "main", "--output-dir", str(tmp_path / "wd")], cwd=repo)
    p = _cli(["merge", "exp"], cwd=repo)
    assert "up to date" in p.stdout.lower() or "Fast-forward" in p.stdout

    p = _cli(["gc"], cwd=repo)
    assert "staging file(s)" in p.stdout


def test_cli_errors_are_clean(cli_repo, tmp_path):
    repo = str(cli_repo)
    versions = _versions(tmp_path, n=1)
    _cli(["commit", versions[0], "-m", "v0"], cwd=repo)

    # A bogus checkout target must fail with a message, not a traceback,
    # and must not corrupt HEAD.
    p = _cli(["checkout", "definitely-not-a-ref"], cwd=repo, check=False)
    assert p.returncode != 0
    assert "Traceback" not in p.stderr
    p = _cli(["status"], cwd=repo)
    assert "main" in p.stdout

    # Commit with no matching files.
    p = _cli(["commit", "no_such_file_*.safetensors", "-m", "x"], cwd=repo, check=False)
    assert p.returncode != 0 and "Traceback" not in p.stderr

    # Merge of a nonexistent branch.
    p = _cli(["merge", "ghost"], cwd=repo, check=False)
    assert p.returncode != 0 and "Traceback" not in p.stderr

    # Verify against a missing branch.
    p = _cli(["verify", "--branch", "ghost"], cwd=repo, check=False)
    assert p.returncode != 0 and "Traceback" not in p.stderr


def test_crash_mid_commit_leaves_history_verifiable(cli_repo, tmp_path):
    """
    SIGKILL a commit while it is writing the second version's diff. The repository
    must stay at v0, verify cleanly, and accept a retried commit.
    """
    # Big enough that the align+diff+write phase lasts well past the kill delay.
    versions = _versions(tmp_path, n=2, width=768, seed=700)
    repo = str(cli_repo)

    _cli(["commit", versions[0], "-m", "v0"], cwd=repo)
    p = _cli(["log"], cwd=repo)
    assert p.stdout.count("commit ") == 1

    proc = subprocess.Popen(
        [sys.executable, "-m", "synapsefs.vcs.synapseclient",
         "commit", versions[1], "-m", "v1"],
        cwd=repo, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(1.0)
    if proc.poll() is None:
        proc.send_signal(signal.SIGKILL)
        proc.wait(timeout=30)
        killed = True
    else:
        killed = False  # machine too fast; commit completed, which is also valid

    # Whatever happened, history must verify.
    p = _cli(["verify"], cwd=repo)
    assert "Verification passed" in p.stdout

    if killed:
        # The branch must still be at v0: half a commit must never be visible.
        p = _cli(["log"], cwd=repo)
        assert p.stdout.count("commit ") == 1

    # Recovery: sweep staging orphans, then retry the commit.
    _cli(["gc"], cwd=repo)
    assert os.listdir(os.path.join(repo, ".synapsefs", "tmp")) == []
    _cli(["commit", versions[1], "-m", "v1 retry"], cwd=repo)
    p = _cli(["verify"], cwd=repo)
    assert "Verification passed" in p.stdout

    out = tmp_path / "post_crash"
    _cli(["checkout", "main", "--output-dir", str(out)], cwd=repo)
    assert file_sha256(str(out / CKPT)) == file_sha256(versions[1])


def test_serve_pull_push_cli(cli_repo, tmp_path):
    versions = _versions(tmp_path, n=2, seed=800)
    repo_a = str(cli_repo)
    _cli(["commit", versions[0], "-m", "v0"], cwd=repo_a)
    _cli(["commit", versions[1], "-m", "v1"], cwd=repo_a)

    # Start a serving peer on a free port.
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    server = subprocess.Popen(
        [sys.executable, "-m", "synapsefs.vcs.synapseclient",
         "serve", "--host", "127.0.0.1", "--port", str(port), "--allow-push"],
        cwd=repo_a, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        url = f"http://127.0.0.1:{port}"
        # Wait for the socket to accept.
        deadline = time.time() + 15
        while True:
            try:
                import urllib.request
                urllib.request.urlopen(f"{url}/refs", timeout=1)
                break
            except Exception:
                if time.time() > deadline:
                    pytest.fail("serve did not come up")
                time.sleep(0.2)

        repo_b = tmp_path / "repo_b"
        repo_b.mkdir()
        _cli(["init", "."], cwd=str(repo_b))
        p = _cli(["pull", url, "--branch", "main"], cwd=str(repo_b))
        assert "Pulled 'main'" in p.stdout

        out = tmp_path / "b_restore"
        _cli(["checkout", "main", "--output-dir", str(out)], cwd=str(repo_b))
        assert file_sha256(str(out / CKPT)) == file_sha256(versions[1])

        # B commits on top and pushes back.
        sd, cfg = make_mlp(depth=3, width=64, dtype=torch.float16, seed=801)
        d = tmp_path / "b_v2"
        d.mkdir()
        p2 = save_checkpoint(sd, str(d / CKPT), cfg)
        _cli(["commit", p2, "-m", "b v2"], cwd=str(repo_b))
        p = _cli(["push", url, "--branch", "main"], cwd=str(repo_b))
        assert "Pushed 'main'" in p.stdout

        _cli(["verify"], cwd=repo_a)
    finally:
        server.terminate()
        server.wait(timeout=15)
