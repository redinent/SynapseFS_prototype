"""Distributed sync: differential transfer, interruption resilience, hostile peers."""
import http.client
import json
import os
import threading
import urllib.error
import urllib.request

import pytest
import torch

from synapsefs.io.safetensors_stream import file_sha256
from synapsefs.net.sync import SynapsePeerServer, SynapseSyncClient
from synapsefs.vcs.vcs import SynapseVCS

from fixture_models import make_mlp, permute_mlp, perturb, save_checkpoint

CKPT = "model.safetensors"


def _make_repo_with_history(tmp_path, name, n=2, seed=200):
    repo_dir = tmp_path / name
    vcs = SynapseVCS.init(str(repo_dir))
    sd, cfg = make_mlp(depth=3, width=64, dtype=torch.float16, seed=seed)
    work = tmp_path / f"{name}_work"
    work.mkdir()
    cur = sd
    paths = []
    for i in range(n):
        p = save_checkpoint(cur, str(work / CKPT), cfg)
        vcs.commit([p], f"{name} v{i}")
        paths.append(file_sha256(p))
        cur, _ = permute_mlp(perturb(cur, scale=1e-3, seed=seed + i + 1), seed=seed + 40 + i)
    return vcs, paths


@pytest.fixture()
def server_pair(tmp_path):
    """(server_vcs, server_url, shutdown) with push enabled, plus an empty client repo."""
    vcs_a, shas = _make_repo_with_history(tmp_path, "peer_a", n=2)
    server = SynapsePeerServer(("127.0.0.1", 0), str(tmp_path / "peer_a"), allow_push=True)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    url = f"http://127.0.0.1:{server.server_port}"

    vcs_b = SynapseVCS.init(str(tmp_path / "peer_b"))
    try:
        yield vcs_a, vcs_b, url, shas, tmp_path
    finally:
        server.shutdown()
        server.server_close()


def test_pull_full_then_incremental(server_pair, tmp_path):
    vcs_a, vcs_b, url, shas, _ = server_pair
    client = SynapseSyncClient(str(tmp_path / "peer_b"))

    r1 = client.fetch(url, branch="main")
    assert r1["transferred_objects"] == r1["total_objects"] > 0
    assert vcs_b.get_branch("main") == vcs_a.get_branch("main")

    # Pulling again with nothing new must transfer zero objects.
    r2 = client.fetch(url, branch="main")
    assert r2["transferred_objects"] == 0

    # One more commit on A: the next pull moves only the new objects.
    sd, cfg = make_mlp(depth=3, width=64, dtype=torch.float16, seed=200)
    cur, _ = permute_mlp(perturb(perturb(sd, 1e-3, 201), 1e-3, 202), seed=250)
    w = tmp_path / "extra"
    w.mkdir()
    p = save_checkpoint(cur, str(w / CKPT), cfg)
    vcs_a.commit([p], "v2")

    r3 = client.fetch(url, branch="main")
    assert 0 < r3["transferred_objects"] < r3["total_objects"], \
        "incremental pull must move only the missing blocks"
    # And the pulled history must verify and reconstruct byte-exactly.
    ok, _, _ = vcs_b.verify(branch_name="main")
    assert ok
    out = tmp_path / "restored"
    vcs_b.checkout("main", output_dir=str(out))
    assert file_sha256(str(out / CKPT)) == file_sha256(p)


def test_push_full_then_incremental(server_pair, tmp_path):
    vcs_a, vcs_b, url, _, _ = server_pair
    # B builds its own history and pushes it to A under a new branch name.
    vcs_b2, _ = _make_repo_with_history(tmp_path, "peer_b2", n=2, seed=300)
    client = SynapseSyncClient(str(tmp_path / "peer_b2"))

    # Rename by pushing B's main to A's "imported" branch is not supported by the
    # minimal protocol; push main and let the server fast-forward check it.
    # A has an unrelated main, so push to a fresh branch name on B first.
    vcs_b2.create_branch("imported", source_branch="main")
    r1 = client.push(url, branch="imported")
    assert r1["transferred_objects"] > 0
    assert vcs_a.get_branch("imported") == vcs_b2.get_branch("imported")

    # Second push: nothing more to send.
    r2 = client.push(url, branch="imported")
    assert r2["transferred_objects"] == 0

    # Server-side history must verify.
    ok, _, _ = vcs_a.verify(branch_name="imported")
    assert ok


def test_interrupted_pull_resumes_without_retransfer(server_pair, tmp_path):
    _, vcs_b, url, _, _ = server_pair
    client = SynapseSyncClient(str(tmp_path / "peer_b"))

    # Interrupt the transfer after 3 objects by monkeypatching the receive path.
    original = vcs_b.backend.write_stream_expecting
    calls = {"n": 0}

    def flaky(expected_hash, chunks):
        if calls["n"] >= 3:
            raise ConnectionError("simulated network drop")
        calls["n"] += 1
        return original(expected_hash, chunks)

    client.vcs.backend.write_stream_expecting = flaky
    with pytest.raises((ConnectionError, urllib.error.URLError, OSError)):
        client.fetch(url, branch="main")

    # The interrupted sync must leave the peer recoverable: no branch moved, no
    # corruption, and the 3 received objects retained.
    assert vcs_b.get_branch("main") is None
    received = sum(1 for _ in vcs_b.backend.list_objects())
    assert received == 3

    # Resume: only the remaining objects are transferred.
    client.vcs.backend.write_stream_expecting = original
    r = client.fetch(url, branch="main")
    assert r["transferred_objects"] == r["total_objects"] - 3
    ok, _, _ = vcs_b.verify(branch_name="main")
    assert ok


def test_corrupt_object_from_peer_rejected(server_pair, tmp_path):
    vcs_a, vcs_b, url, _, _ = server_pair
    # Corrupt one stored object on the serving side (largest = the anchor blob).
    target_hash = max(vcs_a.backend.list_objects(),
                      key=lambda h: vcs_a.backend.blob_size(h))
    path = vcs_a.backend.get_path(target_hash)
    data = bytearray(open(path, "rb").read())
    data[len(data) // 2] ^= 0xFF
    open(path, "wb").write(bytes(data))

    client = SynapseSyncClient(str(tmp_path / "peer_b"))
    with pytest.raises(ValueError, match="hash mismatch|mismatch"):
        client.fetch(url, branch="main")

    # Nothing corrupt may have been stored, and no ref may have moved.
    assert vcs_b.get_branch("main") is None
    assert not vcs_b.backend.exists(target_hash)


def test_truncated_manifest_does_not_move_ref(server_pair, tmp_path, monkeypatch):
    # A peer that under-reports its manifest must not get the local ref advanced onto
    # an incomplete history.
    _, vcs_b, url, _, _ = server_pair
    client = SynapseSyncClient(str(tmp_path / "peer_b"))

    real_urlopen = urllib.request.urlopen

    def lying_urlopen(req, *a, **kw):
        url_str = req if isinstance(req, str) else req.full_url
        resp = real_urlopen(req, *a, **kw)
        if "/manifest" in url_str:
            class Fake:
                def read(self_inner):
                    full = json.loads(resp.read().decode())
                    return json.dumps(full[: len(full) // 2]).encode()
                def __enter__(self_inner): return self_inner
                def __exit__(self_inner, *e): resp.close()
            return Fake()
        return resp

    monkeypatch.setattr(urllib.request, "urlopen", lying_urlopen)
    with pytest.raises(ValueError, match="incomplete"):
        client.fetch(url, branch="main")
    assert vcs_b.get_branch("main") is None


def test_non_fast_forward_push_rejected(server_pair, tmp_path):
    vcs_a, vcs_b, url, _, _ = server_pair
    client = SynapseSyncClient(str(tmp_path / "peer_b"))
    client.fetch(url, branch="main")

    # Both sides commit divergently.
    sd, cfg = make_mlp(depth=3, width=64, dtype=torch.float16, seed=400)
    w = tmp_path / "div"
    w.mkdir()
    p = save_checkpoint(sd, str(w / CKPT), cfg)
    vcs_b.commit([p], "B diverges")
    sd2, _ = make_mlp(depth=3, width=64, dtype=torch.float16, seed=401)
    p2 = save_checkpoint(sd2, str(w / CKPT), cfg)
    vcs_a.commit([p2], "A diverges")

    with pytest.raises(urllib.error.HTTPError) as exc:
        client.push(url, branch="main")
    assert exc.value.code == 409

    # And the diverged pull is refused without --force.
    with pytest.raises(ValueError, match="does not descend"):
        client.fetch(url, branch="main")
    # With force it succeeds and reports the discard.
    r = client.fetch(url, branch="main", force=True)
    assert r["forced"] is True
    assert vcs_b.get_branch("main") == vcs_a.get_branch("main")


def test_read_only_server_rejects_push(tmp_path):
    vcs_a, _ = _make_repo_with_history(tmp_path, "ro_peer", n=1)
    server = SynapsePeerServer(("127.0.0.1", 0), str(tmp_path / "ro_peer"), allow_push=False)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    url = f"http://127.0.0.1:{server.server_port}"
    try:
        vcs_b, _ = _make_repo_with_history(tmp_path, "pusher", n=1, seed=500)
        client = SynapseSyncClient(str(tmp_path / "pusher"))
        with pytest.raises(urllib.error.HTTPError) as exc:
            client.push(url, branch="main")
        assert exc.value.code == 403
    finally:
        server.shutdown()
        server.server_close()


def test_path_traversal_blocked(server_pair):
    # GET /objects/<not-a-hash> must be a 400, never a filesystem read.
    _, _, url, _, _ = server_pair
    host, port = url.replace("http://", "").split(":")
    conn = http.client.HTTPConnection(host, int(port), timeout=10)
    try:
        conn.request("GET", "/objects/../../../../etc/passwd")
        resp = conn.getresponse()
        assert resp.status == 400
        body = resp.read()
        assert b"root:" not in body
    finally:
        conn.close()


def test_pushed_object_with_wrong_hash_rejected(server_pair):
    # A peer must not be able to plant bytes under an arbitrary content address.
    vcs_a, _, url, _, _ = server_pair
    bogus_hash = "ab" * 32
    req = urllib.request.Request(f"{url}/objects/{bogus_hash}",
                                 data=b"malicious payload", method="PUT")
    with pytest.raises(urllib.error.HTTPError) as exc:
        urllib.request.urlopen(req)
    assert exc.value.code == 409
    assert not vcs_a.backend.exists(bogus_hash)
