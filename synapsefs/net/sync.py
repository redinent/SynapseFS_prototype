import json
import urllib.request
import urllib.parse
import urllib.error
from http.server import HTTPServer, BaseHTTPRequestHandler
from socketserver import ThreadingMixIn
import threading
from typing import Dict, List, Iterable
from synapsefs.vcs.vcs import SynapseVCS, validate_branch_name
from synapsefs.vcs.storage import validate_object_hash, InvalidObjectHashError
from synapsefs.net.protocol import (
    collect_reachable_objects, collect_reachable_objects_detailed,
    compute_missing_objects,
)

#: Wire chunk size. Objects are never buffered whole on either side: a 14 GB base
#: blob moves through in 1 MB pieces, hashed as it goes.
CHUNK_SIZE = 1024 * 1024

#: Refuse absurd object bodies outright rather than streaming them to disk first.
#: No legitimate object exceeds this; it caps what a hostile peer can make us write.
MAX_OBJECT_BYTES = 64 * 1024 * 1024 * 1024


class SynapsePeerServer(ThreadingMixIn, HTTPServer):
    """
    HTTP peer exposing a repository's Merkle objects.

    `allow_push=False` (the default) serves reads only, so exposing a repository never
    implies accepting writes from whoever can reach the port.
    """
    daemon_threads = True

    def __init__(self, server_address, repo_dir: str, allow_push: bool = False):
        self.vcs = SynapseVCS(repo_dir)
        self.allow_push = allow_push
        self.push_lock = threading.Lock()
        super().__init__(server_address, SynapsePeerHandler)


class SynapsePeerHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format, *args):
        pass  # Suppress noisy console logs during tests

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------

    def _send_json(self, obj, status: int = 200):
        data = json.dumps(obj).encode('utf-8')
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _send_error(self, status: int, reason: str, drain: bool = True):
        """
        Send an error and end the connection.

        `drain` must be True whenever the request body has *not* been consumed yet.
        Under `protocol_version = "HTTP/1.1"` the connection is kept alive, so an
        unread body is otherwise parsed as the next request line -- a rejected 2000-byte
        PUT followed by a legitimate `GET /refs` produced
        `501 Unsupported method ('AAAA...GET')`, swallowing the real request. Draining
        also lets a client that is still uploading receive the error instead of a
        broken pipe.

        Pass `drain=False` on paths that already read the body to completion: reading
        again would block on bytes that will never arrive, which turns a clean 409 into
        a client-side timeout.
        """
        if drain:
            try:
                remaining = int(self.headers.get("Content-Length") or 0)
                while remaining > 0:
                    chunk = self.rfile.read(min(CHUNK_SIZE, remaining))
                    if not chunk:
                        break
                    remaining -= len(chunk)
            except (ValueError, OSError):
                pass
        self.close_connection = True
        self._send_json({"error": reason}, status=status)

    def address_string(self):
        """Override to prevent slow reverse-DNS lookups on every request."""
        return self.client_address[0]

    # ------------------------------------------------------------------
    # Dispatchers
    # ------------------------------------------------------------------

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        query = urllib.parse.parse_qs(parsed.query)
        vcs: SynapseVCS = self.server.vcs

        if path == "/refs":
            refs = {b: vcs.get_branch(b) for b in vcs.list_branches()}
            self._send_json(refs)
            return

        if path == "/manifest":
            head = query.get("head", [None])[0]
            if not head:
                self._send_error(400, "missing 'head' parameter")
                return
            self._send_json(list(collect_reachable_objects(vcs.store, head)))
            return

        if path.startswith("/objects/"):
            obj_hash = path.split("/objects/", 1)[1]
            # Reject anything that is not a sha256 digest before it reaches the
            # filesystem. `GET /objects/../etc/passwd` served that file verbatim from a
            # read-only peer, because `_get_path` splits the "hash" into `..` + an
            # absolute remainder and `os.path.join` drops everything before it.
            try:
                validate_object_hash(obj_hash)
            except InvalidObjectHashError:
                self._send_error(400, "malformed object hash")
                return
            try:
                size = vcs.backend.blob_size(obj_hash)
            except FileNotFoundError:
                self._send_error(404, "object not found")
                return
            # Streamed straight off disk: the server never holds an object in RAM,
            # so serving a multi-gigabyte base blob costs one chunk of memory.
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(size))
            self.end_headers()
            for chunk in vcs.backend.iter_blob(obj_hash, CHUNK_SIZE):
                self.wfile.write(chunk)
            return

        self._send_error(404, "no such endpoint")

    # ------------------------------------------------------------------
    # POST / PUT (push)
    # ------------------------------------------------------------------

    def do_PUT(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        vcs: SynapseVCS = self.server.vcs

        if not getattr(self.server, "allow_push", False):
            self._send_error(403, "this peer is read-only; start it with allow_push=True")
            return

        if path.startswith("/objects/"):
            obj_hash = path.split("/objects/", 1)[1]
            try:
                validate_object_hash(obj_hash)
            except InvalidObjectHashError:
                self._send_error(400, "malformed object hash")
                return
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                self._send_error(400, "malformed Content-Length")
                return
            # `length == 0` is legitimate: an empty tracked file is the empty blob
            # (e3b0c442...), a real object. Rejecting it made any repository
            # containing one impossible to replicate by push, while pull handled it
            # fine -- an asymmetry with no reason behind it.
            if length < 0 or length > MAX_OBJECT_BYTES:
                self._send_error(413, "missing or implausible Content-Length")
                return
            try:
                # write_stream_expecting hashes as it stages and refuses to publish
                # anything whose digest does not match the requested address, so a
                # client cannot plant arbitrary bytes under a name of its choosing.
                vcs.backend.write_stream_expecting(
                    obj_hash, _read_exactly(self.rfile, length, CHUNK_SIZE))
            except ValueError as e:
                self._send_error(409, str(e), drain=False)
                return
            self._send_json({"stored": obj_hash})
            return

        if path.startswith("/refs/"):
            branch = path.split("/refs/", 1)[1]
            # A branch name becomes a filename under `.synapsefs/refs/`; without this
            # `PUT /refs/../../pwned` wrote outside the refs directory.
            try:
                validate_branch_name(branch)
            except ValueError:
                self._send_error(400, "invalid branch name")
                return
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length) if length else b""
            try:
                commit_hash = json.loads(body.decode("utf-8"))["commit"]
                validate_object_hash(commit_hash)
            except (ValueError, KeyError, UnicodeDecodeError):
                self._send_error(400, "expected JSON body {\"commit\": \"<sha256>\"}", drain=False)
                return

            # A ref may only be advanced once every object it reaches is present and
            # intact. Otherwise a push that died halfway would leave the branch
            # pointing at a commit this repository cannot read.
            with self.server.push_lock:
                try:
                    missing = _missing_from_head(vcs, commit_hash)
                except (ValueError, FileNotFoundError) as e:
                    self._send_error(409, f"cannot resolve pushed head: {e}", drain=False)
                    return
                if missing:
                    self._send_error(
                        409,
                        f"refusing to advance '{branch}': {len(missing)} object(s) "
                        f"still missing, e.g. {missing[0][:16]}...", drain=False)
                    return

                current = vcs.get_branch(branch)
                if current is not None and current != commit_hash:
                    # `_is_ancestor` walks the DAG and raises if any commit along the
                    # way is unreadable; an incomplete local history used to escape as
                    # an unhandled FileNotFoundError, killing the connection with no
                    # response at all (the client saw RemoteDisconnected).
                    try:
                        is_ff = vcs._is_ancestor(current, commit_hash)
                    except (ValueError, FileNotFoundError) as e:
                        self._send_error(
                            409, f"cannot determine fast-forward status: {e}",
                            drain=False)
                        return
                    if not is_ff:
                        self._send_error(
                            409,
                            f"non-fast-forward push to '{branch}': {commit_hash[:12]} "
                            f"does not descend from {current[:12]}", drain=False)
                        return
                vcs.update_branch(branch, commit_hash)
            self._send_json({"branch": branch, "head": commit_hash})
            return

        self._send_error(404, "no such endpoint")


def _read_exactly(stream, length: int, chunk_size: int) -> Iterable[bytes]:
    """Yield exactly `length` bytes from `stream` in chunks, or raise on a short body."""
    remaining = length
    while remaining > 0:
        chunk = stream.read(min(chunk_size, remaining))
        if not chunk:
            raise ValueError(
                f"connection closed with {remaining} bytes of the object outstanding")
        remaining -= len(chunk)
        yield chunk


def _missing_from_head(vcs: SynapseVCS, head: str) -> List[str]:
    """
    Objects reachable from `head` that this repository does not have.

    Uses the *detailed* traversal, which reports objects it could not read rather than
    skipping them. The previous version derived `reachable` from a walk that stopped
    dead at any missing commit, so everything beneath a hole was never enumerated and
    could not be reported missing -- the guard passed while the history was
    unreadable, and a peer's repository was left permanently broken from that ref.
    """
    if not vcs.backend.exists(head):
        return [head]
    reachable, unreadable = collect_reachable_objects_detailed(vcs.store, head)
    missing = [h for h in reachable if not vcs.backend.exists(h)]
    return list(dict.fromkeys(unreadable + missing))


class SynapseSyncClient:
    """
    Client for synchronising checkpoints with a remote SynapseFS peer.

    Transfers only the Merkle objects the other side is missing, streams every object
    in chunks so no transfer is bounded by RAM, and verifies each received object
    against the content address it was requested under before it is stored.
    """

    def __init__(self, local_repo_dir: str):
        self.vcs = SynapseVCS(local_repo_dir)

    # ------------------------------------------------------------------
    # pull
    # ------------------------------------------------------------------

    def fetch(self, remote_url: str, branch: str = "main",
              force: bool = False) -> Dict[str, any]:
        """
        Fetch `branch` from a peer and advance the local ref to match.

        Two safety checks stand between the transfer and the ref move, both of which
        were missing:

        * **Completeness.** The peer's manifest was taken as the definition of "every
          object reachable from that head". A peer whose own store had a hole -- or one
          serving a deliberately truncated manifest -- got the local ref advanced onto a
          commit this repository could not read, reported as a successful pull. In the
          worst observed case the manifest was `[]`, zero objects moved, and the branch
          was still repointed at a dangling hash. The reachable set is now re-derived
          *locally* from the transferred objects before the ref moves.
        * **Fast-forward.** The ref was overwritten unconditionally, so pulling from a
          diverged or unrelated peer silently orphaned local commits with no warning
          and no merge. Now refused unless `force=True`, mirroring the guard the server
          already applies to push.
        """
        remote_url = remote_url.rstrip("/")
        validate_branch_name(branch)

        # 1. Query remote branch refs
        with urllib.request.urlopen(f"{remote_url}/refs") as resp:
            remote_refs = json.loads(resp.read().decode('utf-8'))

        if branch not in remote_refs or not remote_refs[branch]:
            raise ValueError(f"Remote branch '{branch}' not found.")

        remote_head = remote_refs[branch]
        # Never let a peer-supplied string reach a ref file unchecked.
        try:
            validate_object_hash(remote_head)
        except InvalidObjectHashError:
            raise ValueError(
                f"Peer advertised a malformed head for '{branch}': {remote_head!r}")

        # 2. Get remote reachable objects manifest
        with urllib.request.urlopen(f"{remote_url}/manifest?head={remote_head}") as resp:
            remote_hashes = json.loads(resp.read().decode('utf-8'))

        # 3. Compute delta (missing blocks only)
        missing_hashes = compute_missing_objects(self.vcs.store, remote_hashes)

        transferred_bytes = 0
        # 4. Stream only missing objects.
        #
        #    Each object is staged to disk in chunks and its SHA-256 checked against
        #    the hash it was requested under *before* it is published. A peer that
        #    serves corrupted or substituted bytes fails here, with the object store
        #    untouched and the branch ref unmoved -- previously such bytes were stored
        #    under the hash of whatever arrived and the ref was advanced to a commit
        #    the repository did not have.
        for obj_hash in missing_hashes:
            req = urllib.request.Request(f"{remote_url}/objects/{obj_hash}")
            with urllib.request.urlopen(req) as resp:
                declared = resp.headers.get("Content-Length")
                if declared is not None and int(declared) > MAX_OBJECT_BYTES:
                    raise ValueError(
                        f"Peer declared an implausible object size for {obj_hash[:16]}...")
                self.vcs.backend.write_stream_expecting(
                    obj_hash, _iter_response(resp, CHUNK_SIZE))
            transferred_bytes += self.vcs.backend.blob_size(obj_hash)

        # 5. Re-derive the reachable set locally. The peer told us what to fetch; it
        #    does not get to define whether the result is complete.
        local_reachable, unreadable = collect_reachable_objects_detailed(
            self.vcs.store, remote_head)
        if unreadable:
            raise ValueError(
                f"Refusing to advance '{branch}': after transfer, "
                f"{len(unreadable)} object(s) reachable from {remote_head[:12]} are "
                f"still missing or unreadable locally (e.g. {unreadable[0][:16]}...). "
                f"The peer's manifest was incomplete; the local branch is unchanged."
            )

        # 6. Do not silently discard local history. An unrelated or diverged branch is
        #    a merge decision, not something a fetch should make on the user's behalf.
        local_head = self.vcs.get_branch(branch)
        diverged = False
        if local_head and local_head != remote_head:
            # Evaluated even under `force` so the caller can be told, accurately, that
            # local history was discarded.
            try:
                diverged = not self.vcs._is_ancestor(local_head, remote_head)
            except (ValueError, FileNotFoundError):
                diverged = True
            if diverged and not force:
                raise ValueError(
                    f"Refusing to advance '{branch}': {remote_head[:12]} does not "
                    f"descend from local {local_head[:12]}. Pulling would orphan local "
                    f"commits. Merge the histories, or re-run with force=True "
                    f"(CLI: --force) to discard the local branch."
                )

        # 7. Only now, with every object present, verified and safe to adopt.
        self.vcs.update_branch(branch, remote_head)

        return {
            "remote_head": remote_head,
            "total_objects": len(remote_hashes),
            "transferred_objects": len(missing_hashes),
            "transferred_bytes": transferred_bytes,
            "forced": diverged,
        }

    # ------------------------------------------------------------------
    # push
    # ------------------------------------------------------------------

    def push(self, remote_url: str, branch: str = "main") -> Dict[str, any]:
        """
        Upload the local branch to a remote peer.

        Mirror image of `fetch`: ask the peer what it already has, send only the
        difference, and move its ref last so it never points at a commit whose objects
        have not fully arrived. The peer re-verifies every object's content address on
        receipt, so a corrupted upload is rejected there too.
        """
        remote_url = remote_url.rstrip("/")

        local_head = self.vcs.get_branch(branch)
        if not local_head:
            raise ValueError(f"Local branch '{branch}' does not exist or has no commits.")

        local_objects = list(collect_reachable_objects(self.vcs.store, local_head))

        # What does the remote already have? Its manifest for its own head is the
        # cheapest answer; anything it cannot resolve counts as missing.
        with urllib.request.urlopen(f"{remote_url}/refs") as resp:
            remote_refs = json.loads(resp.read().decode('utf-8'))
        remote_head = remote_refs.get(branch)

        remote_have = set()
        if remote_head:
            try:
                with urllib.request.urlopen(f"{remote_url}/manifest?head={remote_head}") as resp:
                    remote_have = set(json.loads(resp.read().decode('utf-8')))
            except urllib.error.HTTPError:
                remote_have = set()

        to_send = [h for h in local_objects if h not in remote_have]

        transferred_bytes = 0
        for obj_hash in to_send:
            size = self.vcs.backend.blob_size(obj_hash)
            req = urllib.request.Request(
                f"{remote_url}/objects/{obj_hash}",
                data=_ChunkedBody(self.vcs.backend.iter_blob(obj_hash, CHUNK_SIZE)),
                method="PUT",
            )
            req.add_header("Content-Type", "application/octet-stream")
            req.add_header("Content-Length", str(size))
            with urllib.request.urlopen(req):
                pass
            transferred_bytes += size

        body = json.dumps({"commit": local_head}).encode("utf-8")
        req = urllib.request.Request(
            f"{remote_url}/refs/{branch}", data=body, method="PUT")
        req.add_header("Content-Type", "application/json")
        with urllib.request.urlopen(req) as resp:
            result = json.loads(resp.read().decode("utf-8"))

        return {
            "local_head": local_head,
            "remote_head": result.get("head"),
            "total_objects": len(local_objects),
            "transferred_objects": len(to_send),
            "transferred_bytes": transferred_bytes,
        }


def _iter_response(resp, chunk_size: int) -> Iterable[bytes]:
    while True:
        chunk = resp.read(chunk_size)
        if not chunk:
            return
        yield chunk


class _ChunkedBody:
    """
    File-like adapter so urllib can send a generator body without materialising it.

    urllib calls `read(n)` on a non-bytes body; wrapping the object-store iterator
    keeps a multi-gigabyte upload at one chunk of resident memory.
    """

    def __init__(self, chunks: Iterable[bytes]):
        self._chunks = iter(chunks)
        self._buf = b""

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            rest = self._buf + b"".join(self._chunks)
            self._buf = b""
            return rest
        while len(self._buf) < size:
            try:
                self._buf += next(self._chunks)
            except StopIteration:
                break
        out, self._buf = self._buf[:size], self._buf[size:]
        return out
