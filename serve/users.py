"""Team users: one API key per person, kept as a hash in a users file the admin edits with tools/keys.py.

The users file is JSON: {"users": {"alice": {"key_sha256": "...", "max_running": 2, "disabled": false,
"created": 1797000000}}}. The server re-reads it when it changes, so adding or revoking a user needs no restart.
A user key reaches the inference API only (USER_PATHS); everything else needs the admin key (--api-key).
Each finished request of a user appends one JSON line to the usage log beside the users file (<users>.usage.jsonl).
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import threading
import time
from pathlib import Path

# what a team member's key may call: the model APIs and what a client reads to start; not the controls or the monitor
USER_POST = frozenset({"/v1/messages", "/v1/messages/count_tokens", "/v1/chat/completions", "/v1/completions",
                       "/v1/responses", "/v1/responses/input_tokens", "/tokenize", "/detokenize"})
USER_GET = frozenset({"/v1/models", "/models", "/health"})


class UserBusy(Exception):
    """A user already has their limit of requests in flight: the client should retry (429)."""


def key_hash(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def user_path_allowed(method: str, path: str) -> bool:
    if method == "GET":
        return path in USER_GET or path.startswith("/v1/models/") or path.startswith("/models/")
    return path in USER_POST or path.startswith("/v1/v1/") and path[3:] in USER_POST


class Users:
    """The users file, re-read when its modification time changes; per-user requests in flight; the usage log."""

    def __init__(self, path: str | os.PathLike):
        self.path = Path(path)
        self.usage_path = self.path.with_name(self.path.name + ".usage.jsonl")
        self.lock = threading.Lock()
        self.freed = threading.Condition(self.lock)
        self.stamp = None
        self.users: dict[str, dict] = {}
        self.running: dict[str, int] = {}
        self.reload()

    def reload(self) -> None:
        """Re-read the file when it changed. A file that does not parse keeps the users last read (and says so)."""
        try:
            st = self.path.stat()
        except OSError as e:
            raise ValueError(f"users file {self.path}: {e.strerror}") from None
        stamp = (st.st_mtime_ns, st.st_size)
        if stamp == self.stamp:
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8") or "{}")
            users = data.get("users", {})
            if not isinstance(users, dict) or not all(isinstance(u, dict) and isinstance(u.get("key_sha256"), str)
                                                      for u in users.values()):
                raise ValueError("expected {\"users\": {name: {\"key_sha256\": ...}}}")
        except (ValueError, OSError) as e:
            if self.stamp is None:
                raise ValueError(f"users file {self.path}: {e}") from None
            print(f"[server] users file {self.path} not re-read ({e}); keeping the {len(self.users)} users read before",
                  flush=True)
            return
        with self.lock:
            self.users, self.stamp = users, stamp
        print(f"[server] users: {sum(not u.get('disabled') for u in users.values())} active", flush=True)

    def who(self, given: str) -> str | None:
        """The user whose key this is, or None. Every user's hash is compared, in constant time each."""
        self.reload()
        h = key_hash(given).encode()
        found = None
        with self.lock:
            for name, u in self.users.items():
                if hmac.compare_digest(h, u["key_sha256"].encode()) and not u.get("disabled"):
                    found = name
        return found

    def acquire(self, name: str, wait_s: float = 2.0) -> None:
        """Take one of the user's places, waiting up to wait_s for one to free: a request that just answered gives
        its place back only after its last byte is sent, and the client's next turn may already be here."""
        deadline = time.monotonic() + wait_s
        with self.lock:
            while True:
                limit = self.users.get(name, {}).get("max_running")
                n = self.running.get(name, 0)
                if not (isinstance(limit, int) and limit > 0 and n >= limit):
                    break
                left = deadline - time.monotonic()
                if left <= 0:
                    raise UserBusy(f"{name} already has {n} request(s) running (limit {limit}); retry shortly")
                self.freed.wait(left)
            self.running[name] = n + 1

    def release(self, name: str) -> None:
        with self.lock:
            n = self.running.get(name, 0) - 1
            if n > 0:
                self.running[name] = n
            else:
                self.running.pop(name, None)
            self.freed.notify_all()

    def record(self, entry: dict) -> None:
        """One finished request of a user: appended to the usage log (never fails the request)."""
        if not entry.get("user"):
            return
        line = json.dumps({"time": int(entry.get("time") or time.time()), "user": entry["user"],
                           "path": entry.get("path"), "prompt_tokens": entry.get("prompt_tokens"),
                           "reused": entry.get("reused"), "output_tokens": entry.get("output_tokens"),
                           "duration_s": entry.get("duration_s"), "finish": entry.get("finish")})
        try:
            with self.lock, open(self.usage_path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except OSError as e:
            print(f"[server] usage log {self.usage_path}: {e.strerror}", flush=True)


# the server's users, when it was started with --users-file (serve.server sets it)
ACTIVE: Users | None = None


def record(entry: dict) -> None:
    if ACTIVE is not None:
        ACTIVE.record(entry)
