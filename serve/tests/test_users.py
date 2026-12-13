"""Team users (--users-file, tools/keys.py): one key per person, model APIs only, a per-user limit, a usage log."""
from __future__ import annotations

import contextlib
import http.client
import io
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from serve.engine.mock import MockEngine  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.handler import serve  # noqa: E402
from serve.service import Service  # noqa: E402
from serve.users import UserBusy, Users, user_path_allowed  # noqa: E402
from serve.util.text import ByteTokenizer  # noqa: E402
import keys  # noqa: E402


def make_key(path: Path, name: str, *extra: str) -> str:
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
        assert keys.main([str(path), "add", name, *extra]) == 0
    return out.getvalue().split(": ", 1)[1].strip()


def run_keys(path: Path, *args: str) -> str:
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
        assert keys.main([str(path), *args]) == 0
    return out.getvalue()


class UsersFile(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = Path(self.dir.name) / "users.json"

    def tearDown(self):
        self.dir.cleanup()

    def test_keys_are_kept_as_hashes_and_owner_only(self):
        key = make_key(self.path, "alice")
        self.assertTrue(key.startswith("qk-"))
        self.assertNotIn(key, self.path.read_text())
        self.assertEqual(os.stat(self.path).st_mode & 0o777, 0o600)
        self.assertEqual(Users(self.path).who(key), "alice")
        self.assertIsNone(Users(self.path).who(key + "x"))

    def test_revoke_rotate_and_remove_apply_without_a_restart(self):
        alice, bob = make_key(self.path, "alice"), make_key(self.path, "bob")
        users = Users(self.path)
        self.assertEqual((users.who(alice), users.who(bob)), ("alice", "bob"))
        time.sleep(0.01)
        run_keys(self.path, "revoke", "alice")
        self.assertIsNone(users.who(alice))
        self.assertEqual(users.who(bob), "bob")                 # the others keep working
        run_keys(self.path, "enable", "alice")
        self.assertEqual(users.who(alice), "alice")
        new = run_keys(self.path, "rotate", "alice").split(": ", 1)[1].strip()
        self.assertIsNone(users.who(alice))
        self.assertEqual(users.who(new), "alice")
        run_keys(self.path, "remove", "bob")
        self.assertIsNone(users.who(bob))

    def test_a_broken_file_keeps_the_users_read_before(self):
        key = make_key(self.path, "alice")
        users = Users(self.path)
        with contextlib.redirect_stdout(io.StringIO()):
            self.path.write_text("{not json")
            self.assertEqual(users.who(key), "alice")
        with self.assertRaises(ValueError):
            Users(self.path)                                   # but a server does not start on one

    def test_the_limit_counts_requests_in_flight(self):
        make_key(self.path, "alice", "--max-running", "2")
        make_key(self.path, "bob", "--max-running", "0")
        users = Users(self.path)
        users.acquire("alice")
        users.acquire("alice")
        with self.assertRaises(UserBusy):
            users.acquire("alice", wait_s=0.05)
        threading.Timer(0.1, users.release, ("alice",)).start()
        users.acquire("alice", wait_s=2.0)                     # a place freed while waiting is taken
        users.release("alice")
        users.release("alice")
        users.acquire("alice")
        for _ in range(10):
            users.acquire("bob")                               # 0: no limit

    def test_usage_adds_up_per_user(self):
        make_key(self.path, "alice")
        users = Users(self.path)
        users.record({"user": "alice", "time": time.time(), "prompt_tokens": 1000, "reused": 900, "output_tokens": 50,
                      "duration_s": 3.0})
        users.record({"user": "alice", "time": time.time(), "prompt_tokens": 2000, "reused": 0, "output_tokens": 10,
                      "duration_s": 1.0})
        users.record({"user": None, "prompt_tokens": 5})       # the admin's requests are not a user's
        rows = keys.usage(self.path, None)
        self.assertEqual(rows, [("alice", 2, 3000, 2100, 60, 4.0)])

    def test_user_paths(self):
        for method, path in (("POST", "/v1/messages"), ("POST", "/v1/chat/completions"), ("POST", "/v1/v1/messages"),
                             ("POST", "/v1/messages/count_tokens"), ("GET", "/v1/models"), ("GET", "/health")):
            self.assertTrue(user_path_allowed(method, path), path)
        for method, path in (("POST", "/unload"), ("POST", "/load"), ("POST", "/v1/vram"), ("POST", "/api/pricing"),
                             ("POST", "/sleep"), ("GET", "/metrics"), ("GET", "/slots"), ("GET", "/v1/status")):
            self.assertFalse(user_path_allowed(method, path), path)


class UsersOverHttp(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = Path(self.dir.name) / "users.json"
        self.alice = make_key(self.path, "alice", "--max-running", "1")
        tok = ByteTokenizer()
        self.svc = Service(MockEngine(tok, "ok", max_context=4096), tok,
                           ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        self.svc.api_key = "admin-key"
        with contextlib.redirect_stdout(io.StringIO()):
            self.svc.users = Users(self.path)
        import serve.users as team_users
        self.prev, team_users.ACTIVE = team_users.ACTIVE, self.svc.users
        self.httpd = serve(self.svc, port=0)
        self.port = self.httpd.server_address[1]

    def tearDown(self):
        import serve.users as team_users
        team_users.ACTIVE = self.prev
        self.httpd.shutdown()
        self.httpd.server_close()
        self.dir.cleanup()

    def req(self, method, path, key=None, body=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        headers = {"Content-Type": "application/json"}
        if key:
            headers["x-api-key"] = key
        try:
            conn.request(method, path, body=json.dumps(body) if body is not None else None, headers=headers)
            r = conn.getresponse()
            return r.status, r.read(), dict(r.getheaders())
        finally:
            conn.close()

    def message(self, key):
        return self.req("POST", "/v1/messages", key, {"model": self.svc.model, "max_tokens": 8,
                                                      "messages": [{"role": "user", "content": "hi"}]})

    def test_a_user_key_reaches_the_model_apis_only(self):
        self.assertEqual(self.message(self.alice)[0], 200)
        self.assertEqual(self.req("GET", "/v1/models", self.alice)[0], 200)
        for method, path in (("GET", "/metrics"), ("GET", "/slots"), ("POST", "/unload")):
            status, body, _ = self.req(method, path, self.alice, {} if method == "POST" else None)
            self.assertEqual(status, 403, path)
            self.assertIn(b"permission_error", body)
        self.assertEqual(self.req("GET", "/metrics", "admin-key")[0], 200)     # the admin key reaches everything
        self.assertEqual(self.message("qk-wrong")[0], 401)
        self.assertEqual(self.message(None)[0], 401)

    def test_a_user_over_the_limit_gets_429_and_retries(self):
        self.svc.users.acquire("alice")                       # one request of alice's in flight (limit 1)
        status, body, headers = self.message(self.alice)
        self.assertEqual(status, 429)
        self.assertIn(b"rate_limit_error", body)
        self.assertEqual(headers.get("Retry-After"), "2")
        self.svc.users.release("alice")
        self.assertEqual(self.message(self.alice)[0], 200)
        for _ in range(100):                                  # the place is given back just after the last byte
            if not self.svc.users.running:
                break
            time.sleep(0.01)
        self.assertEqual(self.svc.users.running, {})

    def test_finished_requests_name_their_user_and_are_logged(self):
        self.assertEqual(self.message(self.alice)[0], 200)
        self.assertEqual(self.message("admin-key")[0], 200)
        self.assertEqual([h.get("user") for h in list(self.svc.history)[-2:]], ["alice", None])
        log = [json.loads(line) for line in self.svc.users.usage_path.read_text().splitlines()]
        self.assertEqual([e["user"] for e in log], ["alice"])
        self.assertGreater(log[0]["output_tokens"], 0)


if __name__ == "__main__":
    unittest.main()
