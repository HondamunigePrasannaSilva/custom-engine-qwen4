"""Team API keys for the engine's --users-file: one key per person, stored only as a hash.

  tools/keys.py FILE add NAME [--max-running N]   # make a user and print their key once
  tools/keys.py FILE rotate NAME                  # a new key for NAME (the old one stops working)
  tools/keys.py FILE revoke NAME                  # NAME's key stops working (the user stays, for their usage)
  tools/keys.py FILE enable NAME                  # undo revoke
  tools/keys.py FILE limit NAME N                 # at most N requests at once for NAME (0 = no limit)
  tools/keys.py FILE remove NAME                  # forget NAME entirely
  tools/keys.py FILE list                         # users, state, limit
  tools/keys.py FILE usage [--days D]             # requests and tokens per user, from FILE.usage.jsonl

The running server re-reads FILE on change: no restart. FILE is written atomically, readable by its owner only.
"""
import argparse
import json
import os
import re
import secrets
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.users import key_hash  # noqa: E402

NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def load(path: Path) -> dict:
    if not path.exists():
        return {"users": {}}
    data = json.loads(path.read_text(encoding="utf-8") or "{}")
    data.setdefault("users", {})
    return data


def save(path: Path, data: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1, sort_keys=True)
        f.write("\n")
    os.replace(tmp, path)


def new_key() -> str:
    return "qk-" + secrets.token_urlsafe(32)


def usage(path: Path, days: float | None) -> list[tuple]:
    log = path.with_name(path.name + ".usage.jsonl")
    since = time.time() - days * 86400 if days else 0
    per: dict[str, list] = {}
    if log.exists():
        for line in log.read_text(encoding="utf-8").splitlines():
            try:
                e = json.loads(line)
            except ValueError:
                continue
            if (e.get("time") or 0) < since:
                continue
            row = per.setdefault(e.get("user") or "?", [0, 0, 0, 0, 0.0])
            prompt, reused = e.get("prompt_tokens") or 0, e.get("reused") or 0
            row[0] += 1
            row[1] += prompt
            row[2] += max(0, prompt - reused)          # tokens actually read (the rest came from the cache)
            row[3] += e.get("output_tokens") or 0
            row[4] += e.get("duration_s") or 0.0
    return sorted(((u, *r) for u, r in per.items()), key=lambda r: -r[4])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file", type=Path)
    ap.add_argument("command", choices=("add", "rotate", "revoke", "enable", "limit", "remove", "list", "usage"))
    ap.add_argument("name", nargs="?")
    ap.add_argument("value", nargs="?", type=int)
    ap.add_argument("--max-running", type=int, default=2, help="with add: requests at once for this user (default 2)")
    ap.add_argument("--days", type=float, help="with usage: only the last D days")
    a = ap.parse_args(argv)
    data = load(a.file)
    users = data["users"]
    if a.command in ("list", "usage"):
        if a.command == "list":
            for n, u in sorted(users.items()):
                state = "revoked" if u.get("disabled") else "active"
                made = time.strftime("%Y-%m-%d", time.localtime(u.get("created", 0)))
                print(f"{n:<20} {state:<8} max running {u.get('max_running') or 'no limit':<9} since {made}")
            if not users:
                print("no users")
        else:
            rows = usage(a.file, a.days)
            print(f"{'user':<20} {'requests':>8} {'prompt tok':>12} {'read tok':>10} {'output tok':>11} {'busy':>8}")
            for u, req, prompt, read, out, busy in rows:
                print(f"{u:<20} {req:>8,} {prompt:>12,} {read:>10,} {out:>11,} {busy / 60:>7.1f}m")
            if not rows:
                print("no usage yet")
        return 0
    if not a.name or not NAME.match(a.name):
        ap.error("a user name: letters, digits, . _ - (up to 64)")
    if a.command == "add":
        if a.name in users:
            ap.error(f"{a.name} exists (rotate gives a new key)")
        key = new_key()
        users[a.name] = {"key_sha256": key_hash(key), "max_running": max(0, a.max_running), "created": int(time.time())}
        save(a.file, data)
        print(f"{a.name}: {key}")
        print("Give this key to the user now; only its hash is kept, it cannot be shown again.", file=sys.stderr)
        return 0
    if a.name not in users:
        ap.error(f"no user {a.name}")
    if a.command == "rotate":
        key = new_key()
        users[a.name].update(key_sha256=key_hash(key), disabled=False)
        save(a.file, data)
        print(f"{a.name}: {key}")
    elif a.command in ("revoke", "enable"):
        users[a.name]["disabled"] = a.command == "revoke"
        save(a.file, data)
        print(f"{a.name}: {'revoked' if a.command == 'revoke' else 'active'}")
    elif a.command == "limit":
        if a.value is None or a.value < 0:
            ap.error("limit NAME N (0 = no limit)")
        users[a.name]["max_running"] = a.value
        save(a.file, data)
        print(f"{a.name}: max running {a.value or 'no limit'}")
    elif a.command == "remove":
        del users[a.name]
        save(a.file, data)
        print(f"{a.name}: removed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
