#!/usr/bin/env python3
"""Terminal monitor for the engine's statistics: Strata's monitor (MIT, see LICENSE.strata), read-only.

  monitor/monitor.py                                  # the TUI against http://127.0.0.1:8002
  monitor/monitor.py --url http://HOST:PORT --once    # one text snapshot
  monitor/monitor.py --once --json                    # one snapshot as JSON

It polls /health, /v1/status and /metrics. The server's API key, if it has one, is read from the environment
variable --key-env names (default ENGINE_API_KEY), never from the command line.
"""
import argparse, json, os, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))   # the strata_cli package beside this file

from strata_cli.client import ClientError, Endpoint      # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8002", help="server root (default http://127.0.0.1:8002)")
    ap.add_argument("--key-env", default="ENGINE_API_KEY", help="environment variable holding the API key")
    ap.add_argument("--timeout", type=float, default=3.0)
    ap.add_argument("--once", action="store_true", help="print one snapshot instead of starting the TUI")
    ap.add_argument("--json", action="store_true", help="with --once: the snapshot as JSON")
    ap.add_argument("--interval", type=float, default=1.0, help="seconds between polls, 0.5-30")
    ap.add_argument("--requests", type=int, default=12, help="recent requests listed, 1-50")
    ap.add_argument("--theme", choices=("auto", "dark", "light", "terminal"), default="auto")
    ap.add_argument("--color", choices=("auto", "always", "never"), default="auto")
    ap.add_argument("--glyphs", choices=("auto", "unicode", "braille", "ascii"), default="auto")
    a = ap.parse_args()
    if not 0.5 <= a.interval <= 30 or not 1 <= a.requests <= 50:
        ap.error("--interval must be 0.5-30 seconds and --requests 1-50")
    if a.json and not a.once:
        ap.error("--json needs --once")
    try:
        endpoint = Endpoint(a.url.rstrip("/"), os.environ.get(a.key_env), a.timeout)
        if a.once:
            snapshot = endpoint.snapshot()
            if a.json:
                print(json.dumps({"schema_version": 1, "ok": True, "snapshot": snapshot}, ensure_ascii=False, allow_nan=False))
            else:
                from strata_cli.render import render_view
                print(render_view(snapshot, "overview", width=80, height=24))
            return 0
        if not sys.stdout.isatty():
            ap.error("the interactive monitor needs a terminal; use --once")
        try:
            from strata_cli.monitor import MonitorApp
        except ImportError:
            print("the monitor needs textual: pip install -r requirements-monitor.txt", file=sys.stderr)
            return 5
        MonitorApp(endpoint, None, interval=a.interval, requests=a.requests, theme=a.theme, color=a.color, glyphs=a.glyphs).run()
        return 0
    except ClientError as e:
        print(f"monitor: {e}", file=sys.stderr)
        return e.exit_code
    except ValueError as e:
        print(f"monitor: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
