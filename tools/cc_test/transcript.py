"""A Claude Code stream-json log (claude -p --output-format stream-json --verbose) as a short readable transcript.
  transcript.py LOG          # thinking / text / tool calls / tool results, one line each, repeats folded
  transcript.py --stats LOG  # one line: turns, tool calls, result subtype
"""
import json
import sys


def events(path):
    for line in open(path, encoding="utf-8", errors="replace"):
        try:
            yield json.loads(line)
        except ValueError:
            continue


def lines(path):
    for e in events(path):
        t = e.get("type")
        if t == "assistant":
            for c in e["message"]["content"]:
                if c["type"] == "text":
                    yield "TEXT: " + c["text"][:400].replace("\n", " | ")
                elif c["type"] == "tool_use":
                    yield "TOOL: " + c["name"] + " " + json.dumps(c["input"])[:200]
                elif c["type"] == "thinking":
                    yield "THINK: " + c["thinking"][:160].replace("\n", " ")
        elif t == "user":
            for c in e["message"]["content"]:
                if isinstance(c, dict) and c.get("type") == "tool_result":
                    yield "RESULT: " + str(c.get("content"))[:200].replace("\n", " | ")
        elif t == "result":
            yield "FINAL: " + json.dumps({k: e.get(k) for k in ("subtype", "is_error", "num_turns", "duration_ms")})


def stats(path):
    tools, final = 0, {}
    for e in events(path):
        if e.get("type") == "assistant":
            tools += sum(1 for c in e["message"]["content"] if c["type"] == "tool_use")
        elif e.get("type") == "result":
            final = e
    return f"{final.get('num_turns', '?')} turns, {tools} tool calls, {final.get('subtype', 'no result')}"


if __name__ == "__main__":
    if sys.argv[1] == "--stats":
        print(stats(sys.argv[2]))
    else:
        last, n = None, 0
        for line in list(lines(sys.argv[1])) + [None]:
            if line == last:
                n += 1
                continue
            if last is not None:
                print(last if n == 1 else f"{last}   (x{n})")
            last, n = line, 1
