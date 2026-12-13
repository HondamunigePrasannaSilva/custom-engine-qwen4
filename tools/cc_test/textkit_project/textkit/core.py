"""Small text helpers."""
import re
from collections import Counter


def word_count(text: str) -> int:
    """Number of words (runs of letters, digits or apostrophes)."""
    return len(re.findall(r"[A-Za-z0-9']+", text))


def top_words(text: str, n: int = 3) -> list[tuple[str, int]]:
    """The n most common words, lower-cased; ties broken alphabetically."""
    words = re.findall(r"[a-z0-9']+", text)
    counts = Counter(words)
    return sorted(counts.items(), key=lambda kv: (kv[1], kv[0]))[:n]


def slugify(title: str) -> str:
    """'Hello, World!' -> 'hello-world'."""
    s = re.sub(r"[^a-z0-9]+", "-", title.lower())
    return s


def wrap(text: str, width: int) -> list[str]:
    """Greedy word wrap: lines no longer than width (a longer word gets a line of its own)."""
    lines, cur = [], ""
    for w in text.split():
        if cur and len(cur) + 1 + len(w) > width:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}" if cur else w
    return lines
