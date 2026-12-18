"""Keyword search over the policy documents, so the agent quotes policy instead of guessing.

A compact BM25 over markdown sections; see github.com/Muhammad-Ilyas146/grounded-qa for the
full retrieval system and its evaluation.
"""

import math
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

POLICIES = Path(__file__).resolve().parents[2] / "data" / "policies"
STOP = set(
    "a an and are as at be by can do does for from how i if in is it my of on or the to "
    "what when where which who will with you your".split()
)


def _tokens(text: str) -> list[str]:
    return [t.rstrip("s") for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP]


@lru_cache
def _sections() -> list[tuple[str, str]]:
    out = []
    for path in sorted(POLICIES.glob("*.md")):
        text = path.read_text()
        title = re.search(r"^# (.+)$", text, re.MULTILINE).group(1)
        for heading, body in re.findall(r"^## ([^\n]+)\n(.+?)(?=\n## |\Z)", text, re.M | re.S):
            out.append((f"{title} > {heading}", body.strip()))
    return out


def search_policy(query: str, k: int = 3) -> list[dict]:
    sections = _sections()
    docs = [Counter(_tokens(f"{name} {body}")) for name, body in sections]
    avg = sum(sum(d.values()) for d in docs) / len(docs)
    df = Counter(t for d in docs for t in d)
    q = _tokens(query)
    scored = []
    for (name, body), d in zip(sections, docs, strict=True):
        length = sum(d.values())
        score = sum(
            math.log(1 + (len(docs) - df[t] + 0.5) / (df[t] + 0.5))
            * d[t]
            * 2.5
            / (d[t] + 1.5 * (0.25 + 0.75 * length / avg))
            for t in q
            if d[t]
        )
        scored.append((score, name, body))
    scored.sort(key=lambda x: -x[0])
    return [{"section": name, "text": body} for score, name, body in scored[:k] if score > 0]
