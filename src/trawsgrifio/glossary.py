"""Pick the glossary terms that fit a transcription's context, within Whisper's prompt limit.

Glossary: TSV with a header, columns term, kind (term|place|person|group), weight, years, collections
(years and collections comma-separated, may be empty). Whisper reads at most 224 prompt tokens, so a big
glossary (hundreds of names) can't go in whole: cultural terms and places come first, then the people and
groups that best match the context (named in it, same year, same collection), then the most frequent.
"""
import csv
import re
from dataclasses import dataclass
from pathlib import Path

BUDGET = 180  # tokens, leaving room for the previous caption when context is on


@dataclass
class Term:
    term: str
    kind: str
    weight: float
    years: set
    collections: set


def load(path: str | Path) -> list[Term]:
    with open(path, encoding="utf-8") as f:
        return [Term(r["term"], r["kind"], float(r.get("weight") or 1),
                     set(filter(None, (r.get("years") or "").split(","))),
                     set(filter(None, (r.get("collections") or "").split(","))))
                for r in csv.DictReader(f, delimiter="\t")]


def tokens(text: str) -> int:
    """Rough Whisper token count: names split into several sub-word tokens."""
    return max(1, round(len(text) / 3))


def fold(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower())


def select(terms: list[Term], context: str = "", budget: int = BUDGET, base: int = 15) -> list[str]:
    ctx = fold(context)
    years = set(re.findall(r"\b(?:19|20)\d\d\b", context))
    colls = {c for t in terms for c in t.collections if c and c in ctx}

    def score(t: Term) -> float:
        s = min(t.weight, 50) / 50
        if fold(t.term) in ctx:
            s += 10          # named in the context (e.g. the video title): almost certainly said
        if years & t.years:
            s += 2
        if colls & t.collections:
            s += 1
        return s

    fixed = [t for t in terms if t.kind in ("term", "place")]
    # always: the most frequent cultural terms and places that fit; context matches go first
    fixed.sort(key=lambda t: (-(fold(t.term) in ctx), -t.weight))
    people = sorted((t for t in terms if t.kind not in ("term", "place")), key=lambda t: (-score(t), t.term))
    chosen, used = [], 0
    for t in fixed[:base] + [p for p in people if score(p) >= 1] + fixed[base:]:
        cost = tokens(t.term) + 1
        if used + cost > budget:
            continue
        chosen.append(t.term)
        used += cost
    return chosen


def prompt(path: str | None, context: str = "", extra: str | None = None) -> str | None:
    """--names (always first) plus the glossary terms that fit the context, as one prompt."""
    names = [n.strip() for n in (extra or "").rstrip(".").split(",") if n.strip()]
    if path:
        used = {fold(n) for n in names}
        names += [t for t in select(load(path), context, BUDGET - sum(tokens(n) + 1 for n in names))
                  if fold(t) not in used]
    return ", ".join(names) + "." if names else None
