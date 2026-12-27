"""Commands and questions in words. Fixed sentences only; a language model can take this place: parse() -> Command."""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

FIND, EXPLORE, STOP, WHERE, HOLDS, LIST, UNKNOWN = "find", "explore", "stop", "where", "holds", "list", "unknown"
THE = r"(?:(?:the|a|an|my|some|any)\s+)?"
RULES = [
    (STOP, r"(?:stop|halt|wait|cancel|stand still)\b.*"),
    (EXPLORE, r"(?:explore|look around|map)\b.*"),
    (WHERE, rf"where(?:'s| is| are)\s+{THE}(?P<what>.+)"),
    (HOLDS, rf"what(?:'s| is| are)\s+(?:on|in)\s+{THE}(?P<what>.+)"),
    (LIST, r"(?:what (?:do|can|did) you see|what is (?:here|there)|list)\b.*"),
    (FIND, rf"(?:(?:please|can you|could you|now|then)\s+)*(?:find|search for|look for|go (?:over )?to|walk to|move to|"
           rf"take me to|bring me to|show me)\s+(?:me\s+)?{THE}(?P<what>.+)"),
]


@dataclass
class Command:
    kind: str
    what: str = ""


def parse(text: str) -> Command:
    t = re.sub(r"\s+", " ", text.strip().lower()).strip(" .!?")
    t = re.sub(r",? please$", "", t)
    for kind, rule in RULES:
        m = re.fullmatch(rule, t)
        if m:
            return Command(kind, m.groupdict().get("what") or "")
    return Command(UNKNOWN, t)


def matching(g, what: str, here=None) -> list:
    """Confirmed objects of the graph that are there and match, nearest first: by their name, then by the detector's class,
    then by a name they had before (names change as better views come, and the first may have been the right one)."""
    words, out = set(what.lower().split()), []
    here = np.zeros(3) if here is None else np.asarray(here)
    for n in g.nodes.values():
        if n.kind != "object" or n.state != "present" or not getattr(n, "sure", True):
            continue
        for rank, texts in enumerate(([n.name], [f"{n.name} {n.label}"], getattr(n, "heard", []))):
            if any(words <= set(t.lower().split()) for t in texts):
                out.append((rank, float(np.linalg.norm(np.array(n.center) - here)), n.id, n))
                break
    return [x[-1] for x in sorted(out, key=lambda x: x[:3])]


def answer(c: Command, g, here=None) -> str:
    there = [n for n in g.nodes.values() if n.kind == "object" and n.state == "present" and getattr(n, "sure", True)]
    if c.kind == LIST:
        return ", ".join(sorted(n.name for n in there)) or "Nothing yet."
    if c.kind in (WHERE, HOLDS):
        hit = matching(g, c.what, here) or [n for n in g.find(c.what) if n.kind != "object" or n.state != "present"]
        if not hit:
            return f"I have not seen {c.what} yet."
        if c.kind == WHERE:
            return "; ".join(f"{n.name} [{n.id}]: {g.where(n.id)}" for n in hit[:5])
        on = [m.name for n in hit for m in g.holds(n.id) if m.state == "present"]
        return ", ".join(on) or f"Nothing that I have seen on {hit[0].name}."
    return "I know: find ..., go to ..., explore, stop, where is ..., what is on ..., what do you see."
