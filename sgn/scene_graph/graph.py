"""The scene graph as data: nodes, edges and the change log, with the questions a planner asks. No other sgn imports.

    g = SceneGraph.load("outputs/run/scene_graph.json")
    for n in g.find("green book"):  print(n.name, n.state, n.center, g.where(n.id))
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

PRESENT, GONE = "present", "gone"
SUPPORT = ("on", "in", "mounted_on")        # relations that say where an object is; at most one of them per object


@dataclass
class Node:
    id: int                                 # track id; floor / ceiling / walls: 1 000 000 and up
    name: str                               # phrase from the naming stage, else the detector's class name
    label: str = ""                         # the detector's class name
    kind: str = "object"                    # object | structure
    state: str = PRESENT                    # gone: its place was seen empty, and it was not found elsewhere
    center: list | None = None              # [3] world (m): where it is, or was last seen
    size: list | None = None                # [3] extent along the world axes
    first_seen: int = 0                     # source frame numbers
    last_seen: int = 0
    hits: int = 0                           # matched detections
    moves: int = 0


@dataclass
class Edge:
    subject: int
    relation: str                           # on | in | mounted_on | near (near is symmetric, kept once)
    object: int
    score: float = 0.0
    by: str = "model"                       # model: the relations stage; geometry: the shape right under the object


@dataclass
class SceneGraph:
    nodes: dict[int, Node] = field(default_factory=dict)
    edges: list[Edge] = field(default_factory=list)
    log: list[dict] = field(default_factory=list)       # by time: {frame, event: seen | moved | gone | back, id, ...}

    # ------------------------------------------------------------------------------------------------ questions
    def find(self, text: str) -> list[Node]:
        """Objects whose name or class has all the words (an exact name alone, if there is one), present ones first."""
        words = set(text.lower().split())
        hit = [n for n in self.nodes.values() if words <= set(f"{n.name} {n.label}".lower().split())]
        hit = [n for n in hit if n.name.lower() == text.lower()] or hit
        return sorted(hit, key=lambda n: (n.state != PRESENT, n.id))

    def support(self, i: int) -> Edge | None:
        """What the object is on, in or mounted on."""
        return next((e for e in self.edges if e.subject == i and e.relation in SUPPORT), None)

    def holds(self, i: int) -> list[Node]:
        """Objects on, in or mounted on this one."""
        return [self.nodes[e.subject] for e in self.edges if e.object == i and e.relation in SUPPORT]

    def near(self, i: int) -> list[Node]:
        return [self.nodes[e.object if e.subject == i else e.subject] for e in self.edges
                if e.relation == "near" and i in (e.subject, e.object)]

    def where(self, i: int) -> str:
        """'on black desk, on floor'; for a gone object, where it was."""
        if self.nodes[i].state == GONE:
            last = next((x for x in reversed(self.log) if x["id"] == i and x["event"] == "gone"), {})
            was = last.get("from")
            return "gone" + (f", was {self._place(was)}" if was else "")
        out, seen = [], {i}
        while (e := self.support(i)) and e.object not in seen:
            out.append(f"{e.relation.replace('_', ' ')} {self.nodes[e.object].name}")
            i = e.object
            seen.add(i)
        return ", ".join(out) or "place unknown"

    def _place(self, p: dict) -> str:
        return f"{p['relation'].replace('_', ' ')} {self.nodes[p['object']].name}" if p.get("relation") else \
            "at (%.1f, %.1f, %.1f)" % tuple(p["center"])

    # ----------------------------------------------------------------------------------------------------- text
    def text(self) -> str:
        """The graph as an indented tree of what stands on what, then what is gone, then the changes."""
        lines, done = [], set()

        def add(i, depth):
            done.add(i)
            n, e = self.nodes[i], self.support(i)
            near = [f"{m.name} [{m.id}]" for m in self.near(i)]
            lines.append("  " * depth + (f"{e.relation.replace('_', ' ')}: " if e and depth else "")
                         + f"{n.name} [{i}]" + (f"  (near {', '.join(near)})" if near else ""))
            for c in sorted(self.holds(i), key=lambda c: c.id):
                if c.id not in done:
                    add(c.id, depth + 1)
        for n in sorted(self.nodes.values(), key=lambda n: (n.kind != "structure", n.id)):
            if n.id not in done and n.state == PRESENT and self.support(n.id) is None:
                add(n.id, 0)
        gone = [n for n in self.nodes.values() if n.state == GONE]
        if gone:
            lines += ["", "gone:"] + [f"  {n.name} [{n.id}]: {self.where(n.id)}" for n in gone]
        changes = [x for x in self.log if x["event"] != "seen"]
        if changes:
            lines += ["", "changes:"] + ["  " + self.sentence(x) for x in changes]
        return "\n".join(lines)

    def sentence(self, x: dict) -> str:
        s = f"frame {x['frame']}: {self.nodes[x['id']].name} [{x['id']}] "
        if x["event"] == "moved":
            d = sum((a - b) ** 2 for a, b in zip(x["from"]["center"], x["to"]["center"])) ** 0.5
            return s + f"moved {d:.1f} m, {self._place(x['from'])} -> {self._place(x['to'])}"
        return s + {"seen": "first seen", "back": "is back", "gone": "is gone"}[x["event"]] + \
            (f", was {self._place(x['from'])}" if x["event"] == "gone" and x.get("from") else "")

    # ----------------------------------------------------------------------------------------------------- files
    def to_dict(self) -> dict:
        return {"nodes": [asdict(n) for n in self.nodes.values()], "edges": [asdict(e) for e in self.edges], "log": self.log}

    @classmethod
    def from_dict(cls, d: dict) -> "SceneGraph":
        return cls({n["id"]: Node(**n) for n in d["nodes"]}, [Edge(**e) for e in d["edges"]], d["log"])

    def save(self, path) -> None:
        json.dump(self.to_dict(), open(path, "w"), indent=1)

    @classmethod
    def load(cls, path) -> "SceneGraph":
        return cls.from_dict(json.load(open(path)))
