"""A language model that reads the scene graph and acts through tools. It says where to go, never how: planning and driving
stay with the pilot, and every tool call is checked against the graph before anything moves.

    agent = Agent(LLM("qwen3.5:4b"))
    turn = agent.turn("bring me to the sofa by the window", graph, here, "standing still", start)
    agent.match("sofa", graph, ids, here)               # which of these objects are one? used while exploring

`start(name, arguments) -> str` begins a movement. Without a robot (evaluation) it can just return "ok".
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

import numpy as np

from .commands import FIND, parse
from .llm import LLM

GO_TO, SEARCH, EXPLORE, START, STOP = "go_to", "search", "explore", "go_to_start", "stop"
ROWS = 150                      # objects shown at once, the nearest ones; search() looks at all of them
JUDGE = 10                      # objects looked through at once in a search
ROUNDS = 3                      # times the model may correct a call that was refused
KEEP = 8                        # messages of the talk so far that it is shown


TOOLS = {                       # name: (arguments, what it does)
    GO_TO: ("object_id, name", "walk to one object that is in the object list; id and name as they are in its line"),
    SEARCH: ("what, not_ids", "explore until an object like this turns up, then walk to it; for things that are not in the list. "
             "what: what to look for, in the user's words. not_ids: objects of the list that are not meant, e.g. when asked for another one"),
    EXPLORE: ("", "walk around and look at everything, without looking for anything in particular"),
    START: ("", "walk back to where the robot started"),
    STOP: ("", "stop walking and give up the command"),
}

# The answer has a fixed form (the server lets nothing else through): small models that may choose between talking and
# calling a tool say that they will go and do not, or call tools when they are only asked something.
_CALLS = [{"type": "object", "additionalProperties": False, "required": ["tool", *need], "properties": {
    "tool": {"type": "string", "enum": [name]}, **{k: v for k, v in args.items()}}} for name, args, need in [
        (GO_TO, {"object_id": {"type": "integer"}, "name": {"type": "string", "maxLength": 60}}, ["object_id", "name"]),
        (SEARCH, {"what": {"type": "string"}, "not_ids": {"type": "array", "items": {"type": "integer"}, "maxItems": 20}}, ["what"]),
        (EXPLORE, {}, []), (START, {}, []), (STOP, {}, [])]]
FORM = {"type": "object", "additionalProperties": False, "required": ["kind", "thought", "calls", "say"], "properties": {
    "kind": {"type": "string", "enum": ["command", "question", "talk"]},
    "thought": {"type": "string", "maxLength": 200},     # without an end it sometimes counts through all ids
    "calls": {"type": "array", "maxItems": 6, "items": {"anyOf": _CALLS}},
    "say": {"type": "string", "maxLength": 400}}}

SYSTEM = """You are the mind of a walking robot in a home. It can only walk and look; it has no arms. You choose which tools it uses, and you answer questions about what it has seen.

With each message you get the scene graph as it is now, one line per object:
id | name | detector's guess | where it is | distance from the robot | size | near
Names come from a small captioning model and can be a little wrong; the detector's guess helps. Go by meaning, not by the exact word: a sofa may be called couch, a lamp "ceiling light" or "lampshade". The robot is still exploring: what is not in the list may exist but has not been seen.

Tools:
""" + "\n".join(f"- {n}({a}): {t}" for n, (a, t) in TOOLS.items()) + """

Answer as JSON with these fields, in this order:
kind: "question" if they ask what, where, how many, which colour, is there, have you seen; "command" if they want the robot to go, find, look for, show, explore, stop or come back; "talk" for a greeting, thanks, or something the robot cannot do.
thought: at most 25 words. For each thing the user means: id and name of the few objects of the list that are that kind of thing, and which one fits what was said about it.
calls: the tool calls, in order. Always empty for a question or talk.
say: one or two short sentences to the user, with names and not ids.

Rules for a command:
- Object of that kind in the list: go_to with its id. Take the one that fits what was said (colour, what it is on or near); several fit: the nearest.
- No object of that kind in the list: search. Never go to another kind of thing instead.
- Several things one after the other: one call for each, in the order the user said. If the user says "if" or "or else", call only what comes before it, and search for it if it is not in the list: not seen yet does not mean that there is none. You are asked again when that has ended.
- Stop, wait, never mind, stay: stop, even if the robot is standing still.
- explore and go_to_start only if the user asks for that.
Rules for a question: answer from the list alone. If something is not in the list, say that you have not seen it.

Examples (with other objects):
"take me to the fridge", list has 7 | white refrigerator: {"kind": "command", "thought": "fridge: 7 white refrigerator", "calls": [{"tool": "go_to", "object_id": 7, "name": "white refrigerator"}], "say": "I am going to the white refrigerator."}
"find an umbrella", none in the list: {"kind": "command", "thought": "umbrella: none in the list, search", "calls": [{"tool": "search", "what": "umbrella"}], "say": "I will look for an umbrella."}
"go to the oven and after that to the clock", list has 3 | black oven and 9 | round clock: {"kind": "command", "thought": "oven: 3 black oven; clock: 9 round clock", "calls": [{"tool": "go_to", "object_id": 3, "name": "black oven"}, {"tool": "go_to", "object_id": 9, "name": "round clock"}], "say": "I am going to the oven, then to the clock."}
"where is the fridge?", list has 7 | white refrigerator | fridge | on floor | 2.0 m: {"kind": "question", "thought": "fridge: 7 white refrigerator, on floor", "calls": [], "say": "The white refrigerator is on the floor, 2 metres from me."}
"is there an umbrella?", none in the list: {"kind": "question", "thought": "umbrella: none in the list", "calls": [], "say": "I have not seen an umbrella yet."}
"can you wash the dishes?": {"kind": "talk", "thought": "it has no arms", "calls": [], "say": "I cannot do that, I can only walk and look."}"""

MATCH = """A robot looks for something in a home. You get the objects that it has seen, one per line:
id | name | detector's guess | where it is
Names come from a small captioning model and can be a little wrong; the detector's guess helps. Say which of them are the thing that is looked for. Mostly none is.
- The same kind of thing under another word counts: a couch is a sofa, a lampshade is a lamp.
- Another kind of thing does not count, even if it is similar, belongs to it, or is near it.
- If a colour, a material or a place is asked for, it has to fit.
Answer as JSON: thought (at most 20 words: what kind of thing it is, and which names in the list are that kind), then found: id and name of each, or an empty list.

Example list:
3 | black oven | stove | on floor
5 | round clock | clock | mounted on wall
8 | white refrigerator | appliance | on floor
Looking for "fridge": {"thought": "a cold cupboard for food; white refrigerator is one", "found": [{"id": 8, "name": "white refrigerator"}]}
Looking for "umbrella": {"thought": "keeps rain off; none of the names is one", "found": []}
Looking for "red clock": {"thought": "a clock that is red; round clock is not said to be red, but may be", "found": [{"id": 5, "name": "round clock"}]}"""

FOUND = {"type": "object", "additionalProperties": False, "required": ["thought", "found"], "properties": {
    "thought": {"type": "string"},
    "found": {"type": "array", "maxItems": 20, "items": {
        "type": "object", "additionalProperties": False, "required": ["id", "name"],
        "properties": {"id": {"type": "integer"}, "name": {"type": "string"}}}}}}


KINDS = """A robot looks for something in a home. Another model gives every object that it sees a name of two or three words, such as "white ceramic mug". Under which names could the wanted thing appear? Answer as JSON:
names: 3 to 12 nouns, singular, without colours: the usual word first, then other words for the same thing and its common sorts. No parts of it, nothing that only belongs to it or is similar. If the user names a purpose and not a thing, the things that serve it.
detail: what else was asked for (colour, material, size, place), or "".

"fridge": {"names": ["refrigerator", "fridge", "freezer", "mini fridge"], "detail": ""}
"a red mug on the table": {"names": ["mug", "cup", "coffee cup", "teacup", "tumbler"], "detail": "red, on the table"}
"something to write with": {"names": ["pen", "pencil", "marker", "crayon", "ballpoint"], "detail": ""}"""
KINDS_FORM = {"type": "object", "additionalProperties": False, "required": ["names", "detail"], "properties": {
    "names": {"type": "array", "minItems": 1, "maxItems": 12, "items": {"type": "string", "maxLength": 30}},
    "detail": {"type": "string", "maxLength": 60}}}


VAGUE = {"box", "container", "set", "display", "holder", "unit", "item", "object", "ornament", "decoration", "piece", "receiver"}


def head(name: str) -> list[str]:
    """The words of the thing itself, at the end: 'beige door with handle' -> [beige, door]. Singular, more or less."""
    words = re.split(r"\b(?:with|of|for|on|in|and)\b", name.lower())[0].split() or name.lower().split()
    return [w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w for w in words]


def objects(g) -> list:
    """What the robot can be sent to: confirmed objects that are there."""
    return [n for n in g.nodes.values() if n.kind == "object" and n.state == "present" and getattr(n, "sure", True)]


def place(g, n) -> str:
    e = g.support(n.id)
    if e is None:
        return "-"
    o = g.nodes[e.object]
    return f"{e.relation.replace('_', ' ')} {o.name}" + (f" [{o.id}]" if o.kind == "object" else "")


def row(g, n) -> str:
    """The part of an object's line that says what it is; it changes only when the object does."""
    return f"{n.id} | {n.name} | {n.label or '-'} | {place(g, n)}"


def describe(g, here) -> str:
    """The scene graph as text for the model, nearest objects first."""
    here = np.asarray(here, float)[:2]
    far = {n.id: float(np.linalg.norm(np.array(n.center)[:2] - here)) for n in objects(g)}
    shown = sorted(objects(g), key=lambda n: far[n.id])
    lines = []
    for n in shown[:ROWS]:
        near = [m.id for m in g.near(n.id) if m.id in far][:4]
        lines.append(f"{row(g, n)} | {far[n.id]:.1f} m | {'x'.join(f'{x:.1f}' for x in n.size)} m | "
                     + (", ".join(map(str, near)) or "-"))
    if len(shown) > ROWS:
        lines.append(f"({len(shown) - ROWS} more, farther away: use search)")
    gone = [n for n in g.nodes.values() if n.kind == "object" and n.state == "gone"]
    return "\n".join(["Objects:"] + (lines or ["(nothing seen yet)"])
                     + (["Seen before, not there any more: " + ", ".join(sorted({n.name for n in gone}))] if gone else []))


@dataclass
class Turn:
    say: str = ""
    calls: list = field(default_factory=list)       # (name, arguments) that were accepted, in order


class Agent:
    def __init__(self, llm: LLM):
        self.llm, self.talk, self.known = llm, [], {}

    def turn(self, text: str, g, here, doing: str, start, tried=()) -> Turn:
        """One message from the user (or about the robot) -> what is said and done. start() begins the first movement and
        gets the others, to keep for later; it returns what the robot does now, in words. tried: calls that were made
        for this command before and are not made again."""
        now = f"{describe(g, here)}\n\nThe robot is {doing}.\n\n{text}"
        messages = [{"role": "system", "content": SYSTEM}, *self.talk[-KEEP:], {"role": "user", "content": now}]
        out, asked = Turn(), parse(text).kind != FIND       # "find ..." is a command, whatever the model makes of it
        for _ in range(ROUNDS):
            m = self.llm.chat(messages, schema=FORM, most=400)
            out.calls = []
            try:
                d = json.loads(m["content"])
                out.say = d["say"].strip()
                calls = [(c.pop("tool"), c) for c in d["calls"]] if d["kind"] == "command" else []
            except (ValueError, KeyError, TypeError, AttributeError):
                why = ["the answer was cut off; keep it short"]
            else:
                if re.search(r"\b(if|else|otherwise|unless)\b", text.lower()):
                    calls = calls[:1]                   # what comes next depends on how this one ends
                elif calls and re.search(r"\bcome back\b|\breturn to (?:me|the start|where)", text.lower()) and \
                        START not in [c[0] for c in calls]:
                    calls.append((START, {}))           # it says so, and forgets the call
                why = [self.check(g, *c) for c in calls]
                for _, args in calls:
                    args.pop("name", None)
                why += ["this has been done already" for c in calls if c in tried]
                out.calls = [c for i, c in enumerate(calls) if c not in calls[:i]]
                if not calls and re.search(r"\bI(?:'m| am| will|'ll)(?: now)? (?:go|com|walk|look for|search|return|head)", out.say):
                    why = ["you say that you go, but there is no call for it; make the call, or do not say it"]
                if not calls and not asked:
                    asked, why = True, ["the user wants the robot to go there: call go_to, or search if there is no such object in the list"]
            why = [w for w in why if w]
            if not why:
                break
            messages += [m, {"role": "user", "content": "Refused: " + "; ".join(why) + ". Answer again."}]
        else:
            out = Turn("I did not understand that.")
        did = "; ".join(start(name, args) for name, args in out.calls)
        self.note(text, " ".join(x for x in (out.say, f"({did})" if did else "") if x) or "(nothing)")
        out.say = out.say or did
        return out

    def note(self, user: str, robot: str) -> None:
        self.talk += [{"role": "user", "content": user}, {"role": "assistant", "content": robot}]

    @staticmethod
    def check(g, name: str, args: dict) -> str | None:
        """What is wrong with a call, or None."""
        if name == GO_TO:
            ids = {n.id for n in objects(g)}
            if not isinstance(args.get("object_id"), int) or args["object_id"] not in ids:
                return f"there is no object {args.get('object_id')} in the list; use an id from the list, or search"
            name = g.nodes[args["object_id"]].name
            if args.get("name", name).strip().lower() != name.lower():      # a slip of the id would send it anywhere
                return f"{args['object_id']} is {name}, not {args['name']}; look up the id of the object that is meant"
        elif name == SEARCH:
            if not isinstance(args.get("what"), str) or not args["what"].strip():
                return "say what to look for"
        elif name not in (EXPLORE, START, STOP):
            return f"there is no tool {name}"
        return None

    def kinds(self, what: str) -> tuple[list, str]:
        """(names that the thing may have, what else it has to be); asked once for each thing."""
        if what not in self.known:
            m = self.llm.chat([{"role": "system", "content": KINDS}, {"role": "user", "content": f'"{what}":'}],
                              schema=KINDS_FORM, most=200)
            try:
                d = json.loads(m["content"])
                names = [head(x) for x in d["names"]]
                asked = head(what)
                self.known[what] = [k for k in names if k[-1] not in VAGUE or k[-1] in asked] or [asked], d["detail"].strip()
            except (ValueError, KeyError, TypeError):
                self.known[what] = [head(what)], ""
        return self.known[what]

    def match(self, what: str, g, ids) -> list[int]:
        """Which of these objects are what is looked for: by the words of their names, and by the model if more was asked for."""
        names, detail = self.kinds(what)
        ids = [i for i in ids if i in g.nodes and any(head(g.nodes[i].name)[-len(k):] == k for k in names)]
        if not ids or not detail:
            return ids
        rows = "\n".join(row(g, g.nodes[i]) for i in ids)
        m = self.llm.chat([{"role": "system", "content": MATCH},
                           {"role": "user", "content": f'List:\n{rows}\nLooking for "{what}":'}], schema=FOUND, most=400)
        try:
            found = [(x["id"], x["name"]) for x in json.loads(m["content"])["found"]]
        except (ValueError, KeyError, TypeError):
            return []
        return [i for i, name in dict.fromkeys(found) if i in ids and name.lower() == g.nodes[i].name.lower()]
