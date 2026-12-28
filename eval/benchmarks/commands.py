"""Does the language model turn commands into the right tool calls? Saved scene graphs, no robot.

  python -m eval.benchmarks.commands --model qwen3.5:4b [--set held] [--url http://127.0.0.1:11500]
"""
from __future__ import annotations

import argparse
import functools
import re
from pathlib import Path

import numpy as np
import yaml

from sgn.live.agent import JUDGE, Agent
from sgn.live.llm import LLM
from sgn.live.session import AFTER, Session
from sgn.scene_graph.graph import SceneGraph

print = functools.partial(print, flush=True)
HERE = Path(__file__).parent / "command_graphs"


def right(case: dict, say: str, calls: list) -> bool:
    if "do" not in case:
        low = say.lower().replace("cannot", "can not")
        return not calls and bool(say) and any(re.search(rf"\b{re.escape(w)}" if w.isalnum() else re.escape(w), low) for w in case["say"])
    if len(calls) != len(case["do"]):
        return False
    for (name, args), want in zip(calls, case["do"]):
        (kind, ok), = want.items()
        if name != kind or (kind == "go_to" and args["object_id"] not in ok) or \
                (kind == "search" and not any(w in args["what"].lower() for w in ok)):
            return False
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--url", default="http://127.0.0.1:11500")
    ap.add_argument("--set", nargs="+", default=["tune", "held", "match", "match_held", "after"])
    ap.add_argument("--all", action="store_true", help="show the right ones too")
    a = ap.parse_args()
    data, llm = yaml.safe_load(open(HERE / "cases.yaml")), LLM(a.model, a.url, timeout_s=120)
    llm.chat([{"role": "user", "content": "hi"}], most=1)               # loading it does not count
    for part in a.set:
        llm.seconds, good, n = [], 0, 0
        for room, x in data[part].items():
            g = SceneGraph.load(HERE / f"{room}.json")
            if part.startswith("match"):
                ids = [i for i, m in g.nodes.items() if m.kind == "object" and m.state == "present"]
                for what, ok in x.items():
                    mind = Agent(llm)
                    got = [i for k in range(0, len(ids), JUDGE) for i in mind.match(what, g, ids[k:k + JUDGE])]
                    fine = set(got) <= set(ok) and bool(got) == bool(ok)
                    n, good = n + 1, good + fine
                    if not fine or a.all:
                        print(f"  {'ok ' if fine else 'BAD'} {room}: {what} -> {[(i, g.nodes[i].name) for i in got]} {[' '.join(k) for k in mind.kinds(what)[0]]}")
                continue
            for case in x["cases"]:
                text, tried = case["text"], [(n_, v) for n_, v, _ in case.get("did", [])]
                if tried:
                    done = "; ".join(f"{Session._words(*d[:2], g)} ended with: {d[2]}" for d in case["did"])
                    text = AFTER.format(asked=text, done=done)
                t = Agent(llm).turn(text, g, [*x["at"], 0], "standing still", lambda *c: "ok", tried)
                fine = right(case, t.say, t.calls)
                n, good = n + 1, good + fine
                if not fine or a.all:
                    shown = [(c, v, g.nodes[v["object_id"]].name if c == "go_to" else "") for c, v in t.calls]
                    print(f"  {'ok ' if fine else 'BAD'} {room}: {case['text']} -> {shown} {t.say[:160]!r}")
        s = np.array(llm.seconds)
        print(f"{a.model} {part}: {good}/{n} right; {np.median(s):.2f} s median, {s.max():.2f} s longest")


if __name__ == "__main__":
    main()
