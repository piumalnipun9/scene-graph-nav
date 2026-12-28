"""Commands through a language model: a scripted model and a pilot that only notes its goals.  python -m tests.unit.test_agent"""
from __future__ import annotations

import json
import threading
import time
from types import SimpleNamespace

from sgn.live import agent as A
from sgn.live.llm import LLMError
from sgn.live.session import Session
from sgn.scene_graph.graph import Edge, Node, SceneGraph


def graph(*extra):
    rows = [(1, "white vase", "vase", (1, 0, 0)), (2, "wooden table", "table", (3, 0, 0)), (3, "gray couch", "sofa", (5, 0, 0)), *extra]
    g = SceneGraph({i: Node(i, n, c, center=list(p), size=[.5, .5, .5]) for i, n, c, p in rows}, [Edge(1, "on", 2)])
    for n in g.nodes.values():
        n.named = n.sure = True
    return g


def call(*calls, say=""):
    return {"role": "assistant", "content": json.dumps({"kind": "command", "thought": "", "calls": [{"tool": n, **a} for n, a in calls],
                                                        "say": say})}


class Model:
    """Gives the prepared answers in turn; objects are matched by one word."""
    def __init__(self, *answers, word="", wait=0.0):
        self.answers, self.word, self.wait, self.seen, self.model, self.seconds = list(answers), word, wait, [], "made up", []

    def chat(self, messages, schema=None, most=0):
        self.seen.append(messages)
        time.sleep(self.wait)
        if schema is A.KINDS_FORM:
            return {"content": json.dumps({"names": [self.word or "nothing"], "detail": ""})}
        a = self.answers.pop(0)
        if isinstance(a, Exception):
            raise a
        return a if isinstance(a, dict) else {"role": "assistant", "content": json.dumps(
            {"kind": "question", "thought": "", "calls": [], "say": a})}


class FakePilot:
    def __init__(self):
        self.goals, self.stops, self.s = [], 0, {"asked": 0, "goal": None, "state": "idle", "text": "", "pose": (0, 0, 0, 0)}

    status = property(lambda self: dict(self.s))

    def _ask(self, *goal):
        self.goals.append(goal)
        self.s.update(asked=len(self.goals), goal=len(self.goals), state="walking")
        return len(self.goals)

    def go(self, track=None, point=None):
        return self._ask("go", track if point is None else "start")

    def explore(self):
        return self._ask("explore")

    def stop(self):
        self.stops += 1
        self.s.update(goal=None, state="idle")

    def end(self, state="arrived", text=""):
        self.s.update(goal=None, state=state, text=text)


def session(model, g):
    s = object.__new__(Session)
    s.agent, s.pilot, s.g = A.Agent(model), FakePilot(), g
    s.graph = lambda log=False: s.g
    s.tracker = SimpleNamespace(mem=SimpleNamespace(resolve=lambda i: i, nodes=[]))
    s.task, s.talking, s.closing, s.t0, s.done = threading.Lock(), threading.Lock(), threading.Event(), time.monotonic(), []
    s.gen, s.chain, s.asked, s.plan, s.did, s.command, s.find, s.goal = 0, False, "", [], [], "", None, None
    s.only, s.skip, s.judged, s.hits, s.home, s.state, s.text, s.events = None, set(), {}, set(), [0, 0, 0], "idle", "", []
    s.error = None
    threading.Thread(target=s._guard, args=(s._follow,), daemon=True).start()
    return s


def until(f, s, most=6.0):
    t = time.monotonic()
    while not f():
        assert s.error is None, s.error
        assert time.monotonic() - t < most, (s.events, s.pilot.goals)
        time.sleep(0.02)


def test_graph_as_text():
    g = graph((4, "red mug", "cup", (1, 1, 1)))
    g.nodes[4].state = "gone"
    t = A.describe(g, [4.9, 0, 0])
    rows = t.split("\n")
    assert rows[1].startswith("3 | gray couch | sofa | - | 0.1 m"), t
    assert "1 | white vase | vase | on wooden table [2]" in t and "not there any more: red mug" in t, t


def test_names_are_compared_by_the_thing_itself():
    g = graph((4, "beige door with handle", "", (1, 1, 1)), (5, "metallic door handle", "", (1, 1, 1)), (6, "dark brown books", "", (1, 1, 1)))
    assert A.Agent(Model(word="door")).match("door", g, list(g.nodes)) == [4]
    assert A.Agent(Model(word="book")).match("book", g, list(g.nodes)) == [6]


def test_wrong_calls_are_refused():
    m = Model(call(("go_to", {"object_id": 77})), call(("fly", {})), call(("go_to", {"object_id": 3})))
    began = []
    t = A.Agent(m).turn("go to the sofa", graph(), [0, 0, 0], "standing still", lambda *c: began.append(c) or "going")
    assert t.calls == began == [("go_to", {"object_id": 3})] and len(m.seen) == 3
    m = Model(call(("go_to", {"object_id": 1, "name": "gray couch"})), call(("go_to", {"object_id": 3, "name": "gray couch"})))
    assert A.Agent(m).turn("go to the sofa", graph(), [0, 0, 0], "standing still", lambda *c: "").calls == [("go_to", {"object_id": 3})]
    m = Model(*[call(("go_to", {"object_id": 77}))] * 3)
    t = A.Agent(m).turn("go", graph(), [0, 0, 0], "standing still", lambda *c: began.append(c) or "")
    assert not t.calls and len(began) == 1 and t.say, t


def test_what_was_done_is_not_done_again():
    again = call(("go_to", {"object_id": 3, "name": "gray couch"}))
    t = A.Agent(Model(again, "I was at the couch.")).turn("report", graph(), [0, 0, 0], "standing still", lambda *c: "", [("go_to", {"object_id": 3})])
    assert not t.calls and t.say == "I was at the couch.", t


def test_two_steps_and_a_question_on_the_way():
    m = Model(call(("go_to", {"object_id": 1}), ("go_to_start", {})), "The couch is there.", "I went to the vase and came back.")
    s = session(m, graph())
    s.do("go to the vase and come back")
    assert s.busy
    until(lambda: s.pilot.goals == [("go", 1)], s)
    assert s.do("do you see a couch?") == "The couch is there."
    assert "for the command" in m.seen[1][-1]["content"] and s.pilot.goals == [("go", 1)] and s.busy
    s.pilot.end()
    until(lambda: s.pilot.goals == [("go", 1), ("go", "start")], s)
    s.pilot.end()
    until(lambda: not s.busy, s)
    assert s.events[-1][1:] == ("says", "I went to the vase and came back."), s.events
    s.closing.set()


def test_search_until_it_turns_up():
    s = session(Model(call(("search", {"what": "mug"})), "Here it is.", word="mug"), graph())
    s.do("find my cup")
    until(lambda: s.pilot.goals == [("explore",)], s)
    s.g = graph((9, "red mug", "cup", (6, 1, 1)))
    until(lambda: s.pilot.goals[-1] == ("go", 9), s)
    s.pilot.end()
    until(lambda: not s.busy, s)
    assert s.state == "arrived"
    s.closing.set()


def test_not_found_is_told_and_not_tried_for_ever():
    from sgn.live import session as S
    S.WAIT_NAMES_S, old = 0.5, S.WAIT_NAMES_S
    again = call(("search", {"what": "piano"}))
    s = session(Model(again, again, "There is no piano here."), graph())
    s.do("find the piano")
    until(lambda: s.pilot.goals == [("explore",)], s)
    s.pilot.end("done", "nothing left to explore")
    until(lambda: not s.busy, s)
    assert s.state == "not found" and s.pilot.goals == [("explore",)] and s.events[-1][2] == "There is no piano here.", s.events
    s.closing.set()
    S.WAIT_NAMES_S = old


def test_a_step_that_fails_does_not_hold_up_the_rest():
    from sgn.live import session as S
    S.WAIT_NAMES_S, old = 0.3, S.WAIT_NAMES_S
    s = session(Model(call(("search", {"what": "phone"}), ("go_to_start", {})), "No phone, but I am back."), graph())
    s.do("look for a phone and come back")
    until(lambda: s.pilot.goals == [("explore",)], s)
    s.pilot.end("done", "nothing left to explore")
    until(lambda: s.pilot.goals[-1] == ("go", "start"), s)
    s.pilot.end()
    until(lambda: not s.busy, s)
    assert "not found" in s.agent.llm.seen[-1][-1]["content"]
    s.closing.set()
    S.WAIT_NAMES_S = old


def test_find_is_a_command():
    m = Model("I have not seen a mug.", call(("search", {"what": "mug"})))
    assert A.Agent(m).turn("find the mug", graph(), [0, 0, 0], "standing still", lambda *c: "").calls == [("search", {"what": "mug"})]
    m = Model("There is none.", "I can not.")
    assert not A.Agent(m).turn("find the mug", graph(), [0, 0, 0], "standing still", lambda *c: "").calls


def test_what_depends_on_an_if_waits_and_coming_back_is_not_forgotten():
    two = call(("search", {"what": "mug"}), ("go_to", {"object_id": 3}))
    turn = lambda m, text: A.Agent(m).turn(text, graph(), [0, 0, 0], "standing still", lambda *c: "").calls
    assert turn(Model(two), "find a mug, or else go to the couch") == [("search", {"what": "mug"})]
    one = call(("search", {"what": "mug"}))
    assert turn(Model(one), "look for a mug and come back to me") == [("search", {"what": "mug"}), ("go_to_start", {})]


def test_stop_does_not_wait_for_the_model():
    m = Model(call(("explore", {})), wait=1.0)
    s = session(m, graph())
    s.do("explore")
    t = time.monotonic()
    s.do("stop")
    assert time.monotonic() - t < 0.1 and s.pilot.stops == 1 and not s.busy
    s.closing.set()


def test_stop_while_it_is_looking_through_objects():
    m = Model(call(("search", {"what": "mug"})), word="mug", wait=0.4)
    s = session(m, graph())
    s.do("find a mug")
    until(lambda: len(m.seen) == 2, s)
    s.do("stop")
    time.sleep(1.2)
    assert s.error is None and not s.pilot.goals and s.state == "idle", (s.error, s.events)
    s.closing.set()


def test_a_new_command_replaces_the_plan():
    s = session(Model(call(("go_to", {"object_id": 1}), ("go_to", {"object_id": 2})), call(("go_to", {"object_id": 3})), "Done."), graph())
    s.do("vase, then table")
    until(lambda: s.pilot.goals == [("go", 1)], s)
    s.do("no, the couch")
    until(lambda: s.pilot.goals[-1] == ("go", 3), s)
    s.pilot.end()
    until(lambda: not s.busy, s)
    assert s.pilot.goals == [("go", 1), ("go", 3)]
    s.closing.set()


def test_without_the_server_fixed_sentences_still_work():
    s = session(Model(LLMError("no server"), LLMError("no server")), graph())
    s.agent.match = lambda *a: (_ for _ in ()).throw(LLMError("no server"))
    s.do("find the vase")
    until(lambda: s.pilot.goals == [("go", 1)], s)
    s.pilot.end()
    until(lambda: not s.busy, s)
    assert s.state == "arrived"
    s.closing.set()


def test_a_picture_without_colours_is_refused():
    import numpy as np
    from sgn.data.live import FLAT, LiveSequence
    s = object.__new__(LiveSequence)
    s.name, s.last, s.flat = "live", -1, 0
    depth = np.tile(np.linspace(1, 4, 64, dtype=np.float32), (64, 1))
    for value, fine in ((np.random.default_rng(0).integers(0, 255, (64, 64, 3)).astype(np.uint8), True), (np.full((64, 64, 3), 187, np.uint8), False)):
        s.robot = SimpleNamespace(frame=lambda last: SimpleNamespace(rgb=value, depth=depth, n=last + 1))
        try:
            for _ in range(FLAT[1] + 5):
                s._take()
            assert fine
        except RuntimeError:
            assert not fine


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok ", name)
