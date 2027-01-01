"""The whole pipeline on a robot's camera, while the robot walks: tracking, walls, map, names, relations and the pilot.

    with Session("127.0.0.1:5601", "configs/realtime.yaml", background_device="cuda:1", llm="qwen3:8b") as s:
        s.do("find the red mug")            # starts it and returns; a new command replaces the old one
        s.busy, s.status                    # {"command", "state", "text", "pose", ...}
        s.graph()                           # the scene graph as it is now
        s.save("outputs/live")

Processes: perception, walls + map, names + relations, the pilot (driving); tracking is a thread of this one. The pilot gets
its maps straight from the map process, so the robot is driven well also when tracking is late.

With a language model (llm, agent.py) a command is free text, may have several steps, and is matched by meaning; without one
commands.py knows fixed sentences. A plain "stop" never waits for the model.
"""
from __future__ import annotations

import threading
import time
from collections import deque
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml

from . import agent as A
from .commands import EXPLORE, FIND, STOP, answer, matching, parse
from .llm import LLM, LLMError
from .pilot import PilotProcess

CONFIRMED = 1                                   # sgn.tracking.memory
WAIT_NAMES_S = 6.0                              # after exploring: names still on their way
LOST = ("fell over", "lost the robot")          # sgn.live.pilot
STEPS = 8                                       # movements that one command may lead to
ENDED = ("idle", "arrived", "failed", "not found", "done", "stopped")
AFTER = """[The robot reports, this is not from the user.] The user had asked: "{asked}"
Done for it so far: {done}.
Is a part of what the user asked for still to be done? Then answer with kind "command" and the call for that part. An "if" of the user counts now: the robot knows how it went.
If everything was tried: kind "talk", no calls, and say in one sentence how it ended (say so if it failed), with what the user wanted to know.
Example: asked "find a ladder, or else go to the oven", the search ended with: not found, list has 3 | black oven: {{"kind": "command", "thought": "no ladder, so the oven: 3", "calls": [{{"tool": "go_to", "object_id": 3, "name": "black oven"}}], "say": "There is no ladder, so I am going to the oven."}}"""


class Session:
    def __init__(self, address: str, config: str = "configs/realtime.yaml", background_device: str | None = None,
                 navigation: str = "configs/navigation.yaml", drive: bool = True, device: str = "cuda",
                 llm: str | None = None, llm_url: str = "http://127.0.0.1:11500",
                 record: str | None = None):
        from ..mapping import SceneMapper, load_config as load_mapping
        from ..mapping.room_process import RoomProcess
        from ..naming.config import load_config as load_naming
        from ..navigation import load_config as load_navigation
        from ..perception.config import load_config as load_perception
        from ..perception.worker import records
        from ..relations.stage import load_config as load_relations
        from ..scene_graph import SceneGraphStage, load_config as load_graph
        from ..scene_graph.background import Background
        from ..structure import Structure, load_config as load_structure
        from ..tracking import load_config as load_tracking, prepare, suit_masks
        from ..tracking.tracker import Tracker
        self.agent = A.Agent(LLM(llm, llm_url)) if llm else None
        if llm:                                                     # load it now, not at the first command
            LLM(llm, llm_url, timeout_s=180).chat([{"role": "user", "content": "hi"}], most=1)
        cfg = yaml.safe_load(open(config))
        tcfg, pcfg = load_tracking(cfg["tracking_config"], device=device), load_perception(cfg["perception_config"])
        if cfg.get("segmentation"):
            pcfg.segmentation.backend = cfg["segmentation"]
            pcfg.segmentation.params = dict(yaml.safe_load(open(cfg["perception_config"]))["segmentation"]
                                            .get(cfg["segmentation"]) or {})
        suit_masks(tcfg, pcfg.segmentation.backend)
        self.address, self.tracker = address, Tracker(tcfg)
        self.structure = Structure(load_structure(cfg["structure_config"]), (0, 0, 1))
        self.mapping = SceneMapper(load_mapping(cfg["mapping_config"]), self.structure)
        self.stage = SceneGraphStage(load_graph(cfg["scene_graph_config"]))
        bg = {**cfg["background"], **({"device": background_device} if background_device else {})}
        self.bg = Background(load_naming(cfg["naming_config"], device=device),
                             load_relations(cfg["relations_config"], device=device), dino=pcfg.features.dino, **bg)
        self.pilot = PilotProcess(address, load_navigation(navigation)) if drive else None
        self.room = RoomProcess(self.structure, self.mapping, self.bg.surfaces, self.pilot.maps if drive else None)
        self.frames = records(SimpleNamespace(name=f"live:{address}"), 1, pcfg, device, "process", None,
                              partial(prepare, cfg=tcfg))
        self.recorder = None
        if record:
            from ..data.record import Recorder
            self.recorder = Recorder(record)
        self.lock, self.closing, self.error = threading.Lock(), threading.Event(), None     # lock: the tracker's memory
        self.done, self.delay = deque(maxlen=100_000), deque(maxlen=100_000)
        self.command, self.find, self.goal = "", None, None         # words looked for; the pilot's goal for them
        self.state, self.text, self.events = "idle", "", []
        self.task, self.talking = threading.Lock(), threading.Lock()        # talking is taken first, then task
        self.gen, self.chain = 0, False                             # counts movements; True between two of one command
        self.asked, self.plan, self.did = "", [], []                # the command, its next steps, those done
        self.only, self.skip, self.judged, self.hits = None, set(), {}, set()       # for the search under way
        self.home = self.pilot.status["pose"][:3] if drive else [0.0, 0.0, 0.0]
        self.t0 = time.monotonic()
        self.threads = [threading.Thread(target=self._guard, args=(f,), daemon=True) for f in (self._track, self._follow)]
        for t in self.threads:
            t.start()

    def _guard(self, work) -> None:
        try:
            work()
        except BaseException as e:
            import traceback
            self.error = self.error or f"{e!r}\n{traceback.format_exc()}"
            if self.pilot is not None:
                try:
                    self.pilot.stop()
                except OSError:
                    pass
            self._say("failed", f"{e!r}")

    # ------------------------------------------------------------------------------------------------ tracking
    def _track(self) -> None:
        def frames_in():
            for r in self.frames:
                if self.recorder is not None:
                    self.recorder.add(r.record.rgb, r.record.depth, r.record.frame.c2w, r.record.frame.K,
                                      time.monotonic() - self.t0)
                self.room.frame(r.record)
                yield r
        for r in frames_in():
            rec = r.record
            with self.lock:
                ids, mem = self.tracker.step(rec.frame, rec.detections), self.tracker.mem
                self.room.tracks(ids, mem, self.bg.step(rec, ids, mem, r.labels))
                self.stage.step(rec.frame.index, mem)
            now = time.perf_counter()
            self.done.append(now)
            self.delay.append(now - r.start)
            if self.closing.is_set():
                return

    def graph(self, log: bool = False):
        with self.lock:
            mem = self.tracker.mem
            names = {t: v["name"] for t, v in self.bg.names.items() if v["name"]}
            labels = {t: c.most_common(1)[0][0] for t, c in self.bg.votes.items() if c}
            g = self.stage.graph(mem, self.bg.relations, names, labels, log=log)
            heard = {t: list(v) for t, v in self.bg.heard.items()}
            sure = {n.tid for n in mem.nodes if n.state == CONFIRMED}
        for n in g.nodes.values():
            n.heard = heard.get(n.id, [])
            n.sure = n.kind == "structure" or n.id in sure
            n.named = n.id in names
        return g

    # ------------------------------------------------------------------------------------------------ commands
    def do(self, text: str) -> str:
        """A command or a question in words -> what to tell the user."""
        self._event("asked", text)
        c = parse(text)
        if self.agent is not None:
            if c.kind == STOP and self.pilot is not None:
                with self.task:
                    self._begin(A.STOP, {})
                    self.plan = []
                if len(text.split()) <= 3:
                    self.agent.note(text, "(stopped)")
                    return "Stopping."
            try:
                return self._turn(text)
            except LLMError as e:
                self._event("no language model", f"{e}; fixed sentences only")
        if c.kind not in (FIND, EXPLORE, STOP):
            return answer(c, self.graph(), self._here())
        if self.pilot is None:
            return "The robot is not driven in this session."
        with self.task:
            self.command, self.asked, self.plan, self.did = text, text, [], []
            return self._begin({FIND: A.SEARCH, EXPLORE: A.EXPLORE, STOP: A.STOP}[c.kind], {"what": c.what})

    def _turn(self, text: str, gen: int | None = None) -> str:
        """Asks the model and starts what it wants. gen: this is about the end of movement gen, not from the user."""
        with self.talking:
            g, first = self.graph(), [True]

            def start(name, args):
                if self.pilot is None:
                    return "the robot is not driven in this session"
                with self.task:
                    if gen is not None and gen != self.gen:
                        return "dropped, there is a new command"
                    if not first[0]:
                        self.plan.append((name, args))
                        return "then " + self._words(name, args, g)
                    first[0] = False
                    if gen is None:
                        self.command, self.asked, self.did = text, text, []
                    self.plan = []
                    return self._begin(name, args, g)
            tried = [(n, a) for n, a, _ in self.did] if gen is not None else []
            return self.agent.turn(text, g, self._here(), self._doing(), start, tried).say

    def _doing(self) -> str:
        if self.state in ENDED or self.chain:
            return "standing still"
        return f"{self.state} {self.text}".strip() + f', for the command "{self.asked}"' + "".join(
            f", then {n} {a}" for n, a in self.plan)

    @staticmethod
    def _words(name, args, g=None) -> str:
        if name == A.GO_TO:
            return f"going to the {g.nodes[args['object_id']].name}" if g and args["object_id"] in g.nodes else "going there"
        return {A.SEARCH: f"looking for {args.get('what')}", A.EXPLORE: "exploring", A.START: "going back to the start",
                A.STOP: "stopping"}[name]

    def _begin(self, name: str, args: dict, g=None) -> str:
        """Starts a movement; self.task is held."""
        self.gen += 1
        self.now, self.chain = (name, args), False
        self.find, self.goal, self.only, self.skip, self.judged, self.hits = None, None, None, set(), {}, set()
        if name == A.STOP:
            self.pilot.stop()
            self._say("idle", "stopped")
        elif name == A.EXPLORE:
            self.goal = (self.pilot.explore(), None)
            self._say("exploring", "")
        elif name == A.START:
            self.goal = (self.pilot.go(point=self.home), None)
            self._say("going", "back to the start")
        elif name == A.GO_TO:
            self.only, self.find = args["object_id"], g.nodes[args["object_id"]].name
            self._say("going", f"to {self.find} [{self.only}]")
        else:
            self.find, self.skip = args["what"], set(args.get("not_ids") or [])
            self._say("searching", self.find)
        t = self._words(name, args, g)
        return t[0].upper() + t[1:] + "."

    def _finish(self, state: str, text: str, gen: int) -> None:
        """Movement gen has ended: the next step of the command, or ask the model what is left of it."""
        with self.task:
            if gen != self.gen:
                return
            self.chain = self.agent is not None
            self._say(state, text)
            if not self.chain:
                return
            self.did.append((*self.now, f"{state}: {text}"))
        try:
            if len(self.did) >= STEPS:
                self._event("says", "I stop here, this takes too many steps.")
                return
            if self.plan and self.pilot.status.get("state") not in LOST:     # a step that failed does not hold up the others
                if state not in ("arrived", "done"):
                    self._event("says", f"That did not work: {text}.")
                g = self.graph()
                name, args = self.plan[0]
                if name == A.GO_TO:                     # it may have been joined with another object since
                    args = {"object_id": int(self.tracker.mem.resolve(args["object_id"]))}
                if A.Agent.check(g, name, args) is None:
                    with self.task:
                        if gen == self.gen:
                            self.plan.pop(0)
                            self._begin(name, args, g)
                    return
            done = "; ".join(f"{self._words(n, a)} ended with: {r}" for n, a, r in self.did)
            said = self._turn(AFTER.format(asked=self.asked, done=done), gen)
            if not said.lower().startswith("dropped"):
                self._event("says", said)
        except LLMError as e:
            self._event("no language model", str(e))
        finally:
            if gen == self.gen:
                self.chain = False

    @property
    def busy(self) -> bool:
        return self.chain or self.state not in ENDED

    def _event(self, state: str, text: str) -> None:
        self.events.append((round(time.monotonic() - self.t0, 1), state, text))

    def _say(self, state: str, text: str) -> None:
        if (state, text) != (self.state, self.text):
            self.state, self.text = state, text
            self._event(state, text)

    def _named(self, n) -> bool:
        return set(self.find.split()) <= set(f"{n.name} {n.label}".lower().split())

    def _here(self) -> np.ndarray:
        return np.array(self.status["pose"][:3]) if self.pilot is not None else np.zeros(3)

    @property
    def status(self) -> dict:
        p = self.pilot.status if self.pilot is not None else {}
        return {**p, "pilot": p.get("state"), "pilot_text": p.get("text"), "command": self.command, "state": self.state, "text": self.text,
                "frames": len(self.done), "tracks": len(self.tracker.mem.nodes)}

    def _fitting(self, g, gen: int, find: str) -> list:
        """The objects that are what is looked for, nearest first."""
        here = self._here()
        if self.only is not None:                               # one object was named; if it is lost, one like it will do
            now = int(self.tracker.mem.resolve(self.only))
            if now in g.nodes and g.nodes[now].state == "present":
                return [g.nodes[now]]
            with self.task:
                if gen == self.gen:
                    self.only = None
                    self._say("searching", find)
        there = [n for n in A.objects(g) if n.id not in self.skip]
        if self.agent is None:
            return [n for n in matching(g, find, here) if n.id not in self.skip]
        with self.task:
            target = None if self.goal is None else self.goal[1]
        rows = {n.id: A.row(g, n) for n in there if n.named}
        new = [i for i, r in rows.items() if self.judged.get(i) != r][:A.JUDGE] if target is None else []
        if new:
            try:
                yes = self.agent.match(find, g, new)
            except LLMError:
                yes = [n.id for n in matching(g, find, here)]
            with self.task:
                if gen != self.gen:
                    return []
                self.judged.update({i: rows[i] for i in new})
                self.hits = (self.hits - set(new)) | (set(yes) & set(new))
        hits = {int(self.tracker.mem.resolve(i)) for i in self.hits}
        self.waiting = len([i for i, r in rows.items() if self.judged.get(i) != r]) > 0
        return sorted((n for i, n in g.nodes.items() if i in hits and n.state == "present"), key=lambda n: float(np.linalg.norm(np.array(n.center) - here)))

    def _follow(self) -> None:
        """Turns what is looked for into goals for the pilot, as names come in, and sees when a movement has ended."""
        waited = None
        while not self.closing.wait(0.5):
            if self.pilot is None:
                return
            st, end = self.pilot.status, None
            with self.task:
                gen, find = self.gen, self.find
                if self.goal is None and self.find is None:
                    waited = None
                    continue
                ended = self.goal is not None and st.get("asked") == self.goal[0] and st["goal"] is None
                if self.find is None:                           # exploring, or going back
                    if not ended:
                        continue
                    self.goal, end = None, (st["state"], st["text"] or self.text)
            if end:
                self._finish(*end, gen)
                continue
            g = self.graph()
            self.waiting = False
            hit = self._fitting(g, gen, find)
            with self.task:
                if gen != self.gen or self.find is None:
                    continue
                target = None if self.goal is None else self.goal[1]
                if target is not None:
                    now = int(self.tracker.mem.resolve(target))
                    if now not in {n.id for n in hit}:          # it is gone
                        self._say("searching", f"{self.find}: [{target}] is gone")
                        self.goal = target = None
                        ended = False
                    elif now != target:
                        self.goal = target = None
                        hit = [n for n in hit if n.id == now]
                        ended = False
                    elif ended:
                        n = next(n for n in hit if n.id == now)
                        end = ("arrived" if st["state"] == "arrived" else "failed",
                               f"{n.name} [{n.id}]" + ("" if self.agent or self._named(n) else f", which I took for {self.find} before")
                               + f", {g.where(n.id)}" + (f": {st['text']}" if st["text"] else ""))
                        self.find = self.goal = None
                if end is None and target is None and hit:
                    n, waited = hit[0], None
                    self.goal = (self.pilot.go(track=n.id), n.id)
                    self._say("going", f"to {n.name} [{n.id}]")
                elif end is None and target is None and self.goal is None:
                    self.goal = (self.pilot.explore(), None)
                    self._say("searching", self.find)
                elif end is None and target is None and ended:  # explored all there is
                    waited = waited or time.monotonic()
                    if st["state"] != "done" or time.monotonic() - waited > WAIT_NAMES_S and not self.waiting:
                        end = ("not found", f"{self.find}: {st['text']}")
                        self.find = self.goal = waited = None
            if end:
                self._finish(*end, gen)

    # ------------------------------------------------------------------------------------------------ the end
    def close(self) -> None:
        if self.closing.is_set():
            return
        self.closing.set()
        self.walk = None
        if self.pilot is not None:
            try:
                self.pilot.stop()
                self.walk = self.pilot.close()
            except (RuntimeError, OSError) as e:
                self.error = self.error or repr(e)
        for t in self.threads:
            t.join(15)
        self.frames.close()
        if self.recorder is not None:
            self.recorder.close()
        if self.error is None:
            self.structure, self.mapping = self.room.finish()
            self.bg.finish(self.tracker.mem, self.structure)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def timing(self) -> dict:
        d, w = np.array(self.done)[10:], np.array(self.delay)[10:]
        if len(d) < 10:
            return {"frames": len(self.done)}
        return {"frames": len(self.done), "fps": round(float((len(d) - 1) / (d[-1] - d[0])), 2),
                "delay_ms_median": round(1000 * float(np.median(w))), "delay_ms_p90": round(1000 * float(np.percentile(w, 90)))}

    def save(self, out) -> dict:
        """After close(): the files main.py writes, and live.json (commands, what happened, the walk)."""
        from ..scene_graph.draw import draw
        from ..utils.io import save_json
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        summary = {**self.timing(), **self.bg.timing(), **self.mapping.save(out), **self.structure.save(out)}
        if self.agent is not None and self.agent.llm.seconds:
            t = self.agent.llm.seconds
            summary.update(llm=self.agent.llm.model, llm_calls=len(t), llm_s_median=round(float(np.median(t)), 2), llm_s_max=round(max(t), 2))
        g = self.graph(log=True)
        g.save(out / "scene_graph.json")
        (out / "scene_graph.txt").write_text(g.text() + "\n")
        draw(g, out / "room_map.npz").save(out / "scene_graph.png")
        save_json(out / "names.json", {"names": {str(t): v for t, v in self.bg.names.items()}, **self.bg.timing()})
        summary.update(graph_nodes=len(g.nodes), graph_edges=len(g.edges))
        if self.walk is not None:
            t = self.walk["track"]
            if len(t):
                summary.update(walked_m=round(float(np.linalg.norm(np.diff(t[:, 1:3], axis=0), axis=1).sum()), 2),
                               robot_seconds=round(float(t[-1, 0] - t[0, 0]), 1), plans=self.walk["plans"],
                               tilt_deg_max=round(float(t[:, 5].max()), 1), base_height_m_min=round(float(t[:, 4].min()), 3))
        save_json(out / "live.json", {"events": self.events, "pilot": [] if self.walk is None else self.walk["log"],
                                      "walked": [] if self.walk is None else self.walk["track"][::5].round(3).tolist()})
        save_json(out / "summary.json", summary)
        return summary
