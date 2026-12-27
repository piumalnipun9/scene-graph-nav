"""The whole pipeline on a robot's camera, while the robot walks: tracking, walls, map, names, relations and the pilot.

    with Session("127.0.0.1:5601", "configs/realtime.yaml", background_device="cuda:1") as s:
        s.do("find the red mug")            # starts it and returns; a new command replaces the old one
        s.status                            # {"command", "state", "text", "pose", ...}
        s.graph()                           # the scene graph as it is now
        s.save("outputs/live")

Processes: perception, walls + map, names + relations, the pilot (driving); tracking is a thread of this one. The pilot gets
its maps straight from the map process, so the robot is driven well also when tracking is late.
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

from .commands import EXPLORE, FIND, STOP, answer, matching, parse
from .pilot import PilotProcess

CONFIRMED = 1                                   # sgn.tracking.memory
WAIT_NAMES_S = 6.0                              # after exploring: names still on their way


class Session:
    def __init__(self, address: str, config: str = "configs/realtime.yaml", background_device: str | None = None,
                 navigation: str = "configs/navigation.yaml", drive: bool = True, device: str = "cuda"):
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
        from ..tracking import load_config as load_tracking, prepare
        from ..tracking.tracker import Tracker
        cfg = yaml.safe_load(open(config))
        tcfg, pcfg = load_tracking(cfg["tracking_config"], device=device), load_perception(cfg["perception_config"])
        if cfg.get("segmentation"):
            pcfg.segmentation.backend = cfg["segmentation"]
            pcfg.segmentation.params = dict(yaml.safe_load(open(cfg["perception_config"]))["segmentation"]
                                            .get(cfg["segmentation"]) or {})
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
        self.lock, self.closing, self.error = threading.Lock(), threading.Event(), None     # lock: the tracker's memory
        self.done, self.delay = deque(maxlen=100_000), deque(maxlen=100_000)
        self.command, self.find, self.goal = "", None, None         # words looked for; the pilot's goal for them
        self.state, self.text, self.events = "idle", "", []
        self.task = threading.Lock()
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
        return g

    # ------------------------------------------------------------------------------------------------ commands
    def do(self, text: str) -> str:
        """A command or a question in words -> what to tell the user."""
        c = parse(text)
        if c.kind not in (FIND, EXPLORE, STOP):
            return answer(c, self.graph(), self._here())
        if self.pilot is None:
            return "The robot is not driven in this session."
        with self.task:
            self.command, self.find, self.goal = text, None, None
            if c.kind == STOP:
                self.pilot.stop()
                self._say("idle", "stopped")
                return "Stopping."
            if c.kind == EXPLORE:
                self.goal = (self.pilot.explore(), None)
                self._say("exploring", "")
                return "Exploring."
            self.find = c.what
            self._say("searching", c.what)
        return f"Looking for {c.what}."

    def _say(self, state: str, text: str) -> None:
        if (state, text) != (self.state, self.text):
            self.state, self.text = state, text
            self.events.append((round(time.monotonic() - self.t0, 1), state, text))

    def _named(self, n) -> bool:
        return set(self.find.split()) <= set(f"{n.name} {n.label}".lower().split())

    def _here(self) -> np.ndarray:
        return np.array(self.status["pose"][:3]) if self.pilot is not None else np.zeros(3)

    @property
    def status(self) -> dict:
        p = self.pilot.status if self.pilot is not None else {}
        return {**p, "pilot": p.get("state"), "pilot_text": p.get("text"), "command": self.command, "state": self.state, "text": self.text,
                "frames": len(self.done), "tracks": len(self.tracker.mem.nodes)}

    def _follow(self) -> None:
        """Turns "find X" into goals for the pilot, as names come in."""
        waited = None
        while not self.closing.wait(0.5):
            if self.pilot is None:
                return
            st = self.pilot.status
            with self.task:
                if self.goal is None and self.find is None:
                    waited = None
                    continue
                ended = self.goal is not None and st.get("asked") == self.goal[0] and st["goal"] is None
                if self.find is None:                           # exploring
                    if ended:
                        self._say(st["state"], st["text"])
                        self.goal = None
                    continue
            g = self.graph()
            with self.task:
                if self.find is None:
                    continue
                hit = matching(g, self.find, self._here())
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
                        self._say("arrived" if st["state"] == "arrived" else "failed",
                                  f"{n.name} [{n.id}]" + ("" if self._named(n) else f", which I took for {self.find} before")
                                  + f", {g.where(n.id)}" + (f": {st['text']}" if st["text"] else ""))
                        self.find = self.goal = None
                        continue
                if target is None and hit:
                    n, waited = hit[0], None
                    self.goal = (self.pilot.go(track=n.id), n.id)
                    self._say("going", f"to {n.name} [{n.id}]")
                elif target is None and self.goal is None:
                    self.goal = (self.pilot.explore(), None)
                    self._say("searching", self.find)
                elif target is None and ended:                  # explored all there is
                    waited = waited or time.monotonic()
                    if st["state"] != "done" or time.monotonic() - waited > WAIT_NAMES_S:
                        self._say("not found", f"{self.find}: {st['text']}")
                        self.find = self.goal = waited = None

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
