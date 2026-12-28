"""Drives the robot on a map that is still being made: plan, walk, look at every new map, plan again.

    pilot = PilotProcess("127.0.0.1:5601", navigation_cfg)      # a process of its own; pilot.maps goes to RoomProcess
    pilot.go(track=12) | pilot.go(point=[x, y, z]) | pilot.explore() | pilot.stop()
    pilot.status                                                # {"goal", "state", "text", "pose", ...}

Two threads: one sends speeds 20 times a second and does nothing else, one plans. The robot stands still while the map is
older than stale_s: it does not walk on what it saw long ago.

At the start nothing is known, not even the floor under the robot. It turns round, once, or until it sees a way to its goal.
Its camera cannot see so close to its feet: the floor within start_free_m of where it woke up counts as free unless
something is seen there, but only on the sides it has looked to.
"""
from __future__ import annotations

import multiprocessing as mp
import threading
import time
from collections import deque
from dataclasses import dataclass, replace

import numpy as np

from ..navigation.explore import best, frontiers
from ..navigation.follow import DONE, STUCK, Follower, FollowConfig, wrap
from ..navigation.planner import FREE, UNKNOWN, NoPath, Planner

FALLEN_M, FALLEN_DEG = 0.22, 60         # the Go2 stands with its base at about 0.3 m
MOVING, IDLE, FELL, LOST = "moving", "idle", "fell over", "lost the robot"
AGAIN_M = 0.5                           # do not go to look at the same edge twice


@dataclass
class PilotConfig:
    start_free_m: float = 1.2
    trail_m: float = 0.35               # floor the robot stood on is free
    stale_s: float = 3.0
    slack_m: float = 0.05               # an obstacle this much inside the robot's radius of the path: plan again
    moved_m: float = 0.3                # so does a goal that moved by this much
    tries: int = 3                      # times it may get stuck on the way to one goal


# --------------------------------------------------------------------------------------------------------- driving
class Driver:
    """Keeps the robot on the path it was given, in a thread of its own."""

    def __init__(self, robot, cfg: FollowConfig | None = None, stale_s: float = 3.0, hz: float = 20.0):
        self.robot, self.cfg, self.stale_s, self.hz = robot, cfg or FollowConfig(), stale_s, hz
        self.lock, self.f, self.state, self.held = threading.Lock(), None, IDLE, False
        self.map_at = -1e9
        self.v, self.t = np.zeros(3), None          # speeds sent last (forward, left, turn), and when
        self.pose = robot.pose()
        self.track = deque(maxlen=200_000)          # (t, x, y, yaw, base height, tilt)
        self.closed = False

    def start(self) -> None:
        threading.Thread(target=self._run, daemon=True).start()

    def go(self, way: np.ndarray, yaw: float | None) -> None:
        with self.lock:
            f = Follower(way, yaw, self.cfg)
            f._sent, f._t = self.v, self.t          # no jump in speed when the path changes on the way
            if self.state not in (FELL, LOST):
                self.f, self.state = f, MOVING

    def halt(self) -> None:
        with self.lock:
            self.f = None
            if self.state not in (FELL, LOST):
                self.state = IDLE

    def ahead(self, step: float = 0.05) -> np.ndarray:
        """[n, 2] what is left of the path."""
        with self.lock:
            if self.f is None:
                return np.zeros((0, 2))
            return np.array([self.f.point(s) for s in np.arange(self.f.s, self.f.at[-1] + step, step)])

    def step(self) -> None:
        with self.lock:
            p = self.pose
            dt = 0.05 if self.t is None else min(max(p.t - self.t, 0.0), 0.2)
            most = dt * np.array([self.cfg.accel, self.cfg.accel, self.cfg.turn_accel])
            v = self.v - np.clip(self.v, -most, most)       # with nothing to do it slows down, it does not stop dead
            tilt = float(np.degrees(np.arccos(np.clip(p.R[2, 2], -1, 1))))
            self.track.append((p.t, *p.p[:2], p.yaw, p.p[2], tilt))
            if p.p[2] < FALLEN_M or tilt > FALLEN_DEG:
                self.f, self.state, v = None, FELL, np.zeros(3)
            if self.f is not None:
                self.held = len(self.f.w) > 1 and time.monotonic() - self.map_at > self.stale_s
                if self.held:
                    self.f._mark = None             # waiting is not being stuck
                    self.f._sent = v
                else:
                    want = np.array(self.f.step(*p.p[:2], p.yaw, p.t))
                    if self.f.finished:             # the follower asks for a dead stop then
                        self.f, self.state = None, self.f.state
                    else:
                        v = want
            self.v, self.t = v, p.t
        self.pose = self.robot.drive(v[0], v[2], v[1])

    def _run(self) -> None:
        try:
            while not self.closed:
                t = time.monotonic()
                self.step()
                time.sleep(max(0.0, 1 / self.hz - (time.monotonic() - t)))
            self.robot.stop()
        except (OSError, RuntimeError, ValueError) as e:        # the bridge stops the robot by itself
            with self.lock:
                self.f, self.state = None, LOST
            print(f"pilot: {e!r}", flush=True)


# -------------------------------------------------------------------------------------------------------- planning
class Pilot:
    """What to do next. map(m) with every new map, tick() often; needs a Driver (or something like it)."""

    def __init__(self, driver, nav, cfg: PilotConfig | None = None):
        self.d, self.nav, self.cfg = driver, nav, cfg or PilotConfig()
        self.home = np.array(driver.pose.p, float)
        self.trail = [self.home]
        self.planner, self.start = None, None
        self.goal, self.leg = None, None            # what was asked; the walk under way
        self.looked, self.tried, self.stuck, self.n_plans = False, [], 0, 0
        self.state, self.text, self.log = IDLE, "", []

    # ---- asked for
    def set(self, goal: dict | None) -> None:
        """{"id", "kind": explore | object | point, "track" | "point"}; None: stop."""
        old, self.goal = self.goal, goal
        if goal is None:
            self._end(IDLE, "stopped")
            return
        self.stuck = 0
        if old is None or goal["kind"] == "explore":
            self.tried = []
        if self.leg is None or self.leg["kind"] == "final":     # a walk to an edge may go on until there is a plan
            self._drop()
        self._say("planning" if self.looked else "looking around", "")

    def _say(self, state, text) -> None:
        if (state, text) != (self.state, self.text):
            self.state, self.text = state, text
            self.log.append((round(self.d.pose.t, 2), state, text))

    def _drop(self) -> None:
        self.leg = None
        self.d.halt()

    def _end(self, state, text) -> None:
        self._drop()
        self.goal = None
        self._say(state, text)

    # ---- the map
    def map(self, room) -> None:
        self.d.map_at = time.monotonic()
        p = np.array(self.d.pose.p, float)
        if np.linalg.norm(p[:2] - self.trail[-1][:2]) > 0.1:
            self.trail.append(p)
        g = room.grid
        pts = np.array(self.trail)
        reach = np.full(len(pts), self.cfg.trail_m)
        around = np.ceil(np.r_[self.cfg.start_free_m, reach[1:]] / g.resolution)[:, None].astype(int)
        lo = np.minimum(g.to_cell(pts) - around, 0).min(0)
        hi = np.maximum(g.to_cell(pts) + around + 1, g.state.shape).max(0)
        size = tuple(hi - lo)
        state, owner = np.full(size, UNKNOWN, np.int8), np.full(size, -1, g.owner.dtype)
        at = tuple(slice(-a, -a + n) for a, n in zip(lo, g.state.shape))
        state[at], owner[at] = g.state, g.owner
        g = replace(g, state=state, owner=owner, origin=g.origin + lo * g.resolution)
        for q, r in zip(g.to_cell(pts), reach / g.resolution):
            k = int(np.ceil(r))
            a, b = np.maximum(q - k, 0), np.minimum(q + k + 1, size)
            x, y = np.ogrid[a[0]:b[0], a[1]:b[1]]
            part = state[a[0]:b[0], a[1]:b[1]]
            part[(part == UNKNOWN) & ((x - q[0]) ** 2 + (y - q[1]) ** 2 <= r * r)] = FREE
        self._near_home(g)
        self.planner = Planner(replace(room, grid=g), self.nav)
        self._check()

    def _near_home(self, g, bins: int = 72) -> None:
        """The blind floor around the first place, on the sides where the camera saw something at its edge or closer."""
        r = self.cfg.start_free_m
        k = int((r + 0.5) / g.resolution)
        at = g.to_cell(self.home)
        lo, hi = np.maximum(at - k, 0), np.minimum(at + k + 1, g.state.shape)
        c = np.argwhere(np.ones(tuple(hi - lo), bool)) + lo
        d = (c + 0.5) * g.resolution + g.origin - g.levelled(self.home)[:2]
        far, side = np.hypot(*d.T), ((np.arctan2(d[:, 1], d[:, 0]) / (2 * np.pi) % 1) * bins).astype(int) % bins
        state = g.state[tuple(c.T)]
        looked = np.bincount(side[(state != UNKNOWN) & (far > self.cfg.trail_m + 0.1) & (far < r + 0.4)], minlength=bins) > 0
        g.state[tuple(c[(state == UNKNOWN) & (far <= r) & looked[side]].T)] = FREE

    def _blocked(self) -> bool:
        """Does something new stand in what is left of the path?"""
        way = self.d.ahead()[4:]                    # not the first 20 cm: the robot may be right beside something
        if not len(way):
            return False
        g = self.planner.m
        c = g.to_cell(np.c_[way, np.full(len(way), self.home[2])])
        c = c[((c >= 0) & (c < g.state.shape)).all(1)]
        return bool((self.planner.clear[tuple(c.T)] < self.nav.robot_radius_m - self.cfg.slack_m).any())

    def _check(self) -> None:
        """A new map: is the walk under way still right?"""
        g, leg = self.goal, self.leg
        if g is None:
            return
        if not self.looked:
            if g["kind"] != "explore" and self._final():        # it need not look any further
                self.looked = True
            return
        blocked = leg is not None and self._blocked()
        if blocked:
            self.log.append((round(self.d.pose.t, 2), "blocked", leg["kind"]))
        if g["kind"] != "explore":
            if leg is None or leg["kind"] == "edge" or blocked or self._moved(leg):
                if self._final():
                    return
                if leg is not None and leg["kind"] == "final" and not blocked:
                    return                          # no better plan, and nothing wrong with this one
        if leg is None or blocked or (leg["kind"] == "edge" and not self._still(leg)):
            self._edge()

    def _target(self) -> np.ndarray | None:
        """[2] cell of the goal, if it is on the map."""
        if self.goal["kind"] == "point":
            return self.planner.m.to_cell(np.asarray(self.goal["point"], float))
        if self.goal["kind"] == "object":
            c = self.planner.room.object_cells(self.goal["track"])
            return c[:, :2].mean(0) if len(c) else None
        return None

    def _moved(self, leg) -> bool:
        t = self._target()
        if t is None:
            return False
        w = self.planner.m.to_world(t)[:2]
        return float(np.linalg.norm(w - leg["target"])) > self.cfg.moved_m

    def _still(self, leg) -> bool:
        """Is the edge it walks to still an edge? Else what was behind it has been seen on the way."""
        g = self.planner.m
        c = g.to_cell(np.r_[leg["target"], self.home[2]])
        k = int(0.4 / g.resolution)
        a = np.maximum(c - k, 0)
        return bool((g.state[a[0]:c[0] + k + 1, a[1]:c[1] + k + 1] == UNKNOWN).sum() >= 8)

    # ---- walks
    def _walk(self, path, kind, target, yaw=None) -> None:
        way = np.asarray(path.waypoints, float)[:, :2]
        self.n_plans += 1
        self.leg = {"kind": kind, "target": np.asarray(target, float), "way": way}
        self.d.go(way, path.yaw if yaw is None else yaw)

    def _final(self) -> bool:
        g, p, here = self.goal, self.planner, np.array(self.d.pose.p, float)
        t = self._target()
        if t is None:
            return False
        try:
            path = p.to_object(here, g["track"]) if g["kind"] == "object" else p.to_point(here, g["point"])
        except NoPath:
            return False
        self._walk(path, "final", p.m.to_world(t)[:2], self.d.pose.yaw if g["kind"] == "point" else None)
        self._say("walking", f"{path.length_m:.1f} m to go")
        return True

    def _edge(self) -> None:
        p, here = self.planner, np.array(self.d.pose.p, float)
        try:
            s = p._start(p.m.to_cell(here))
        except NoPath as e:
            self._fail(str(e))
            return
        old = [f for f in frontiers(p, s)]
        found = [f for f in old if all(np.linalg.norm(p.m.to_world(f.cell)[:2] - q) > AGAIN_M for q in self.tried)]
        f = best(found, self._target(), p.s)
        if f is None:
            if self.goal["kind"] == "explore":
                self._end("done", "nothing left to explore")
            else:
                self._fail("no way to it, and nothing left to explore")
            return
        path = p.to_point(here, p.m.to_world(f.cell))
        dx, dy = f.look - f.cell
        self._walk(path, "edge", p.m.to_world(f.cell)[:2], float(np.arctan2(dy, dx)))
        self._say("exploring", f"{len(found)} edges left")

    def _fail(self, why: str) -> None:
        self._end("failed", why)

    def tick(self) -> None:
        s = self.d.state
        if self.goal is None:
            return
        if s in (FELL, LOST):
            self._fail(s)
            return
        if not self.looked:
            self._look(s)
            return
        leg = self.leg
        if leg is None:
            if self.planner is not None:
                self._check()
        elif s in (DONE, STUCK):
            self.leg = None
            if s == STUCK:
                self.stuck += 1
                self.log.append((round(self.d.pose.t, 2), "stuck", leg["kind"]))
                if self.stuck >= self.cfg.tries:
                    self._fail("stuck")
                    return
            elif leg["kind"] == "final":
                self._end("arrived", "")
                return
            if leg["kind"] == "edge":
                self.tried.append(leg["target"])

    def _look(self, s) -> None:
        """Once round on the spot, in thirds; where it cannot turn on, the other way round."""
        if self.leg is None or s in (DONE, STUCK):
            k = 0 if self.leg is None else self.leg["k"] + 1
            if k == 3:
                self.looked, self.leg = True, None
                self.home = self.trail[0] = np.array(self.d.pose.p, float)
                return
            blocked = self.leg is not None and s == STUCK
            yaw = self.d.pose.yaw if self.leg is None or blocked else self.leg["yaw"]
            way = 1 if self.leg is None else -self.leg["way_round"] if blocked else self.leg["way_round"]
            if blocked:
                self.log.append((round(self.d.pose.t, 2), "stuck", "look"))
            self.leg = {"kind": "look", "k": k, "yaw": wrap(yaw + way * 2 * np.pi / 3), "way_round": way}
            self.d.go(self.home[None, :2], self.leg["yaw"])
            self._say("looking around", "")

    def report(self) -> dict:
        p = self.d.pose
        return {"goal": None if self.goal is None else self.goal["id"], "state": self.state, "text": self.text,
                "pose": (*np.round(p.p, 3).tolist(), round(p.yaw, 3)), "t": p.t, "held": self.d.held,
                "way": None if self.leg is None or "way" not in self.leg else self.leg["way"].round(3).tolist()}


# ----------------------------------------------------------------------------------------------------- the process
def _child(conn, maps, address, nav, follow, cfg) -> None:
    from .client import Robot
    driver = None
    try:
        driver = Driver(Robot(address), follow, cfg.stale_s)
        pilot = Pilot(driver, nav, cfg)
        driver.start()
        new = deque(maxlen=1)

        def listen():
            try:
                while True:
                    new.append(maps.recv())
            except (EOFError, OSError):
                pass
        threading.Thread(target=listen, daemon=True).start()
        conn.send(("status", pilot.report()))
        last, at, done = None, 0.0, 0
        while True:
            while conn.poll(0.0 if new else 0.05):
                what, x = conn.recv()
                if what == "close":
                    driver.closed = True
                    time.sleep(0.2)
                    conn.send(("closed", {"track": np.array(driver.track), "log": pilot.log, "plans": pilot.n_plans}))
                    return
                pilot.set(x)
                done = 0 if x is None else x["id"]
            if new:
                pilot.map(new.pop())
            pilot.tick()
            r = {**pilot.report(), "asked": done}
            now = time.monotonic()
            if (r["state"], r["text"], r["goal"], done) != last or now - at > 0.5:
                last, at = (r["state"], r["text"], r["goal"], done), now
                conn.send(("status", r))
    except (EOFError, BrokenPipeError, KeyboardInterrupt):
        pass
    except BaseException as e:
        import traceback
        conn.send(("error", f"pilot process: {e!r}\n{traceback.format_exc()}"))
    finally:
        if driver is not None:
            driver.closed = True
            time.sleep(0.1)


class PilotProcess:
    def __init__(self, address: str, nav, follow: FollowConfig | None = None, cfg: PilotConfig | None = None):
        ctx = mp.get_context("spawn")
        self.conn, there = ctx.Pipe()
        read, self.maps = ctx.Pipe(duplex=False)
        self.p = ctx.Process(target=_child, args=(there, read, address, nav, follow or FollowConfig(), cfg or PilotConfig()),
                             daemon=True)
        self.p.start()
        there.close()
        read.close()
        self.n, self.lock, self._status, self.end = 0, threading.Lock(), None, None
        self._receive()

    def _receive(self) -> None:
        try:
            what, x = self.conn.recv()
        except (EOFError, OSError):
            raise RuntimeError("the pilot process ended early") from None
        if what == "error":
            raise RuntimeError(x)
        if what == "closed":
            self.end = x
        else:
            self._status = x

    @property
    def status(self) -> dict:
        with self.lock:
            while self.end is None and self.conn.poll():
                self._receive()
            return self._status

    def _ask(self, **goal) -> int:
        with self.lock:
            self.n += 1
            self.conn.send(("goal", {"id": self.n, **goal}))
            return self.n

    def go(self, track: int | None = None, point=None) -> int:
        return self._ask(kind="object", track=int(track)) if point is None else self._ask(kind="point", point=list(point))

    def explore(self) -> int:
        return self._ask(kind="explore")

    def stop(self) -> None:
        with self.lock:
            self.conn.send(("goal", None))

    def close(self) -> dict:
        """-> {"track": [n, 6] t, x, y, yaw, height, tilt; "log"; "plans"}"""
        with self.lock:
            self.conn.send(("close", None))
            while self.end is None:
                self._receive()
        self.p.join(5)
        return self.end
