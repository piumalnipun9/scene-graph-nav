"""Video of a robot run in four screens: what the robot sees, the scene graph, the voxel map from above and at an angle.

  python -m sgn.live.run --record data/robot/run1 --out outputs/live/run1 --do "find the sofa"      # the run itself
  python -m scripts.robot_video data/robot/run1 --live outputs/live/run1 --out run1.mp4

The recorded frames go through the pipeline again (the same stages as live; names and relations in the background), and
what it knows after each step is kept and drawn. --state keeps that, to draw again without a GPU. An object has the same
colour in all four screens. --live: the run's folder, for the commands. Needs gcc and ffmpeg.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import pickle
import subprocess
import sys
import tempfile
import time
import zlib
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from . import map_video as M

W, H, HEAD = 1280, 720, 44                              # one screen; the strip with its title
ROBOT, INK, DIM = (90, 210, 255), (238, 240, 245), (150, 158, 172)
EDGE = {"on": (110, 170, 255), "in": (200, 130, 240), "mounted_on": (255, 175, 80), "near": (88, 96, 112)}
CUT = 2.0                                               # m above the floor: higher things are left out from above


# -------------------------------------------------------------------------------------------------------- the run again
def capture(a) -> dict:
    import yaml
    from sgn.data.base import open_sequence
    from sgn.mapping import SceneMapper, load_config as load_mapping
    from sgn.naming.config import load_config as load_naming
    from sgn.perception.config import load_config as load_perception
    from sgn.perception.worker import records
    from sgn.relations.stage import load_config as load_relations
    from sgn.scene_graph import SceneGraphStage, load_config as load_graph
    from sgn.scene_graph.background import Background
    from sgn.structure import Structure, load_config as load_structure
    from sgn.structure.snapshot import Surfaces
    from sgn.structure.structure import DS
    from sgn.tracking import load_config as load_tracking, suit_masks
    from sgn.tracking.tracker import Tracker
    cfg = yaml.safe_load(open("configs/realtime.yaml"))
    seq = open_sequence(f"recorded:{a.recording}")
    pcfg = load_perception(cfg["perception_config"])
    masks = a.segmentation or cfg["segmentation"]
    pcfg.segmentation.backend = masks
    pcfg.segmentation.params = dict(yaml.safe_load(open(cfg["perception_config"]))["segmentation"].get(masks) or {})
    trk, st = Tracker(suit_masks(load_tracking(cfg["tracking_config"], device="cuda"), masks)), Structure(load_structure(cfg["structure_config"]), (0, 0, 1))
    new, stage = SceneMapper(load_mapping(cfg["mapping_config"]), st), SceneGraphStage(load_graph(cfg["scene_graph_config"]))
    bg = Background(load_naming(cfg["naming_config"], device="cuda"), load_relations(cfg["relations_config"], device="cuda"),
                    dino=pcfg.features.dino, **{**cfg["background"], "device": a.background_device})
    frames, snaps, t0 = [], [], time.monotonic()

    def snap(i):
        s = {"frame": i, "walls": [], "left": [], "grid": None}
        s["obj"] = [(n.tid, n.hits, float(n.vox.s), n.vox.keys[new._shown(n)].astype(np.int16)) for n in new.nodes if n.state != 2 and len(n.V)]
        for x in st.surfaces.values():
            if x.kind == "wall":
                s["walls"].append((x.point((np.argwhere(x.score > 0) + x.lo) * x.cell).astype(np.float32), x.u, x.n, x.cell))
        s["left"] = [(float(v.s), v.keys[v.cnt >= 2].astype(np.int16)) for v in new.left.values()]
        try:
            g = new.map().grid
            s["grid"] = (g.state.copy(), g.owner.copy(), g.origin, g.resolution, g.floor_z)
        except ValueError:                                              # no floor yet
            pass
        names = {t: v["name"] for t, v in bg.names.items() if v["name"]}
        g = stage.graph(trk.mem, bg.relations, names, {t: c.most_common(1)[0][0] for t, c in bg.votes.items() if c}, log=False)
        s["nodes"] = {n.id: (n.name, n.kind, n.state, n.center, n.hits, n.moves, n.id in names) for n in g.nodes.values()}
        s["edges"] = [(e.subject, e.relation, e.object) for e in g.edges]
        snaps.append(s)

    i, src = -1, []
    for r in records(seq, a.stride, pcfg, "cuda", "threads"):
        rec = r.record
        i += 1
        ids = trk.step(rec.frame, rec.detections)
        m, d = rec.masks, rec.depth
        full = m.any(0)[DS // 2::DS, DS // 2::DS].repeat(DS, 0).repeat(DS, 1) if m is not None and len(m) else None
        st.frame(d, rec.frame.K, rec.frame.c2w, full)
        if bg.step(rec, ids, trk.mem, r.labels):
            bg.surfaces.send(Surfaces.of(st, rec.frame.index))
        now = [int(trk.mem.resolve(int(t))) for t in ids]
        small = m[:, DS // 2::DS, DS // 2::DS] if m is not None and len(m) else None
        new.step(rec.frame.K, rec.frame.c2w, small, now, trk.mem)
        stage.step(rec.frame.index, trk.mem)
        h, w = rec.frame.shape
        sure = {n.tid for n in trk.mem.nodes if n.state == 1}
        frames.append([(t, zlib.compress(np.asarray(x.mask_q).tobytes(), 1)) for t, x in zip(now, rec.detections) if t in sure])
        src.append(int(r.source_frame))
        if i % a.every == 0:
            snap(i)
        if i % 100 == 0:
            print(f"frame {i}, {len(trk.mem.nodes)} tracks, {len(bg.names)} names, {(i + 1) / (time.monotonic() - t0):.1f} per s", flush=True)
    bg.finish(trk.mem, st)                                              # names still on their way
    snap(i)
    T = np.stack([seq.pose(k) for k in src]).astype(float)
    T[:, :3] = st.R @ T[:, :3]
    return dict(snaps=snaps, frames=frames, src=src, mask=(h, w), K=np.asarray(seq.K, float), R=st.R, poses=T, by=masks)


# -------------------------------------------------------------------------------------------------------- the graph's layout
def layout(D) -> None:
    """A place on the screen for every node at every step: where the thing is in the room, pushed apart so that nodes can be
    told from each other, and moving smoothly. Also the news: what was added, renamed, moved, is gone or was joined."""
    lo, hi = D["box"]
    k = np.array([W - 220, H - HEAD - 220]) / (hi - lo)
    mid = (lo + hi) / 2
    at, born, old, news = {}, {}, {}, []
    for s in D["snaps"]:
        now = {i: n for i, n in s["nodes"].items() if n[3] is not None and n[0] != "ceiling"}
        aim = {}
        for i, n in now.items():
            p = ((D["R"] @ np.array(n[3]))[:2] @ D["turn"] - mid) * k
            aim[i] = np.array([W / 2 + p[0], HEAD + (H - HEAD - 110) / 2 - p[1]])
            if n[0] == "floor":
                aim[i] = np.array([W / 2, H - 66.0])
        for i in [i for i in at if i not in now]:
            del at[i]
        for i in now:
            if i not in at:
                at[i], born[i] = aim[i] + np.random.default_rng(i % 1000).normal(0, 4, 2), s["frame"]
        ids = list(now)
        if ids:
            P, A = np.stack([at[i] for i in ids]), np.stack([aim[i] for i in ids])
            fixed = np.array([now[i][0] == "floor" for i in ids])
            for _ in range(16):
                d = P[:, None] - P[None]
                r = np.sqrt((d * d / [1.9, 1.0]).sum(-1)) + 1e-3            # wider than high: names are
                push = np.clip(56 - r, 0, None) / r * (r > 2e-3)
                P = P + 0.25 * np.clip((push[..., None] * d).sum(1), -20, 20) + 0.04 * (A - P)
                P[fixed] = A[fixed]
                P = np.clip(P, [60, HEAD + 30], [W - 60, H - 60])
            for i, p in zip(ids, P):
                at[i] = p
        for i, n in now.items():
            o = old.get(i)
            if n[1] != "object":
                continue
            if n[6] and (o is None or not o[6]):
                news.append((s["frame"], "+", n[0], i))
            elif o is not None and n[5] > o[5]:
                news.append((s["frame"], "moved", n[0], i))
            if o is not None and n[2] != o[2]:
                news.append((s["frame"], "gone" if n[2] == "gone" else "back", n[0], i))
        news += [(s["frame"], "joined", n[0], i) for i, n in old.items() if i not in now and n[6]]
        old = now
        s["at"], s["born"] = {i: tuple(p) for i, p in at.items()}, {i: born[i] for i in now}
    D["news"] = news


# -------------------------------------------------------------------------------------------------------- the screens
def titled(im, title, note=""):
    dr = ImageDraw.Draw(im)
    dr.rectangle([0, 0, W, HEAD], fill=(12, 14, 20))
    dr.text((16, 8), title, font=M.font(23, True), fill=INK)
    if note:
        dr.text((W - 16 - dr.textlength(note, font=M.font(18)), 12), note, font=M.font(18), fill=DIM)
    return im


def names_on(dr, items, top=HEAD + 4, bottom=H - 4, size=17):
    """items: (x, y of the lower middle, text, colour), the most important first; those with no room are left out."""
    used, ft = [], M.font(size)
    for x, y, text, col in items:
        w = dr.textlength(text, font=ft) + 12
        x = min(max(x - w / 2, 4), W - w - 4)
        b = (x, y - size - 9, x + w, y)
        if b[1] < top or b[3] > bottom or any(b[0] < u[2] + 3 and b[2] > u[0] - 3 and b[1] < u[3] + 3 and b[3] > u[1] - 3 for u in used):
            continue
        used.append(b)
        dr.rounded_rectangle(b, 5, fill=(14, 16, 22), outline=col, width=2)
        dr.text((x + 6, b[1] + 3), text, font=ft, fill=INK)


def tint(t):
    return tuple(int(c) for c in M.color(t))


def camera(i, s):
    im = cv2.cvtColor(cv2.imread(str(Path(D["dir"]) / f"{D['src'][i]:06d}.jpg")), cv2.COLOR_BGR2RGB)
    im, (h, w), items = cv2.resize(im, (W, H)), D["mask"], []
    for t, z in D["frames"][i]:
        m = np.unpackbits(np.frombuffer(zlib.decompress(z), np.uint8))[:h * w].reshape(h, w)
        m = (cv2.resize(m.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR) > 0.5).astype(np.uint8)
        if not m.any():
            continue
        c = np.array(tint(t))
        im[m > 0] = (0.72 * im[m > 0] + 0.28 * c).astype(np.uint8)
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(im, cs, -1, tint(t), 3, cv2.LINE_AA)
        n = s["nodes"].get(t)
        if n is not None and n[6]:
            y, x = np.nonzero(m)
            items.append((int(m.sum()), float(np.median(x)), float(np.median(y)) + 12, n[0], tint(t)))
    im = Image.fromarray(im)
    names_on(ImageDraw.Draw(im), [x[1:] for x in sorted(items, key=lambda x: -x[0])])
    return titled(im, "1  What the robot sees", "objects found by YOLOE%s, names by SmolDAM" % (", outlined by SAM 2" if "sam2" in D.get("by", "") else ""))


def graph(i, s):
    im = Image.new("RGB", (W, H), M.BG)
    dr, at, nodes = ImageDraw.Draw(im), s["at"], s["nodes"]
    floor = {k for k, n in nodes.items() if n[0] == "floor"}
    edges = [e for e in s["edges"] if e[0] in at and e[2] in at]
    for a, rel, b in sorted(edges, key=lambda e: (e[1] != "near", e[2] not in floor)):
        quiet = b in floor
        col = (48, 62, 88) if quiet else EDGE[rel]
        p, q = np.array(at[a]), np.array(at[b])
        dr.line([*p, *q], fill=col, width=1 if quiet or rel == "near" else 3)
        d = np.linalg.norm(q - p)
        if not quiet and rel != "near" and d > 30:                      # an arrow head at what it is on
            u = (q - p) / d
            e, n = q - 11 * u, np.array([-u[1], u[0]])
            dr.polygon([tuple(e), tuple(e - 11 * u + 6 * n), tuple(e - 11 * u - 6 * n)], fill=col)
    items = []
    for k, n in nodes.items():
        if k not in at:
            continue
        (x, y), fresh = at[k], i - s["born"][k] < 30
        if n[1] == "structure":
            dr.rectangle([x - 11, y - 8, x + 11, y + 8], fill=M.WALL_C)
            items.append((1e6 if n[0] == "floor" else 50, x, y + 36, n[0], M.WALL_C))
            continue
        r, col = 7 + min(5, n[4] / 60), tint(k)
        if n[2] == "gone":
            dr.ellipse([x - r, y - r, x + r, y + r], outline=(120, 125, 135), width=2)
            col = (120, 125, 135)
        else:
            if fresh:
                g = r + 4 + 12 * (1 - (i - s["born"][k]) / 30)
                dr.ellipse([x - g, y - g, x + g, y + g], outline=(255, 255, 255), width=2)
            dr.ellipse([x - r, y - r, x + r, y + r], fill=col)
        if n[6]:
            items.append((n[4] + 400 * fresh, x, y + r + 30, n[0] + (" (gone)" if n[2] == "gone" else ""), col))
    names_on(dr, [x[1:] for x in sorted(items, key=lambda x: -x[0])], bottom=H - 30, size=15)
    x = 16
    for rel in EDGE:
        dr.line([x, H - 15, x + 26, H - 15], fill=EDGE[rel], width=3)
        dr.text((x + 32, H - 25), rel.replace("_", " "), font=M.font(16), fill=DIM)
        x += 50 + int(dr.textlength(rel, font=M.font(16)))
    last = [e for e in D["news"] if i - 90 < e[0] <= i][-1:]
    word = {"+": "new: {}", "moved": "moved: {}", "gone": "gone: {}", "back": "back: {}", "joined": "joined with another: {}"}
    for e in last:
        text = word[e[1]].format(e[2])
        dr.text((W - 16 - dr.textlength(text, font=M.font(17, True)), H - 26), text, font=M.font(17, True), fill=INK)
    there = sum(n[1] == "object" and n[2] == "present" for n in nodes.values())
    return titled(im, "2  Scene graph", f"{there} objects, {len(edges)} relations")


def maps(s):
    """The two map screens without robot and names, for one state."""
    Q = M.quads(s, D["R"])
    low = Q[0][:, 2] < (s["grid"][4] if s["grid"] else 0) + CUT
    return M.render([x[low] for x in Q], *D["top"], W, H), M.render(Q, *D["iso"], W, H)


def mapped(i, s, base, which):
    im = Image.fromarray(base.copy())
    dr, (T, f) = ImageDraw.Draw(im), D[which]
    P = lambda p: [tuple(x) for x in M.project(p, T, f, W, H)]
    if which == "top":
        for p, u, _, c in s["walls"]:                                   # seen from above a flat wall is a line
            g = np.unique(np.round(p @ u / c).astype(int), return_index=True)[1]
            for a, b in zip(P(p[g]), P(p[g] + u * c)):
                dr.line([a, b], fill=M.WALL_C, width=5)
    cam, trail = D["poses"][i], D["poses"][:i + 1:3, :3, 3].copy()
    z = (s["grid"][4] if s["grid"] else 0) + 0.02
    trail[:, 2] = z
    if len(trail) > 1:
        dr.line(P(trail), fill=(20, 120, 200), width=4, joint="curve")
    a, b = D["K"][0, 2] / D["K"][0, 0], D["K"][1, 2] / D["K"][1, 1]
    c = np.array([[0, 0, 0], [-a, -b, 1], [a, -b, 1], [a, b, 1], [-a, b, 1]]) * 0.55 @ cam[:3, :3].T + cam[:3, 3]
    c = P(c)
    for x, y in ((0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (2, 3), (3, 4), (4, 1)):
        dr.line([c[x], c[y]], fill=ROBOT, width=3)
    w = cam[:3, 2] * [1, 1, 0]
    w /= max(np.linalg.norm(w), 1e-6)
    n, o = np.array([-w[1], w[0], 0]), cam[:3, 3] * [1, 1, 0] + [0, 0, z]
    dr.polygon(P(np.stack([o + .28 * w, o - .22 * w + .17 * n, o - .22 * w - .17 * n])), fill=(0, 120, 215), outline=(255, 255, 255))
    items = []
    for tid, hits, size, keys in s["obj"]:
        node = s["nodes"].get(tid)
        if node is None or not node[6] or not len(keys):
            continue
        p = (keys + 0.5) * size @ D["R"].T
        q = np.array([*np.median(p[:, :2], 0), p[:, 2].max()])
        if which == "iso" or q[2] < z + CUT:
            items.append((len(keys) * size ** 2, *P(q)[0], node[0], tint(tid)))
    items = [x[1:] for x in sorted(items, key=lambda x: -x[0])[:14]]
    names_on(dr, items, bottom=H - 40, size=15)
    x = 16
    for col, text in ((M.WALL_C, "wall"), (M.color(1), "object (one colour each)"), (M.LEFT_C, "solid, not identified"), (M.FREE_C, "free floor")):
        dr.rectangle([x, H - 25, x + 16, H - 9], fill=tuple(int(c) for c in col))
        dr.text((x + 23, H - 27), text, font=M.font(16), fill=INK)
        x += 50 + int(dr.textlength(text, font=M.font(16)))
    if which == "top":
        return titled(im, "3  Voxel map from above", f"things higher than {CUT:.0f} m left out")
    return titled(im, "4  Voxel map, isometric", f"{sum(len(x[3]) for x in s['obj']):,} object voxels")


def setup(d):
    global D
    cv2.setNumThreads(1)
    D, M.LIB = d, ctypes.CDLL(d["lib"])


def state(job):
    """All video frames that show one state of the map -> their bytes."""
    k, todo = job
    s, out = D["snaps"][k], []
    top, iso = maps(s)
    for i in todo:
        im = Image.new("RGB", (2 * W + 6, 2 * H + 6), (60, 66, 78))
        for n, x in enumerate((camera(i, s), graph(i, s), mapped(i, s, top, "top"), mapped(i, s, iso, "iso"))):
            im.paste(x, (n % 2 * (W + 6), n // 2 * (H + 6)))
        said = [t for f, t in D["said"] if f <= i]
        if said:
            dr, ft = ImageDraw.Draw(im), M.font(30, True)
            w = dr.textlength(said[-1], font=ft)
            box = [W / 2 - w / 2 - 24, H - 74, W / 2 + w / 2 + 24, H - 16]
            dr.rounded_rectangle(box, 14, fill=(250, 204, 70), outline=(12, 14, 20), width=3)
            dr.text((box[0] + 24, box[1] + 11), said[-1], font=ft, fill=(18, 20, 26))
        out.append(np.asarray(im.resize((D["out"]), Image.LANCZOS)).tobytes())
    return out


def fit(T, pts):
    """Focal length at which the points fill a screen, and the pose moved so that they are in its middle."""
    q = (pts - T[:3, 3]) @ T[:3, :3]
    q = q[:, :2] / q[:, 2:]
    lo, hi = q.min(0), q.max(0)
    f = min((W - 90) / (hi - lo)[0], (H - HEAD - 80) / (hi - lo)[1])
    T = T.copy()
    mid, far = (lo + hi) / 2 + np.array([0, (40 - HEAD) / 2 / f]), 100.0
    T[:3, 3] += T[:3, :3] @ np.array([mid[0] * far, mid[1] * far, 0])
    return T, f


def commands(live, n, times):
    """(frame, text) from live.json and the times of the recorded frames."""
    if live is None or times is None:
        return []
    out = []
    for t, what, text in json.load(open(Path(live) / "live.json"))["events"]:
        show = {"exploring": "Exploring", "searching": f"Looking for: {text}", "going": f"Going {text}", "arrived": f"Arrived: {text}",
                "not found": f"Not found: {text}", "asked": f"“{text}”"}.get(what)
        if show:
            out.append((int(np.searchsorted(times, t)), show.split(" [")[0]))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("recording", help="folder written by sgn.live.run --record")
    ap.add_argument("--live", help="the run's output folder: shows what it was told and did")
    ap.add_argument("--say", action="append", default=[], metavar="FRAME:TEXT", help="a line to show from this frame on")
    ap.add_argument("--state", help="keep the states here, and use them if the file exists")
    ap.add_argument("--segmentation", help="other masks than configs/realtime.yaml has")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--every", type=int, default=2, help="a new state of graph and map after this many frames")
    ap.add_argument("--background_device", default="cuda")
    ap.add_argument("--azimuth", type=float, default=-125, help="the isometric view comes from here (degrees)")
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--width", type=int, default=2560)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--stills", help="only these frames, as PNGs beside --out (comma separated)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    saved = Path(a.state or a.out + ".pkl")
    if not saved.exists():
        d = capture(a)
        with open(saved, "wb") as f:
            pickle.dump(d, f, protocol=5)
        sys.stdout.flush()                              # draw in a fresh process: workers forked after CUDA was used hang
        os.execv(sys.executable, [sys.executable, "-m", "scripts.robot_video", *sys.argv[1:], "--state", str(saved)])
    d = pickle.load(open(saved, "rb"))
    tmp = tempfile.mkdtemp()
    Path(tmp, "d.c").write_text(M.C_SRC)
    subprocess.run(["gcc", "-O3", "-march=native", "-ffast-math", "-shared", "-fPIC", "-o", tmp + "/d.so", tmp + "/d.c", "-lm"], check=True)
    z, n = np.load(Path(a.recording) / "poses.npz"), len(d["frames"])
    d.update(lib=tmp + "/d.so", dir=a.recording, out=(a.width, round(a.width * (2 * H + 6) / (2 * W + 6)) // 2 * 2))
    d["said"] = commands(a.live, n, z["t"][d["src"]] if "t" in z else None) + [(int(x.split(":", 1)[0]), x.split(":", 1)[1]) for x in a.say]
    c, pts = M.view(d)
    big = max(d["snaps"][-1]["walls"], key=lambda w: len(w[0]))         # the room is drawn square to its largest wall
    side = (np.degrees(np.arctan2(big[1][1], big[1][0])) + 45) % 90 - 45
    r = np.radians(side)
    d["turn"] = np.array([[np.cos(r), -np.sin(r)], [np.sin(r), np.cos(r)]])
    flat = pts[:, :2] @ d["turn"]
    d["box"] = flat.min(0), flat.max(0)
    d["iso"] = fit(M.look(c, 100, np.radians(side + a.azimuth), np.radians(35.26)), pts)       # from far away: as good as parallel
    d["top"] = fit(M.look(c, 100, np.radians(side - 90), np.radians(89.9)), pts)
    layout(d)
    at = np.array([s["frame"] for s in d["snaps"][:-1]])
    jobs = [(k, list(range(f, min(f + a.every, n)))) for k, f in enumerate(at)] + [(len(at), [n - 1] * (3 * a.fps))]
    if a.stills:
        setup(d)
        for i in map(int, a.stills.split(",")):
            k = int(np.searchsorted(at, i, "right") - 1) if i < n - 1 else len(at)
            Image.frombytes("RGB", d["out"], state((k, [min(i, n - 1)]))[0]).save(Path(a.out).with_suffix("").as_posix() + f"_{i:04d}.png")
        return
    enc = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % d["out"], "-r", str(a.fps),
                            "-i", "-", "-c:v", "libx264", "-crf", "22", "-preset", "medium", "-threads", "8", "-pix_fmt", "yuv420p",
                            "-movflags", "+faststart", a.out], stdin=subprocess.PIPE)
    with Pool(a.workers, setup, (d,)) as pool:
        for x in pool.imap(state, jobs):
            for y in x:
                enc.stdin.write(y)
    enc.stdin.close()
    if enc.wait():
        raise SystemExit("ffmpeg failed")
    print(sum(len(j[1]) for j in jobs), "frames", a.out)


if __name__ == "__main__":
    main()
