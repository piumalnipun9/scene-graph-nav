"""3RScan (real RGB-D). A reference capture, optionally followed by a rescan aligned to it (static objects, then ICP),
with the metadata's moved objects and the objects missing from the rescan as change events.

Frames are stored rotated 90 degrees; they are turned upright here (image, depth, intrinsics, pose). Depth (224 x 172)
is resized to the colour size (960 x 540, same field of view).
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .base import LabelMapSequence, kind, root

NYU40 = ["unlabeled", "wall", "floor", "cabinet", "bed", "chair", "sofa", "table", "door", "window", "bookshelf", "picture",
         "counter", "blinds", "desk", "shelves", "curtain", "dresser", "pillow", "mirror", "floor mat", "clothes", "ceiling",
         "books", "refrigerator", "television", "paper", "towel", "shower curtain", "box", "whiteboard", "person",
         "night stand", "toilet", "sink", "lamp", "bathtub", "bag", "otherstructure", "otherfurniture", "otherprop"]

RZ = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], np.float64)   # camera axes after a 90 deg clockwise image turn


def _info(seq: Path) -> dict:
    d = {}
    for line in open(seq / "_info.txt"):
        if "=" in line:
            k, v = line.split("=", 1)
            d[k.strip()] = v.strip()
    return d


@lru_cache(maxsize=8)
def _scan(scan: str):
    """Mesh vertices + object ids, object classes, frames, intrinsics of one 3RScan capture."""
    d = root("rscan") / "3rscan_data" / scan
    with open(d / "labels.instances.annotated.v2.ply", "rb") as f:
        header, nv = [], 0
        while True:
            line = f.readline().decode().strip()
            header.append(line)
            if line.startswith("element vertex"):
                nv = int(line.split()[-1])
            if line == "end_header":
                break
        props = [h.split()[-1] for h in header if h.startswith("property") and "list" not in h]
        props = props[:props.index("RIO27") + 1] if "RIO27" in props else props
        arr = np.loadtxt(f, max_rows=nv)
    xyz = arr[:, :3].astype(np.float32)
    oid = arr[:, props.index("objectId")].astype(np.int32)
    try:
        seg = json.load(open(d / "semseg.v2.json"))
        cls = {g["objectId"]: g["label"] for g in seg["segGroups"]}
    except (json.JSONDecodeError, FileNotFoundError):       # some downloads have an empty semseg file: use the mesh's NYU40 labels
        nyu = arr[:, props.index("NYU40")].astype(np.int32)
        cls = {}
        for o in np.unique(oid):
            if o > 0:
                v = np.bincount(nyu[oid == o]).argmax()
                cls[int(o)] = NYU40[v] if 0 < v < len(NYU40) else "object"
    seq = d / "sequence"
    info = _info(seq)
    Kc = np.array([float(x) for x in info["m_calibrationColorIntrinsic"].split()]).reshape(4, 4)[:3, :3]
    Kd = np.array([float(x) for x in info["m_calibrationDepthIntrinsic"].split()]).reshape(4, 4)[:3, :3]
    frames = sorted(int(p.name.split("-")[1].split(".")[0]) for p in seq.glob("frame-*.color.jpg"))
    ok = lambda f: all((seq / f"frame-{f:06d}.{x}").exists() and (seq / f"frame-{f:06d}.{x}").stat().st_size > 0
                       for x in ("color.jpg", "depth.pgm", "pose.txt"))
    frames = [f for f in frames if ok(f)]           # partial downloads leave 0-byte files
    readable = lambda f: cv2.imread(str(seq / f"frame-{f:06d}.depth.pgm"), cv2.IMREAD_UNCHANGED) is not None \
        and cv2.imread(str(seq / f"frame-{f:06d}.color.jpg")) is not None
    while frames and not readable(frames[-1]):     # ... and a truncated file where the extraction stopped
        frames.pop()
    return dict(xyz=xyz, oid=oid, tree=cKDTree(xyz), cls=cls, seq=seq, Kc=Kc, Kd=Kd, frames=frames,
                Wc=int(info["m_colorWidth"]), Hc=int(info["m_colorHeight"]), shift=float(info["m_depthShift"]))



def _kabsch(A, B):
    """R, t minimising |R A + t - B|."""
    ca, cb = A.mean(0), B.mean(0)
    U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb))
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, cb - R @ ca


def align_rescan(ref: str, rescan: str, moved: set):
    """4x4 rescan -> reference transform from the objects that did not move, and the median residual (m)."""
    a, b = _scan(ref), _scan(rescan)
    ids = [o for o in set(np.unique(a["oid"])) & set(np.unique(b["oid"])) if o > 0 and o not in moved]
    ca = np.array([a["xyz"][a["oid"] == o].mean(0) for o in ids])
    cb = np.array([b["xyz"][b["oid"] == o].mean(0) for o in ids])
    keep = np.ones(len(ids), bool)
    for _ in range(5):
        R, t = _kabsch(cb[keep], ca[keep])
        res = np.linalg.norm(cb @ R.T + t - ca, axis=1)
        keep = res < max(0.3, np.median(res) * 2)
    # ICP on the vertices of the static objects
    sa = np.isin(a["oid"], np.array(ids)[keep]); sb = np.isin(b["oid"], np.array(ids)[keep])
    rng = np.random.default_rng(0)
    A = a["xyz"][sa]; Bp = b["xyz"][sb]
    Bp = Bp[rng.choice(len(Bp), min(len(Bp), 20000), replace=False)]
    tree = cKDTree(A)
    for _ in range(15):
        X = Bp @ R.T + t
        dist, nn = tree.query(X)
        ok = dist < max(0.05, np.percentile(dist, 80))
        dR, dt = _kabsch(X[ok], A[nn[ok]])
        R, t = dR @ R, dR @ t + dt
    dist, _ = tree.query(Bp @ R.T + t)
    T = np.eye(4); T[:3, :3], T[:3, 3] = R, t
    return T, float(np.median(dist)), int(keep.sum())


@lru_cache(maxsize=1)
def rscan_meta():
    m = json.load(open(root("rscan") / "meta" / "3RScan.json"))
    moved, split, rescans = {}, {}, {}
    for r in m:
        split[r["reference"]] = r.get("type")
        rescans[r["reference"]] = [s["reference"] for s in r["scans"]]
        for s in r["scans"]:
            moved[(r["reference"], s["reference"])] = {int(x) if not isinstance(x, dict) else
                                                       int(x.get("instance_reference", -1)) for x in s.get("rigid", [])}
            split[s["reference"]] = r.get("type")
    return moved, split, rescans


class RScanSequence(LabelMapSequence):
    def __init__(self, ref: str, rescan: str | None = None):
        self.name = f"3rscan:{ref}" + (f"+{rescan}" if rescan else "")
        self.parts = [(ref, np.eye(4))]
        self.events = []
        if rescan:
            moved = rscan_meta()[0].get((ref, rescan), set())
            T, self.align_residual, self.align_objects = align_rescan(ref, rescan, moved)
            self.parts.append((rescan, T))
        self.index = [(p, f) for p, (s, _) in enumerate(self.parts) for f in _scan(s)["frames"]]
        self.n_frames = len(self.index)
        s0 = _scan(ref)
        self.W, self.H = s0["Hc"], s0["Wc"]                  # upright: width and height swap
        Kc = s0["Kc"]
        self.K = np.array([[Kc[1, 1], 0, (s0["Hc"] - 1) - Kc[1, 2]], [0, Kc[0, 0], Kc[0, 2]], [0, 0, 1]])
        self.parts_start = [next(i for i, (p, _) in enumerate(self.index) if p == k) for k in range(len(self.parts))]
        if rescan:
            a, b = _scan(ref), _scan(rescan)
            countable = lambda s: {o for o in np.unique(s["oid"]) if o > 0 and kind(s["cls"].get(o, "object")) == "countable"}
            ca, cb = countable(a), countable(b)
            f0 = self.parts_start[1]
            mv = sorted(int(o) for o in moved if o in ca and o in cb)
            rm = sorted(int(o) for o in ca - cb)
            self.events = ([{"frame": f0, "type": "move", "objects": mv}] if mv else []) + \
                          ([{"frame": f0, "type": "remove", "objects": rm}] if rm else [])

    def _sf(self, i):
        p, f = self.index[i]
        return _scan(self.parts[p][0]), f, self.parts[p][1]

    def pass_of(self, i):
        return self.index[i][0]

    def rgb(self, i):
        s, f, _ = self._sf(i)
        im = cv2.cvtColor(cv2.imread(str(s["seq"] / f"frame-{f:06d}.color.jpg")), cv2.COLOR_BGR2RGB)
        return cv2.rotate(im, cv2.ROTATE_90_CLOCKWISE)

    def _depth_native(self, s, f):
        d = cv2.imread(str(s["seq"] / f"frame-{f:06d}.depth.pgm"), cv2.IMREAD_UNCHANGED).astype(np.float32)
        return d / s["shift"]

    def depth(self, i):
        s, f, _ = self._sf(i)
        d = cv2.resize(self._depth_native(s, f), (s["Wc"], s["Hc"]), interpolation=cv2.INTER_NEAREST)
        return cv2.rotate(d, cv2.ROTATE_90_CLOCKWISE)

    def pose(self, i):
        s, f, T = self._sf(i)
        c2w = np.loadtxt(s["seq"] / f"frame-{f:06d}.pose.txt").reshape(4, 4)
        out = T @ c2w
        out[:3, :3] = out[:3, :3] @ RZ.T
        return out

    def nodes(self, i):
        s, _, _ = self._sf(i)
        return {o: {"class": c, "kind": kind(c)} for o, c in s["cls"].items()}

    def labels(self, i, max_dist: float = 0.05):
        s, f, _ = self._sf(i)
        d = self._depth_native(s, f)
        h, w = d.shape
        v, u = np.mgrid[0:h, 0:w].astype(np.float32)
        Kd = s["Kd"]
        p = np.stack([(u - Kd[0, 2]) / Kd[0, 0] * d, (v - Kd[1, 2]) / Kd[1, 1] * d, d], -1).reshape(-1, 3)
        c2w = np.loadtxt(s["seq"] / f"frame-{f:06d}.pose.txt").reshape(4, 4)     # the scan's own coordinates
        p = p @ c2w[:3, :3].T + c2w[:3, 3]
        ok = d.reshape(-1) > 0
        out = np.full(len(p), -1, np.int32)
        dist, nn = s["tree"].query(p[ok], distance_upper_bound=max_dist, workers=8)
        hit = np.isfinite(dist)
        sub = np.full(ok.sum(), -1, np.int32); sub[hit] = s["oid"][nn[hit]]
        out[ok] = sub
        lab = cv2.resize(out.reshape(h, w), (s["Wc"], s["Hc"]), interpolation=cv2.INTER_NEAREST)
        return cv2.rotate(lab, cv2.ROTATE_90_CLOCKWISE)
