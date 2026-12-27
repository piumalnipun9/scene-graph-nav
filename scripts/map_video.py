"""Video of the room map growing: flat walls, objects and leftovers as adaptive voxels, and the 2D floor map.

  python -m scripts.map_video replica:room_2 --cache <detections.npz> --names <run>/names.json --to 20 --out room_2.mp4

The map is made again from a detection cache with the pipeline's own code (tracking, structure, mapping) and drawn as it
was after each processed frame. --names: a full run on the same detections, for the objects' names (its tracks.npz has to
give the same track ids). --to: a track to plan a path to at the end. Needs gcc and ffmpeg.
"""
from __future__ import annotations

import argparse
import colorsys
import ctypes
import json
import os
import pickle
import subprocess
import tempfile
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H, SIDE, FPS = 1920, 1080, 560, 30
BG, WALL_C, FREE_C, FLOOR_C, LEFT_C = (20, 23, 31), (176, 188, 208), (236, 230, 216), (150, 144, 134), (255, 140, 40)
C_SRC = r"""
#include <math.h>
/* n parallelograms o + a u + b v (camera frame, z forward) into a z-buffer; edge: darken a line of that many pixels */
void draw(int n, const float *q, const unsigned char *col, const float *edge, float f, float cx, float cy, int w, int h,
          float *zb, unsigned char *im) {
  for (int i = 0; i < n; i++) {
    const float *o = q + 9 * i, *u = o + 3, *v = o + 6;
    float x0 = 1e9, y0 = 1e9, x1 = -1e9, y1 = -1e9; int near = 0, in = 0;
    for (int k = 0; k < 4; k++) {
      float a = k & 1, b = k >> 1, z = o[2] + a * u[2] + b * v[2];
      if (z < 0.05f) { near = 1; continue; }
      in = 1;
      float x = (o[0] + a * u[0] + b * v[0]) / z * f + cx, y = (o[1] + a * u[1] + b * v[1]) / z * f + cy;
      x0 = fminf(x0, x); x1 = fmaxf(x1, x); y0 = fminf(y0, y); y1 = fmaxf(y1, y);
    }
    if (!in) continue;
    if (near) { x0 = y0 = 0; x1 = w; y1 = h; }
    if (x1 < 0 || y1 < 0 || x0 >= w || y0 >= h) continue;
    int X0 = fmaxf(0, floorf(x0)), X1 = fminf(w - 1, ceilf(x1)), Y0 = fmaxf(0, floorf(y0)), Y1 = fminf(h - 1, ceilf(y1));
    /* rows of inverse([u v o]) up to the determinant */
    float A[3] = {v[1]*o[2]-v[2]*o[1], v[2]*o[0]-v[0]*o[2], v[0]*o[1]-v[1]*o[0]};
    float B[3] = {o[1]*u[2]-o[2]*u[1], o[2]*u[0]-o[0]*u[2], o[0]*u[1]-o[1]*u[0]};
    float C[3] = {u[1]*v[2]-u[2]*v[1], u[2]*v[0]-u[0]*v[2], u[0]*v[1]-u[1]*v[0]};
    float det = C[0]*o[0] + C[1]*o[1] + C[2]*o[2];
    if (fabsf(det) < 1e-12f) continue;
    float lu = sqrtf(u[0]*u[0]+u[1]*u[1]+u[2]*u[2]), lv = sqrtf(v[0]*v[0]+v[1]*v[1]+v[2]*v[2]);
    for (int y = Y0; y <= Y1; y++) {
      float dy = (y + 0.5f - cy) / f;
      for (int x = X0; x <= X1; x++) {
        float dx = (x + 0.5f - cx) / f, c = C[0]*dx + C[1]*dy + C[2], z = det / c;
        if (!(z > 0.05f) || z >= zb[y * w + x]) continue;
        float a = (A[0]*dx + A[1]*dy + A[2]) / c, b = (B[0]*dx + B[1]*dy + B[2]) / c;
        if (a < -1e-3f || b < -1e-3f || a > 1.001f || b > 1.001f) continue;
        float m = fminf(fminf(a, 1 - a) * lu, fminf(b, 1 - b) * lv), k = 1;
        if (edge[i] > 0 && m < edge[i] * z / f && fminf(lu, lv) * f / z > 5 * edge[i]) k = 0.62f;
        zb[y * w + x] = z;
        for (int j = 0; j < 3; j++) im[3 * (y * w + x) + j] = col[3 * i + j] * k;
      }
    }
  }
}
"""


# -------------------------------------------------------------------------------------------------------- the map, frame by frame
def capture(a) -> dict:
    import yaml
    from eval.benchmarks.maps import keep_rows
    from sgn.data.base import open_sequence, root, set_roots
    from sgn.data.cache import CachedSequence, find
    from sgn.mapping import SceneMapper, load_config
    from sgn.structure import Structure, load_config as load_structure
    from sgn.tracking import load_config as load_tracking, track_sequence
    set_roots(**(yaml.safe_load(open("configs/pipeline.yaml")).get("paths") or {}))
    seq, cache = open_sequence(a.sequence), CachedSequence(a.cache or find("data/cache", a.sequence))
    if a.cache:
        keep_rows(a.cache, cache)
    st = Structure(load_structure("configs/structure.yaml"), getattr(seq, "up", (0, 0, 1)))
    new, now, snaps = SceneMapper(load_config("configs/mapping.yaml"), st), {}, []

    def frames():
        for frame, dets, rows in cache:
            now.update(frame=frame, dets=dets)
            yield frame, dets, rows

    def after(ids, trk):
        f = now["frame"]
        h, w = f.shape
        m = np.stack([np.unpackbits(d.mask_q)[:h * w].reshape(h, w) for d in now["dets"]]).astype(bool) if ids else None
        d, full = seq.depth(int(cache.frames[f.index])), None
        if m is not None:
            y, x = np.minimum(np.arange(d.shape[0]) // f.q, h - 1), np.minimum(np.arange(d.shape[1]) // f.q, w - 1)
            full = m.any(0)[y][:, x]
        st.frame(d, f.K, f.c2w, full)
        new.step(f.K, f.c2w, m, ids, trk.mem)
        s = {"frame": int(cache.frames[f.index]), "walls": [], "floor": None, "left": [], "grid": None}
        s["obj"] = [(n.tid, n.hits, float(n.vox.s), n.vox.keys[new._shown(n)].copy()) for n in new.nodes if n.state != 2 and len(n.V)]
        for x in st.surfaces.values():
            if x.kind == "wall":
                s["walls"].append((x.point((np.argwhere(x.score > 0) + x.lo) * x.cell).astype(np.float32), x.u, x.n, x.cell))
        s["left"] = [(float(v.s), v.keys[v.cnt >= 2].copy()) for v in new.left.values()]
        s["kb"] = sum(v for k, v in new.bytes().items() if k != "objects") / 1e3
        try:
            g = new.map().grid
            s["grid"] = (g.state, g.owner, g.origin, g.resolution, g.floor_z)
        except ValueError:
            pass
        snaps.append(s)
    pred, trk = track_sequence(frames(), load_tracking("configs/tracking.yaml", device="cuda"), len(cache.gt_id), after_step=after)
    names = {}
    if a.names:
        run = np.load(Path(a.names).parent / "tracks.npz", allow_pickle=True)["track_id"]
        mine = np.asarray(pred)[np.concatenate([np.asarray(r, int) for r in cache.rows])]
        if not np.array_equal(run, mine):
            raise SystemExit(f"--names: that run has other tracks ({len(run)} detections, {len(mine)} here)")
        names = {trk.mem.resolve(int(k)): (v["name"], int(v["frame"])) for k, v in json.load(open(a.names))["names"].items()}
    room = new.map()
    start = room.camera
    if a.sequence.startswith("replica:"):                               # where the robot starts in the simulator
        scene = root("replica") / "isaac" / a.sequence.split(":")[1] / "scene.json"
        start = np.array([*json.load(open(scene))["spawn"], room.grid.floor_z]) @ room.grid.R
    T = np.stack([seq.pose(i) for i in range(seq.n_frames)]).astype(float)
    T[:, :3] = st.R @ T[:, :3]
    return dict(sequence=a.sequence, snaps=snaps, names=names, room=room, start=start, K=np.asarray(seq.K, float), R=st.R, poses=T)


# -------------------------------------------------------------------------------------------------------- quads of one state
def color(tid: int) -> np.ndarray:
    h = tid * 0.61803 % 1
    h = h if not 0.04 < h < 0.13 else h + 0.45                          # orange is the leftovers'
    return np.array(colorsys.hsv_to_rgb(h, 0.55 + 0.2 * (tid % 3) / 2, 0.95 - 0.12 * (tid % 2))) * 255


def cubes(keys, s, R, col):
    """Outer faces of voxels: (origin, u, v, normal, colour)."""
    if not len(keys):
        return []
    k, out, E = keys.astype(np.int64), [], np.eye(3)
    code = lambda q: ((q + 100000) * [1 << 40, 1 << 20, 1]).sum(1)
    have = code(k)
    for ax in range(3):
        for sign in (-1, 1):
            q = k[~np.isin(code(k + sign * E[ax].astype(int)), have)]
            n = sign * E[ax]
            o = (q + (E[ax] if sign > 0 else 0)) * s
            u, v, nn = R @ E[(ax + 1) % 3] * s, R @ E[(ax + 2) % 3] * s, R @ n
            light = 0.80 + 0.20 * nn[2] + 0.07 * nn[0] - 0.05 * nn[1]
            out.append((o @ R.T, u, v, nn, np.clip(col * light, 0, 255), 1.0))
    return out


def quads(s, R):
    parts = []
    for p, u, n, c in s["walls"]:
        light = 0.86 + 0.14 * abs(n[0]) - 0.08 * (n[1] > 0)
        parts.append((p, u * c, np.array([0, 0, c]), n, np.array(WALL_C) * light, 0.0))
    if s["grid"] is not None:
        state, _, lo, r, z = s["grid"]
        for val, col, dz in ((0, FREE_C, 0.0), (1, FLOOR_C, 0.0)):
            i = np.argwhere(state == val)
            o = np.column_stack([i * r + lo, np.full(len(i), z + dz)])
            parts.append((o, np.array([r, 0, 0]), np.array([0, r, 0]), np.array([0, 0, 1.0]), np.array(col, float), 0.0))
    for size, keys in s["left"]:
        parts += cubes(keys, size, np.eye(3), np.array(LEFT_C, float))
    for tid, _, size, keys in s["obj"]:
        parts += cubes(keys, size, R, color(tid))
    parts = [x for x in parts if len(x[0])]
    k = [len(x[0]) for x in parts]
    f = lambda j: np.repeat([np.asarray(x[j], float) for x in parts], k, 0)
    return np.concatenate([x[0] for x in parts]), f(1), f(2), f(3), f(4), np.repeat([x[5] for x in parts], k)


def render(Q, T, f, w, h, ss=2):
    """Picture of the quads from pose T (camera to levelled); those facing away are left out, so walls never hide a room."""
    o, u, v, n, col, edge = Q
    m = ((T[:3, 3] - o) * n).sum(1) > 0
    q = np.concatenate([(o[m] - T[:3, 3]) @ T[:3, :3], u[m] @ T[:3, :3], v[m] @ T[:3, :3]], 1).astype(np.float32)
    w2, h2 = w * ss, h * ss
    zb, im = np.full((h2, w2), 1e9, np.float32), np.empty((h2, w2, 3), np.uint8)
    im[:] = BG
    c = np.ascontiguousarray(col[m].astype(np.uint8))
    e = (edge[m] * ss * 0.8).astype(np.float32)
    q = np.ascontiguousarray(q)
    P = lambda x: x.ctypes.data_as(ctypes.c_void_p)
    F = ctypes.c_float
    LIB.draw(len(q), P(q), P(c), P(e), F(f * ss), F(w2 / 2), F(h2 / 2), w2, h2, P(zb), P(im))
    return cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA)


# -------------------------------------------------------------------------------------------------------- one video frame
def look(center, dist, az, el):
    d = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    z = -d
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = np.stack([x, np.cross(z, x), z], 1), center + dist * d
    return T


def project(p, T, f, w, h):
    q = (np.atleast_2d(p) - T[:3, 3]) @ T[:3, :3]
    return q[:, :2] / np.maximum(q[:, 2:], 0.05) * f + [w / 2, h / 2]


def font(size, bold=False):
    return ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/DejaVuSans{'-Bold' if bold else ''}.ttf", size)


def setup(d):
    global LIB, D
    cv2.setNumThreads(1)
    D = d
    LIB = ctypes.CDLL(d["lib"])


def view(D):
    """Centre of the final map, and points of it that the view from above has to hold."""
    s = D["snaps"][-1]
    P = np.concatenate([w[0] for w in s["walls"]] + [(k + 0.5) * z @ D["R"].T for _, h, z, k in s["obj"] if h > 1])
    lo, hi = np.percentile(P, 0.5, 0), np.percentile(P, 99.5, 0)
    return (lo + hi) / 2, P[((P >= lo) & (P <= hi)).all(1)][::7]


def label_boxes(dr, items, w, h):
    used, ft = [], font(17)
    for (x, y), text, col in items:
        l, t, r, b = dr.textbbox((0, 0), text, font=ft)
        bw, bh = r + 14, 26
        x, y = x - bw / 2, y - bh - 12
        if x < 4 or y < 70 or x + bw > w - 4 or y + bh > h - 60 or any(x < u[2] + 4 and x + bw > u[0] - 4 and y < u[3] + 4 and y + bh > u[1] - 4 for u in used):
            continue
        used.append((x, y, x + bw, y + bh))
        dr.line([x + bw / 2, y + bh, x + bw / 2, y + bh + 12], fill=col, width=2)
        dr.rounded_rectangle(used[-1], 5, fill=(14, 16, 22), outline=col, width=2)
        dr.text((x + 7, y + 3), text, font=ft, fill=(240, 240, 240))


def frame(job):
    k, i, grow = job                                    # video frame, source frame, share of the path shown (-1: none)
    s = [x for x in D["snaps"] if x["frame"] <= i][-1]
    Q, mw = quads(s, D["R"]), W - SIDE
    f = 1.55 * H
    az, el = np.radians(D["az"] + 150 * k / D["total"]), np.radians(52)
    T = look(D["center"], D["dist"], az, el)
    im = Image.fromarray(render(Q, T, f, mw, H))
    dr = ImageDraw.Draw(im)
    P = lambda p: [tuple(x) for x in project(p, T, f, mw, H)]
    cam = D["poses"][i]
    trail = D["poses"][max(0, i - 400):i + 1:4, :3, 3]
    if grow < 0:
        if len(trail) > 1:
            dr.line(P(trail), fill=(90, 210, 255), width=2)
        a, b = D["K"][0, 2] / D["K"][0, 0] * 0.5, D["K"][1, 2] / D["K"][1, 1] * 0.5
        c = np.array([[0, 0, 0], [-a, -b, .5], [a, -b, .5], [a, b, .5], [-a, b, .5]]) @ cam[:3, :3].T + cam[:3, 3]
        c = P(c)
        for x, y in ((0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (2, 3), (3, 4), (4, 1)):
            dr.line([c[x], c[y]], fill=(90, 210, 255), width=3)
    way = None
    if grow >= 0:
        w0 = D["path"]
        L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(w0, axis=0), axis=1))]
        t = np.linspace(0, L[-1] * max(grow, 1e-3), 80)
        way = np.column_stack([np.interp(t, L, w0[:, j]) for j in range(3)]) + [0, 0, 0.03]
        dr.line(P(way), fill=(225, 30, 60), width=6, joint="curve")
        ring = np.array([[np.cos(x), np.sin(x), 0] for x in np.linspace(0, 2 * np.pi, 40)]) * 0.30
        dr.polygon(P(ring + way[-1]), outline=(225, 30, 60), fill=(255, 190, 200), width=3)
    items = []
    for tid, hits, size, keys in s["obj"]:
        if tid in D["names"] and D["names"][tid][1] <= D["index"][s["frame"]] and len(keys) and hits > 2:
            p = (keys + 0.5) * size @ D["R"].T
            q = np.array([*np.median(p[:, :2], 0), p[:, 2].max()])
            items.append((len(keys) * size ** 2 + 1e3 * (tid == D["to"] and grow >= 0), P(q)[0], D["names"][tid][0], tuple(color(tid).astype(int))))
    if grow >= 0:
        items = [x for x in items if x[0] >= 1e3]
    items.sort(key=lambda x: -x[0])
    label_boxes(dr, [x[1:] for x in items[:16]], mw, H)
    dr.text((24, 18), "One map: flat walls + adaptive voxels", font=font(28, True), fill=(245, 245, 245))
    n = sum(len(x[3]) for x in s["obj"]), sum(len(x[1]) for x in s["left"])
    dr.text((24, 54), f"{len(s['obj'])} objects, {n[0]:,} voxels   |   {n[1]:,} leftover voxels   |   walls, leftovers and floor: {s['kb']:.0f} KB",
            font=font(18), fill=(185, 192, 205))
    x = 24
    for col, text in ((WALL_C, "wall (flat)"), (color(0), "object (one colour each)"), (LEFT_C, "leftover: solid, not identified"), (FREE_C, "free floor")):
        col = tuple(int(c) for c in col)
        dr.rectangle([x, H - 40, x + 18, H - 22], fill=col)
        dr.text((x + 26, H - 42), text, font=font(18), fill=(225, 228, 235))
        x += 26 + int(dr.textlength(text, font=font(18))) + 34
    out = Image.new("RGB", (W, H), (10, 12, 17))
    out.paste(im, (SIDE, 0))

    # left: camera image, the map from the same place, the floor map
    dr, pw, ph = ImageDraw.Draw(out), SIDE - 20, 304
    rgb = np.asarray(D["rgb"](i))
    h, w = rgb.shape[:2]
    kz = pw / w
    a = cv2.resize(rgb, (pw, round(h * kz)), interpolation=cv2.INTER_AREA)
    top = (a.shape[0] - ph) // 2
    b = render(Q, cam, D["K"][0, 0] * kz, pw, a.shape[0])
    y = 34
    for text, x in (("Camera", a), ("The map, from the same place", b)):
        dr.text((12, y - 26), text, font=font(17, True), fill=(225, 228, 235))
        out.paste(Image.fromarray(x[top:top + ph]), (10, y))
        y += ph + 36
    dr.text((12, y - 26), "2D floor map for A*", font=font(17, True), fill=(225, 228, 235))
    ph = H - y - 10
    lo, hi = D["box2"]
    k2 = min(pw / (hi - lo)[0], ph / (hi - lo)[1])
    off = np.array([10 + (pw - (hi - lo)[0] * k2) / 2, y + (ph - (hi - lo)[1] * k2) / 2])
    px = lambda p: [tuple(q) for q in np.column_stack([off[0] + (p[:, 0] - lo[0]) * k2, off[1] + (hi[1] - p[:, 1]) * k2])]
    dr.rectangle([10, y, 10 + pw, y + ph], fill=(70, 74, 84))
    if s["grid"] is not None:
        state, owner, g0, r, _ = s["grid"]
        a = np.zeros(state.shape + (4,), np.uint8)
        a[state == 0] = (*FREE_C, 255)
        a[state == 1] = (25, 27, 34, 255)
        for t in np.unique(owner[(state == 1) & (owner >= 0)]):
            a[(state == 1) & (owner == t)] = (*color(int(t)).astype(int), 255)
        a = Image.fromarray(a.transpose(1, 0, 2)[::-1])
        p0 = px(np.array([[g0[0], g0[1] + state.shape[1] * r]]))[0]
        a = a.resize((max(1, round(state.shape[0] * r * k2)), max(1, round(state.shape[1] * r * k2))), Image.NEAREST)
        t = Image.new("RGBA", (W, H))
        t.paste(a, (round(p0[0]), round(p0[1])))
        t = t.crop((10, y, 10 + pw, y + ph))
        out.paste(t, (10, y), t)
    if way is not None:
        dr.line(px(way), fill=(225, 30, 60), width=4)
        c = px(way[-1:])[0]
        dr.ellipse([c[0] - .3 * k2, c[1] - .3 * k2, c[0] + .3 * k2, c[1] + .3 * k2], outline=(225, 30, 60), width=3)
    else:
        z = cam[:3, 2] / max(np.linalg.norm(cam[:2, 2]), 1e-6)
        n, c = np.array([-z[1], z[0], 0]), cam[:3, 3]
        dr.polygon(px(np.stack([c + z * .3, c - z * .15 + n * .17, c - z * .15 - n * .17])), fill=(0, 140, 220))
    return np.asarray(out).tobytes()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("sequence")
    ap.add_argument("--cache")
    ap.add_argument("--names")
    ap.add_argument("--to", type=int)
    ap.add_argument("--step", type=int, default=1, help="source frames per video frame")
    ap.add_argument("--azimuth", type=float, default=-120, help="where the turning view starts (degrees)")
    ap.add_argument("--state", help="keep the captured map states here, and use them if the file exists")
    ap.add_argument("--stills", help="only these video frames, as PNGs beside --out (comma separated)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.state and Path(a.state).exists():
        d = pickle.load(open(a.state, "rb"))
    else:
        d = capture(a)
        if a.state:
            pickle.dump(d, open(a.state, "wb"))
    import yaml
    from sgn.data.base import open_sequence, set_roots
    set_roots(**(yaml.safe_load(open("configs/pipeline.yaml")).get("paths") or {}))
    tmp = tempfile.mkdtemp()
    Path(tmp, "d.c").write_text(C_SRC)
    subprocess.run(["gcc", "-O3", "-march=native", "-ffast-math", "-shared", "-fPIC", "-o", tmp + "/d.so", tmp + "/d.c", "-lm"], check=True)
    d["lib"], d["rgb"], d["az"] = tmp + "/d.so", open_sequence(a.sequence).rgb, a.azimuth
    d["index"] = {s["frame"]: j for j, s in enumerate(d["snaps"])}
    d["to"], d["path"] = a.to, None
    if a.to is not None:
        from sgn.navigation import Planner, load_config as load_navigation
        p = Planner(d["room"], load_navigation("configs/navigation.yaml")).to_object(d["start"], a.to)
        d["path"] = d["room"].grid.levelled(p.waypoints)
        print(f"path of {p.length_m:.2f} m to {a.to} {d['names'].get(a.to)}")
    d["center"], pts = view(d)
    n = len(d["poses"])
    jobs = [(i, -1) for i in range(d["snaps"][0]["frame"], n, a.step)]
    if d["path"] is not None:
        jobs += [(n - 1, min(1, j / (3.5 * FPS))) for j in range(int(5.5 * FPS))]
    else:
        jobs += [(n - 1, -1)] * (2 * FPS)
    jobs = [(k, *j) for k, j in enumerate(jobs)]
    d["total"] = len(jobs)
    d["dist"] = 3.0
    off = lambda z: np.abs(project(pts, look(d["center"], d["dist"], z, np.radians(52)), 1.55 * H, W - SIDE, H) - [(W - SIDE) / 2, H / 2]).max(0)
    while any((off(z) > [0.48 * (W - SIDE), 0.43 * H]).any() for z in np.radians(a.azimuth + np.arange(0, 151, 10))):
        d["dist"] += 0.2
    g = d["snaps"][-1]["grid"]
    c = np.argwhere(g[0] >= 0) * g[3] + g[2]
    d["box2"] = c.min(0) - 0.2, c.max(0) + 0.25
    if a.stills:
        setup(d)
        for k in map(int, a.stills.split(",")):
            Image.frombytes("RGB", (W, H), frame(jobs[k])).save(Path(a.out).with_suffix("").as_posix() + f"_{k:04d}.png")
        return
    enc = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                            "-c:v", "libx264", "-crf", "20", "-preset", "medium", "-pix_fmt", "yuv420p", "-movflags", "+faststart", a.out], stdin=subprocess.PIPE)
    with Pool(a.workers, setup, (d,)) as pool:
        for x in pool.imap(frame, jobs, chunksize=4):
            enc.stdin.write(x)
    enc.stdin.close()
    if enc.wait():
        raise SystemExit("ffmpeg failed")
    print(len(jobs), "frames", a.out)


if __name__ == "__main__":
    main()
