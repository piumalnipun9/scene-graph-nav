"""The scene graph seen from above: objects as boxes with their names, an arrow to what each one is on, gone ones dashed grey."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .graph import GONE

COLORS = {"on": (30, 110, 200), "in": (150, 80, 190), "mounted_on": (200, 110, 20), "near": (150, 150, 150)}


def draw(g, room_file=None, width: int = 1100):
    from PIL import Image, ImageDraw
    obj = [n for n in g.nodes.values() if n.center is not None and n.label not in ("floor", "ceiling")]
    R, room = np.eye(3), None
    if room_file is not None and Path(room_file).exists():
        z = np.load(room_file)
        R, room = z["R"], (z["state2d"], z["origin2d"], float(z["resolution"]))
    at = {n.id: (R @ np.array(n.center))[:2] for n in obj}
    half = {n.id: np.maximum(np.abs(R) @ np.array(n.size) / 2, 0.03)[:2] for n in obj}
    if room is not None:
        lo, hi = room[1], room[1] + np.array(room[0].shape) * room[2]
    elif obj:
        lo = np.min([at[i] - half[i] for i in at], 0) - 0.5
        hi = np.max([at[i] + half[i] for i in at], 0) + 0.5
    else:
        lo, hi = np.zeros(2), np.ones(2)
    k = width / (hi - lo)[0]
    size = (width, int(np.ceil((hi - lo)[1] * k)))
    im = Image.new("RGB", size, (255, 255, 255))
    if room is not None:
        a = np.full(room[0].shape + (3,), 225, np.uint8)
        a[room[0] == 0], a[room[0] == 1] = 255, 185
        im = Image.fromarray(a.transpose(1, 0, 2)[::-1]).resize(size, Image.NEAREST)
    d = ImageDraw.Draw(im)
    px = lambda p: (float((p[0] - lo[0]) * k), float(size[1] - (p[1] - lo[1]) * k))
    for n in sorted(obj, key=lambda n: -float(np.prod(half[n.id]))):
        (x0, y1), (x1, y0) = px(at[n.id] - half[n.id]), px(at[n.id] + half[n.id])
        d.rectangle([x0, y0, x1, y1], outline=(190, 60, 60) if n.state == GONE else (60, 60, 60), width=2)
    for e in g.edges:
        if e.subject in at and e.object in at:
            a, b = px(at[e.subject]), px(at[e.object])
            d.line([a, b], fill=COLORS[e.relation], width=1 if e.relation == "near" else 3)
            if e.relation != "near":
                d.ellipse([a[0] - 4, a[1] - 4, a[0] + 4, a[1] + 4], fill=COLORS[e.relation])
    taken = []                                      # labels keep clear of each other
    for n in sorted(obj, key=lambda n: -at[n.id][1]):
        text = f"{n.name} [{n.id}]" + (" gone" if n.state == GONE else "")
        w = d.textlength(text)
        x, y = px(at[n.id])
        x = min(max(x - w / 2, 2), size[0] - w - 2)
        while any(abs(y - v) < 12 and x < u + m and u < x + w for u, v, m in taken):
            y += 12
        taken.append((x, y, w))
        d.rectangle([x - 1, y, x + w + 1, y + 11], fill=(255, 255, 255))
        d.text((x, y), text, fill=(190, 60, 60) if n.state == GONE else (0, 0, 0))
    return im
