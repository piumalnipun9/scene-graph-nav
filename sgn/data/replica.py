"""Replica (NICE-SLAM renders): static rooms; per-pixel instance ids by looking up the habitat semantic mesh."""
from __future__ import annotations

import json

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .base import STUFF, LabelMapSequence, root


class ReplicaSequence(LabelMapSequence):
    W, H = 1200, 680
    FX = FY = 600.0
    CX, CY, DEPTH_SCALE, MAX_DIST = 599.5, 339.5, 6553.5, 0.03

    def __init__(self, scene: str):
        from plyfile import PlyData
        self.scene, self.name = scene, f"replica:{scene}"
        self.seq = root("replica") / "nice_slam/Replica" / scene.replace("_", "")
        self.poses = np.loadtxt(self.seq / "traj.txt").reshape(-1, 4, 4)
        self.n_frames = len(self.poses)
        self.K = np.array([[self.FX, 0, self.CX], [0, self.FY, self.CY], [0, 0, 1]])
        base = root("replica") / "extracted" / scene / "habitat"
        ply = PlyData.read(str(base / "mesh_semantic.ply"))
        v = ply["vertex"]
        xyz = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float32)
        lab = np.full(len(xyz), -1, np.int32)
        for idx, o in zip(ply["face"]["vertex_indices"], np.asarray(ply["face"]["object_id"], np.int32)):
            lab[idx] = o
        self.vlabel, self.tree = lab, cKDTree(xyz)
        info = json.load(open(base / "info_semantic.json"))
        self.up = -np.array(info.get("gravity_dir", [0, 0, -1]), float)     # some scans are tilted (room_2 by 8.7 deg)
        cls = {c["id"]: c["name"] for c in info["classes"]}
        self._nodes = {o["id"]: {"class": cls.get(o["class_id"], "undefined")} for o in info["objects"]}
        for n in self._nodes.values():
            n["kind"] = "structural" if n["class"] in STUFF else "countable"
        self.events = []

    def rgb(self, i):
        return cv2.cvtColor(cv2.imread(str(self.seq / "results" / f"frame{i:06d}.jpg")), cv2.COLOR_BGR2RGB)

    def depth(self, i):
        d = cv2.imread(str(self.seq / "results" / f"depth{i:06d}.png"), cv2.IMREAD_UNCHANGED)
        return d.astype(np.float32) / self.DEPTH_SCALE

    def pose(self, i):
        return self.poses[i]

    def nodes(self, i):
        return self._nodes

    def labels(self, i, stride: int = 2):
        d = self.depth(i)[::stride, ::stride]
        v, u = np.mgrid[0:self.H:stride, 0:self.W:stride].astype(np.float32)
        p = np.stack([(u - self.CX) / self.FX * d, (v - self.CY) / self.FY * d, d], -1).reshape(-1, 3)
        c2w = self.poses[i]
        p = p @ c2w[:3, :3].T + c2w[:3, 3]
        ok = d.reshape(-1) > 0
        out = np.full(len(p), -1, np.int32)
        dist, nn = self.tree.query(p[ok], distance_upper_bound=self.MAX_DIST, workers=8)
        hit = np.isfinite(dist)
        sub = np.full(ok.sum(), -1, np.int32); sub[hit] = self.vlabel[nn[hit]]
        out[ok] = sub
        return cv2.resize(out.reshape(d.shape), (self.W, self.H), interpolation=cv2.INTER_NEAREST)
