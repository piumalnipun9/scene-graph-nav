"""Replica: static rooms; per-pixel instance ids by looking up the habitat semantic mesh.

ReplicaSequence   the NICE-SLAM renders
RobotRecording    what a robot saw in the simulated room (sgn.live.run --record), with the same ground truth
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .base import STUFF, LabelMapSequence, root


class ReplicaMesh:
    """Which object is at a point: the nearest vertex of the habitat semantic mesh."""
    MAX_DIST = 0.03

    def __init__(self, scene: str):
        from plyfile import PlyData
        base = root("replica") / "extracted" / scene / "habitat"
        ply = PlyData.read(str(base / "mesh_semantic.ply"))
        v = ply["vertex"]
        self.xyz = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float32)
        lab = np.full(len(self.xyz), -1, np.int32)
        for idx, o in zip(ply["face"]["vertex_indices"], np.asarray(ply["face"]["object_id"], np.int32)):
            lab[idx] = o
        self.vlabel, self.tree = lab, cKDTree(self.xyz)
        info = json.load(open(base / "info_semantic.json"))
        self.up = -np.array(info.get("gravity_dir", [0, 0, -1]), float)     # some scans are tilted (room_2 by 8.7 deg)
        cls = {c["id"]: c["name"] for c in info["classes"]}
        self.nodes = {o["id"]: {"class": cls.get(o["class_id"], "undefined")} for o in info["objects"]}
        for n in self.nodes.values():
            n["kind"] = "structural" if n["class"] in STUFF else "countable"

    def labels(self, depth: np.ndarray, K: np.ndarray, c2w: np.ndarray, stride: int = 2) -> np.ndarray:
        """Object id of every pixel, -1 where there is none. c2w: into the mesh's frame."""
        H, W = depth.shape
        d = depth[::stride, ::stride]
        v, u = np.mgrid[0:H:stride, 0:W:stride].astype(np.float32)
        p = np.stack([(u - K[0, 2]) / K[0, 0] * d, (v - K[1, 2]) / K[1, 1] * d, d], -1).reshape(-1, 3)
        p = p @ c2w[:3, :3].T + c2w[:3, 3]
        ok = d.reshape(-1) > 0
        out = np.full(len(p), -1, np.int32)
        dist, nn = self.tree.query(p[ok], distance_upper_bound=self.MAX_DIST, workers=8)
        hit = np.isfinite(dist)
        sub = np.full(ok.sum(), -1, np.int32)
        sub[hit] = self.vlabel[nn[hit]]
        out[ok] = sub
        return cv2.resize(out.reshape(d.shape), (W, H), interpolation=cv2.INTER_NEAREST)


class ReplicaSequence(LabelMapSequence):
    W, H = 1200, 680
    FX = FY = 600.0
    CX, CY, DEPTH_SCALE = 599.5, 339.5, 6553.5

    def __init__(self, scene: str):
        self.scene, self.name = scene, f"replica:{scene}"
        self.seq = root("replica") / "nice_slam/Replica" / scene.replace("_", "")
        self.poses = np.loadtxt(self.seq / "traj.txt").reshape(-1, 4, 4)
        self.n_frames = len(self.poses)
        self.K = np.array([[self.FX, 0, self.CX], [0, self.FY, self.CY], [0, 0, 1]])
        self.mesh = ReplicaMesh(scene)
        self.up, self.events = self.mesh.up, []

    def rgb(self, i):
        return cv2.cvtColor(cv2.imread(str(self.seq / "results" / f"frame{i:06d}.jpg")), cv2.COLOR_BGR2RGB)

    def depth(self, i):
        d = cv2.imread(str(self.seq / "results" / f"depth{i:06d}.png"), cv2.IMREAD_UNCHANGED)
        return d.astype(np.float32) / self.DEPTH_SCALE

    def pose(self, i):
        return self.poses[i]

    def nodes(self, i):
        return self.mesh.nodes

    def labels(self, i, stride: int = 2):
        return self.mesh.labels(self.depth(i), self.K, self.poses[i], stride)


class RobotRecording(LabelMapSequence):
    """recorded:<dir>[@<scene>]. The frames a live session used; with a scene, what the simulated room has there."""

    def __init__(self, path: str, scene: str = ""):
        self.dir = Path(path)
        self.name = f"recorded:{path}" + (f"@{scene}" if scene else "")     # opens it again (the perception process does)
        z = np.load(self.dir / "poses.npz")
        self.poses, self.K, self.scale, self.up, self.events = z["c2w"], z["K"], float(z["scale"]), (0, 0, 1), []
        self.n_frames = len(self.poses)
        self.H, self.W = self.rgb(0).shape[:2]
        self.mesh = ReplicaMesh(scene) if scene else None
        if scene:
            from ..live.go_to import replica_frame
            self.to_mesh = np.linalg.inv(replica_frame(scene))

    def rgb(self, i):
        return cv2.cvtColor(cv2.imread(str(self.dir / f"{i:06d}.jpg")), cv2.COLOR_BGR2RGB)

    def depth(self, i):
        return cv2.imread(str(self.dir / f"{i:06d}.png"), cv2.IMREAD_UNCHANGED).astype(np.float32) * self.scale

    def pose(self, i):
        return self.poses[i]

    def nodes(self, i):
        return self.mesh.nodes if self.mesh else {}

    def labels(self, i, stride: int = 2):
        return self.mesh.labels(self.depth(i), self.K, self.to_mesh @ self.poses[i], stride)
