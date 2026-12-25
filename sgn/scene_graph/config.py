"""Settings of the scene graph (configs/scene_graph.yaml)."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class SceneGraphConfig:
    min_hits: int = 2
    move_m: float = 0.15
    move_rel: float = 0.25
    geometry: bool = True
    contact_m: float = 0.06
    contact_share: float = 0.5


def load_config(path: str | None = None) -> SceneGraphConfig:
    cfg = SceneGraphConfig()
    if path:
        import yaml
        for k, v in (yaml.safe_load(open(path)) or {}).items():
            if not hasattr(cfg, k):
                raise KeyError(f"{path}: unknown scene graph setting {k!r}")
            setattr(cfg, k, v)
    return cfg
