"""Settings of the planner (configs/navigation.yaml)."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class NavigationConfig:
    robot_radius_m: float = 0.30
    margin_m: float = 0.30
    margin_weight: float = 3.0
    goal_slack_m: float = 0.15
    turn_radius_m: float = 0.40
    turn_extra_m: float = 0.25
    max_goal_m: float = 1.5
    max_snap_m: float = 1.0
    through_unknown: bool = False


def load_config(path: str | None = None) -> NavigationConfig:
    cfg = NavigationConfig()
    if path:
        import yaml
        for k, v in (yaml.safe_load(open(path)) or {}).items():
            if not hasattr(cfg, k):
                raise KeyError(f"{path}: unknown navigation setting {k!r}")
            setattr(cfg, k, v)
    return cfg
