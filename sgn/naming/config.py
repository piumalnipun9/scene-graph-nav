"""Settings of the naming stage (configs/naming.yaml)."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class NamingConfig:
    run: str = "hf:piumalnipun/SmolDAM/H_dam_v3"   # SmolDAM run: "hf:<repo>/<run folder>" or a local run folder
    smoldam_src: str = ""           # folder holding the smoldam package, when it is not installed
    use_hint: str = "auto"          # give the detector's class name to the model: auto (if it was trained with hints) | yes | no
    min_hits: int = 2               # a track is named once it has this many matched detections
    min_view: float = 2500.0        # smallest view score worth naming (see views.py)
    rename_gain: float = 1.5        # name again when a new view scores this many times the named one ...
    rename_gap: int = 15            # ... and at least this many processed frames have passed
    batch: int = 8                  # objects per forward pass
    when: str = "end"               # end: keep each track's best view, name at the end or on request | live: name while tracking
    background: bool = True         # name in a worker thread, so the tracker never waits for the captioner
    min_quote_conf: float = 0.7     # text between quotes stays in the name only when its lowest token probability is this high
    context: float = 0.3            # border around the mask in the close-up view
    device: str = "cuda"


def load_config(path: str | None = None, device: str | None = None) -> NamingConfig:
    cfg = NamingConfig()
    if path:
        import yaml
        for k, v in (yaml.safe_load(open(path)) or {}).items():
            if not hasattr(cfg, k):
                raise KeyError(f"{path}: unknown naming setting {k!r}")
            setattr(cfg, k, v)
    if device:
        cfg.device = device
    return cfg
