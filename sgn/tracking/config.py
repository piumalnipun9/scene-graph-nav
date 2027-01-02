"""Every setting of the 3D tracker in one place.

The defaults are the configuration evaluated on the 8 ground-truth episodes (docs/results.md): mean IDF1 0.959,
137 identity switches. configs/tracking.yaml holds the same values; load_config() reads it. Each group below matches one stage of the tracker; see the module named in its docstring.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ShapeConfig:
    """Per-object voxel model (geometry/voxels.py, memory.py)."""
    max_cells: int = 512            # at most this many occupied voxels per object; cells grow with the object
    min_cell_m: float = 0.01        # smallest voxel: depth noise is ~1 cm, finer cells would only track noise
    min_fit_spacing_m: float = 0.02  # shape fits are measured in units of max(cell spacing, this)
    clean_views: bool = True        # add only a view's main point clusters (drops mask-edge strips on the background)


@dataclass
class LifecycleConfig:
    """Node states and existence (memory.py): tentative -> confirmed -> dormant."""
    confirm_hits: int = 2           # matches needed before a tentative node is confirmed
    r_init: float = 0.5             # existence of a new node
    r_hit: float = 0.35             # existence gained per match
    r_miss_factor: float = 0.6      # existence kept per miss (should be visible, not matched, not seen by presence check)
    r_dormant: float = 0.1          # below this: confirmed -> dormant, tentative -> deleted
    bank_size: int = 8              # appearance embeddings kept per node (DINO and SigLIP banks)
    views: int = 32                 # different-looking views kept per node for its whole life (rematch.py); 0 = none
    same_view: float = 0.95         # a view this alike (cosine) to a kept one is not added
    seen_frames: int = 60           # frames remembered per node (two nodes matched in one frame are two objects)
    move_jump_m: float = 0.5        # a match whose centre jumped more than max(this, move_jump_rel x size) ...
    move_jump_rel: float = 0.75
    move_fit: float = 1.5           # ... and whose points do not fit the model: the object moved, restart its shape


@dataclass
class ScoreConfig:
    """Detection-to-node score (association/scoring.py)."""
    new_threshold: float = 0.3      # score of the "new object" option: a pair must beat it to match
    sig_weight: float = 0.0         # appearance = (1 - w) x DINO cosine + w x SigLIP cosine (best over the node's banks)
    gate_dist_m: float = 1.0        # "same place" pairs: centroids within this, or the view fits the node's shape ...
    gate_fit: float = 1.0           # ... with relative fit below this (big objects seen as a sliver)
    reloc_app: float = 0.7          # "relocated" pairs (dormant nodes only): appearance at least this,
    reloc_fit: float = 1.0          # aligned shape fit at most this,
    reloc_size: float = 1.0         # size difference (sum of |log extent ratio|) at most this


@dataclass
class RelocationConfig:
    """Second pass for detections left unmatched (association/relocation.py)."""
    enabled: bool = True
    app: float = 0.62               # appearance needed for a node whose old place is known to be empty
    fit: float = 1.5                # aligned shape fit at most this
    size: float = 1.5               # size difference at most this
    top: int = 8                    # candidates per detection, by appearance


@dataclass
class PresenceConfig:
    """Is an undetected node that should be visible still there? (association/presence.py)"""
    enabled: bool = True
    cos: float = 0.5                # pooled features inside its projected outline vs its reference
    on_surface: float = 0.5         # share of its visible voxels lying on the observed depth
    behind: float = 0.5             # at most this share of them may have the observed surface > 5 cm behind; 1 = not checked


@dataclass
class MergeConfig:
    """Track merging (merging.py)."""
    moved: bool = True              # moved objects' new tracks, the earlier way; used only if rematch is off
    moved_app: float = 0.5
    moved_fit: float = 1.0
    moved_size: float = 1.0
    moved_margin: float = 0.03      # the pair must beat both sides' next-best candidate by this much
    moved_retry_frames: int = 10    # every this many frames, every dormant node is compared again
    same_place: bool = True         # two active nodes on one object (a split): merged
    same_place_app: float = 0.7
    same_place_dist_m: float = 0.5  # centroids within max(this, same_place_dist_rel x size)
    same_place_dist_rel: float = 0.5
    same_place_size: float = 1.5
    same_place_fit: float = 1.5


@dataclass
class RematchConfig:
    """Is a new track an object known from before, whose old place was seen empty? (rematch.py)"""
    enabled: bool = True            # replaces the `moved` merges of MergeConfig
    min_hits: int = 5               # views of the new track before it is compared
    every: int = 10                 # frames between two comparisons
    size: float = 1.4               # size difference at most this
    shape: float = 1.5              # two-way shape distance at most this
    limit: float = 0.62             # score needed
    margin: float = 0.05            # the pair must beat both sides' next-best candidate by this much
    top: int = 4                    # candidates per new track whose shape is compared


@dataclass
class PartsConfig:
    """Copies and pieces of one object become one node, also if they were detected in one image (parts.py)."""
    enabled: bool = True
    every: int = 5                  # frames between two looks
    min_inside: int = 2             # a piece: its mask lay inside the other's in at least so many frames ...
    inside: float = 0.5             # ... in this share of the frames that show both,
    inside_hits: float = 0.3        # and of the smaller one's detections; it
    hits: float = 1.0               # was detected at most this many times as often as the other,
    room: float = -2.0              # which does not look like wall, floor or ceiling (Node.room), unless the piece does more so;
    share: float = 0.6              # this share of its voxels lies on the other,
    piece_app: float = 0.6          # and the two look this much alike (best pair of views)
    same_min: float = 0.4           # a copy: each one's voxels lie on the other, at least this share ...
    same_max: float = 0.5           # ... and this much for one of them,
    same_app: float = 0.75          # they look this much alike,
    alike: float = 0.9              # (or nearly the same, and the smaller one lies on the other with
    alike_share: float = 0.9        # this share of its voxels,)
    together: float = 0.3           # and were detected side by side in at most this share of the detections
    known: float = 0.8              # a detection this much like a piece joined before, inside the whole, is the whole's
    looks: int = 16                 # looks of its pieces kept per object
    cover_app: float = 0.78         # a fragment: never detected in one image with the other, looks this much like it
    cover_share: float = 0.95       # and this share of its voxels lies on it
    hold_hits: int = 6              # a node detected at most this often and lying on a larger one is held back (Parts.held): it
    hold_share: float = 0.9         # may be a stray outline. This share of its voxels on the other; hold_hits 0 = off
    hold_size: float = 0.25         # only if it is at least this large next to the other (a book on a shelf is not), or its mask
    hold_inside: int = 1            # lay inside the other's in this many frames


@dataclass
class TrackerConfig:
    shape: ShapeConfig = field(default_factory=ShapeConfig)
    life: LifecycleConfig = field(default_factory=LifecycleConfig)
    score: ScoreConfig = field(default_factory=ScoreConfig)
    reloc: RelocationConfig = field(default_factory=RelocationConfig)
    presence: PresenceConfig = field(default_factory=PresenceConfig)
    merge: MergeConfig = field(default_factory=MergeConfig)
    rematch: RematchConfig = field(default_factory=RematchConfig)
    parts: PartsConfig = field(default_factory=PartsConfig)
    device: str = "cuda"            # batched geometry (shape fit, alignment) on this device; "cpu" uses NumPy


def _fill(dc, values: dict):
    for k, v in (values or {}).items():
        if not hasattr(dc, k):
            raise KeyError(f"{type(dc).__name__} has no setting '{k}'")
        cur = getattr(dc, k)
        if hasattr(cur, "__dataclass_fields__"):
            _fill(cur, v)
        else:
            setattr(dc, k, type(cur)(v) if cur is not None and not isinstance(cur, bool) else v)
    return dc


def load_config(path: str | None = None, **overrides) -> TrackerConfig:
    """TrackerConfig from a YAML file (configs/tracking.yaml layout: one section per group), then keyword overrides."""
    cfg = TrackerConfig()
    if path:
        import yaml
        _fill(cfg, yaml.safe_load(open(path)) or {})
    return _fill(cfg, overrides)


def suit_masks(cfg: TrackerConfig, backend: str) -> TrackerConfig:
    """Settings that depend on where the masks come from. YOLOE's own are too rough to tell a piece from a neighbour: with them
    parts.py joined different objects (docs/results.md), so it is off."""
    if backend == "yoloe":
        cfg.parts.enabled = False
    return cfg
