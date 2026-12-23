"""SmolDAM as a batch captioner: (image, mask, detector label) -> phrase with confidence."""
from __future__ import annotations

import os
import sys

import numpy as np
import torch

from .config import NamingConfig
from .text import clean


class Namer:
    def __init__(self, cfg: NamingConfig):
        if cfg.smoldam_src:
            sys.path.insert(0, os.path.expanduser(cfg.smoldam_src))
        from smoldam.model import SmolDAM
        run = cfg.run
        if run.startswith("hf:"):
            repo, _, folder = run[3:].rpartition("/")
            self.model, self.args = SmolDAM.from_hub(repo, folder)
        else:
            self.model, self.args = SmolDAM.from_run(run)
        self.model = self.model.to(cfg.device).eval()
        self.cfg, self.dev = cfg, cfg.device
        trained = bool(self.args.get("hints"))
        if cfg.use_hint == "yes" and not trained:
            raise ValueError(f"{run} was not trained with detector labels (use_hint: yes)")
        self.hints = trained if cfg.use_hint == "auto" else cfg.use_hint == "yes"
        self.full = not self.args.get("no_full_view", False)

    def views(self, rgb: np.ndarray, mask: np.ndarray):
        """The model's input for one object: close-up and full frame, each with its mask."""
        from smoldam.data.views import make_views
        return make_views(rgb, mask, self.cfg.context, self.full)

    @torch.no_grad()
    def __call__(self, views: list, hints: list[str | None]) -> list[dict]:
        """views: [(pixels, masks)] from views(); -> [{name, conf, caption}] (the name without unsure text)."""
        from smoldam.infer import caption_batch, quote_conf
        out = []
        for i in range(0, len(views), self.cfg.batch):
            chunk = views[i:i + self.cfg.batch]
            px = torch.stack([v[0] for v in chunk]).to(self.dev)
            mk = torch.stack([v[1] for v in chunk]).to(self.dev)
            hs = hints[i:i + self.cfg.batch] if self.hints else None
            with torch.autocast("cuda", dtype=torch.float16, enabled=self.dev.startswith("cuda")):
                res = caption_batch(self.model, px, mk, hs)
            for r in res:
                out.append({"name": clean(r["caption"], quote_conf(r["tokens"]), self.cfg.min_quote_conf),
                            "caption": r["caption"], "conf": r["conf"]})
        return out
