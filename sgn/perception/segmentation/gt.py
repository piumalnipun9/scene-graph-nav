"""The sequence's own masks (data readers' object_masks): ground-truth instances, or saved detector masks."""
from __future__ import annotations

from ...core.registry import SEGMENTERS


@SEGMENTERS.register("gt")
class SequenceMasks:
    def __init__(self, sequence, min_px: int):
        self.seq, self.min_px = sequence, min_px

    def masks(self, i, rgb):
        ids, masks = self.seq.object_masks(i, min_px=self.min_px)
        nodes = self.seq.nodes(i)
        return masks, ids, [str(nodes.get(int(o), {}).get("class", "object")) for o in ids]
