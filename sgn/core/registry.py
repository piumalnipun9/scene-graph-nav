"""Name -> class registries, so configs pick implementations by name (configs/*.yaml).

    @SEGMENTERS.register("yoloe")
    class YOLOESegmenter: ...
    seg = SEGMENTERS.build("yoloe", **cfg)
"""
from __future__ import annotations


class Registry:
    def __init__(self, kind: str):
        self.kind, self._items = kind, {}

    def register(self, name: str):
        def deco(cls):
            if name in self._items:
                raise KeyError(f"{self.kind} '{name}' registered twice")
            self._items[name] = cls
            return cls
        return deco

    def build(self, name: str, *args, **kwargs):
        if name not in self._items:
            raise KeyError(f"unknown {self.kind} '{name}'; known: {sorted(self._items)}")
        return self._items[name](*args, **kwargs)

    def names(self) -> list[str]:
        return sorted(self._items)


SEGMENTERS = Registry("segmenter")
