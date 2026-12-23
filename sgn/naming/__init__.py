"""Object names for scene-graph nodes: one short phrase per track ("red ceramic mug"), from its best view.

SmolDAM (https://github.com/piumalnipun9/SmolDAM, weights piumalnipun/SmolDAM on Hugging Face): a 256M captioner that
takes an image and one object's mask. Each track is named once from its best view, again only when a clearly better
view comes along, so naming costs a few forward passes per new object, not one per frame.

  config.py   NamingConfig, load_config (configs/naming.yaml)
  views.py    how good a view of an object is (size, cut by the image border) and the rules for naming / renaming
  text.py     text read from signs is kept only when the model is sure of it
  namer.py    SmolDAM in batches (torch)
  stage.py    NamingStage: the pipeline stage (main.py)
Needs `smoldam` on the path (configs/naming.yaml: smoldam_src).
"""
__all__ = ["NamingStage", "NamingConfig", "load_config"]


def __getattr__(name):
    if name in ("NamingConfig", "load_config"):
        from . import config
        return getattr(config, name)
    if name == "NamingStage":
        from .stage import NamingStage
        return NamingStage
    raise AttributeError(name)
