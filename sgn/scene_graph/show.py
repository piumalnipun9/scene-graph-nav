"""Print a run's scene graph, or where an object is.

  python -m sgn.scene_graph.show outputs/run
  python -m sgn.scene_graph.show outputs/run --find "green book"
"""
import argparse
from pathlib import Path

from .graph import SceneGraph


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run")
    ap.add_argument("--find")
    a = ap.parse_args()
    g = SceneGraph.load(Path(a.run) / "scene_graph.json")
    if a.find is None:
        print(g.text())
        return
    for n in g.find(a.find):
        print(f"{n.name} [{n.id}]: {g.where(n.id)}" + (f", at {n.center}" if n.center else ""))
        for x in g.log:
            if x["id"] == n.id and x["event"] != "seen":
                print("   ", g.sentence(x))


if __name__ == "__main__":
    main()
