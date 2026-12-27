"""Core helpers (no data, no GPU)."""
import numpy as np

from sgn.core.camera import backproject, project_points
from sgn.core.registry import Registry


def test_backproject_then_project():
    K = np.array([[500.0, 0, 320], [0, 500, 240], [0, 0, 1]])
    c2w = np.eye(4); c2w[:3, 3] = [1, 2, 0.5]
    depth = np.full((480, 640), 2.0, np.float32)
    mask = np.zeros((480, 640), bool); mask[100:104, 200:204] = True
    P = backproject(depth, K, c2w, mask)
    u, v, inimg, vis = project_points(P, c2w, K, depth[::4, ::4].astype(np.float16), 4)
    assert inimg.all() and vis.all()
    assert set(u.tolist()) == {50} and set(v.tolist()) == {25}


def test_registry():
    R = Registry("thing")

    @R.register("a")
    class A:
        def __init__(self, x):
            self.x = x
    assert R.build("a", 3).x == 3 and R.names() == ["a"]


def test_ahead_keeps_order_and_passes_errors_on():
    from sgn.utils.ahead import ahead
    assert list(ahead(iter(range(50)))) == list(range(50))

    def broken():
        yield 1
        raise ValueError("no")
    it = ahead(broken())
    assert next(it) == 1
    try:
        next(it)
        assert False
    except ValueError:
        pass


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("ok", k)
