"""Train the wall / floor / ceiling check (sgn/perception/boundary.py) from the caches of eval.benchmarks.detector.

  python scripts/train_boundary.py <dir>/*.npz [--lose 0.01] [--out sgn/perception/boundary.npz]

Masks of countable objects against masks of wall, floor and ceiling (everything else is left out). Logistic regression. The
limit comes from rooms the weights were not trained on: each room is scored by a classifier trained on the others.
"""
import argparse
import re

import numpy as np
import torch


def fit(X, y):
    X, y = torch.tensor(X), torch.tensor(y, dtype=torch.float32)
    w, b = torch.zeros(X.shape[1], requires_grad=True), torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=200, line_search_fn="strong_wolfe")
    pos = (y == 0).sum() / (y == 1).sum()

    def loss():
        opt.zero_grad()
        v = torch.nn.functional.binary_cross_entropy_with_logits(10 * X @ w + b, y, pos_weight=pos) + 1e-2 * (w @ w)
        v.backward()
        return v
    opt.step(loss)
    return 10 * w.detach().numpy(), float(b.detach())


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("caches", nargs="+")
    ap.add_argument("--lose", type=float, default=0.01, help="share of objects of unseen rooms the limit may reject")
    ap.add_argument("--out", default="sgn/perception/boundary.npz")
    a = ap.parse_args()
    X, y, room = [], [], []
    for p in sorted(p for p in a.caches if not p.endswith(".gt.npz")):
        c, z = np.load(p), np.load(p.replace(".npz", ".gt.npz"))
        lab = np.where(z["what"] == "object", 0, np.where(np.isin(z["gt_class"], ["wall", "floor", "ceiling"]), 1, -1))
        f = c["mask_mean"].astype(np.float32)[lab >= 0]
        X.append(f / np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-8))
        y.append(lab[lab >= 0])
        room += [re.sub(r"_ep\d+.*|_yoloe.*", "", p.split("/")[-1])] * len(f)        # episodes of one room together
    X, y, room = np.concatenate(X), np.concatenate(y), np.array(room)
    held = np.zeros(len(y))
    for r in np.unique(room):
        w, b = fit(X[room != r], y[room != r])
        held[room == r] = X[room == r] @ w + b
    limit = float(np.quantile(held[y == 0], 1 - a.lose))
    print({"rooms": np.unique(room).tolist(), "objects": int((y == 0).sum()), "boundary": int((y == 1).sum()),
           "limit": round(limit, 3), "rejected_boundary_unseen_rooms": round(float((held[y == 1] > limit).mean()), 4)})
    w, b = fit(X, y)
    np.savez(a.out, w=w.astype(np.float32), b=np.float32(b), limit=np.float32(limit))


if __name__ == "__main__":
    main()
