"""在 log 融合基础上继续调：权重、类别先验校正、Sinkhorn。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]


def bal(y, p):
    return balanced_accuracy_score(y, p.argmax(1))


def sinkhorn(P, iters=30):
    Q = P.copy()
    n, c = Q.shape
    target = n / c
    for _ in range(iters):
        Q /= Q.sum(axis=1, keepdims=True) + 1e-12
        Q /= (Q.sum(axis=0, keepdims=True) / target) + 1e-12
    return Q


def main():
    d = np.load(ROOT / "outputs" / "blend_probs.npz")
    y, ps, pe = d["y"], d["sparse"], d["emb"]

    print("=== log 融合权重 ===")
    best = (0, 0)
    for w in np.arange(0.50, 0.901, 0.02):
        p = np.exp(w * np.log(ps + 1e-9) + (1 - w) * np.log(pe + 1e-9))
        s = bal(y, p)
        if s > best[0]:
            best = (s, w)
        print(f"{w:.2f}: {s:.4f}")
    print("best", best)
    w = best[1]
    P = np.exp(w * np.log(ps + 1e-9) + (1 - w) * np.log(pe + 1e-9))

    print("\n=== 类别先验校正 p / colsum^tau ===")
    col = P.sum(0)
    for tau in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]:
        Q = P / (col ** tau)[None, :]
        print(f"tau={tau}: {bal(y, Q):.4f}")

    print("\n=== Sinkhorn on log blend ===")
    print("raw", round(bal(y, P), 4), "sinkhorn", round(bal(y, sinkhorn(P)), 4))


if __name__ == "__main__":
    main()
