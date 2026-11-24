"""
离线分析融合概率：权重细调、log/rank 融合、Sinkhorn、meta 分类器。
读取 experiment_blend.py 保存的 blend_probs.npz。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
SEED = 42


def bal(y, p):
    return balanced_accuracy_score(y, p.argmax(1))


def sinkhorn(P, iters=20):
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
    print("sparse", round(bal(y, ps), 4), "emb", round(bal(y, pe), 4))

    print("\n=== 权重细调 ===")
    best = (0, 0)
    for w in np.arange(0.60, 0.951, 0.02):
        s = bal(y, w * ps + (1 - w) * pe)
        print(f"{w:.2f}: {s:.4f}")
        if s > best[0]:
            best = (s, w)
    print("best", best)

    print("\n=== log / rank 融合 ===")
    for w in [0.7, 0.8, 0.9]:
        p_log = np.exp(w * np.log(ps + 1e-9) + (1 - w) * np.log(pe + 1e-9))
        p_rank = w * np.argsort(np.argsort(ps, axis=1), axis=1) + \
                 (1 - w) * np.argsort(np.argsort(pe, axis=1), axis=1)
        print(f"w={w}: log={bal(y, p_log):.4f}, rank={bal(y, p_rank):.4f}")

    print("\n=== Sinkhorn ===")
    for w in [0.7, 0.8, 0.9]:
        p = w * ps + (1 - w) * pe
        print(f"w={w}: raw={bal(y, p):.4f}, sinkhorn={bal(y, sinkhorn(p)):.4f}")

    print("\n=== meta LR on [sparse, emb] 概率 ===")
    # 用同样的 prompt 分组做 meta CV；输入是已 OOF 的 36 维概率
    import pandas as pd
    df = pd.read_csv(ROOT / "data" / "train.csv")
    X = np.hstack([ps, pe])
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof = np.empty(len(y), dtype=int)
    for tr, va in sgkf.split(X, y, groups=df["prompt_id"]):
        sc = StandardScaler().fit(X[tr])
        clf = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced")
        clf.fit(sc.transform(X[tr]), y[tr])
        oof[va] = clf.predict(sc.transform(X[va]))
    print("meta", round(balanced_accuracy_score(y, oof), 4))


if __name__ == "__main__":
    main()
