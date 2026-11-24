"""对 multi_blend_v2 的融合概率做类别先验/每类 bias 校准，并做交叉验证估计真实增益。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
SEED = 42


def bal(y, p):
    return balanced_accuracy_score(y, p.argmax(1))


def bias_fit(P, y, passes=3):
    """坐标上升：每类乘一个 bias，最大化 balanced accuracy。"""
    b = np.ones(P.shape[1])
    best = bal(y, P)
    for _ in range(passes):
        for c in range(P.shape[1]):
            for v in [0.7, 0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2, 1.4]:
                bb = b.copy(); bb[c] = v
                s = bal(y, P * bb[None, :])
                if s > best:
                    best, b = s, bb
    return b, best


def main():
    d = np.load(ROOT / "outputs" / "multi_blend_v2.npz")
    y = d["y"]; keys = list(d["keys"]); w = d["w"]
    L = np.stack([np.log(d[k] + 1e-9) for k in keys], axis=0)
    P = np.exp((w[:, None, None] * L).sum(0))
    print("raw", round(bal(y, P), 4), "weights", dict(zip(keys, np.round(w, 3))))

    col = P.sum(0)
    print("\n=== 先验校正 ===")
    for tau in [0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0]:
        print(tau, round(bal(y, P / (col ** tau)[None, :]), 4))

    print("\n=== 每类 bias（OOF 上拟合，可能过拟合）===")
    b, s = bias_fit(P, y)
    print("OOF", round(s, 4), "bias", np.round(b, 2))

    print("\n=== 交叉验证估计 bias 增益 ===")
    df = pd.read_csv(ROOT / "data" / "train.csv")
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    pred = np.empty(len(y), dtype=int)
    for tr, va in sgkf.split(P, y, groups=df["prompt_id"]):
        b, _ = bias_fit(P[tr], y[tr], passes=2)
        pred[va] = (P[va] * b[None, :]).argmax(1)
    print("CV bias", round(balanced_accuracy_score(y, pred), 4))


if __name__ == "__main__":
    main()
