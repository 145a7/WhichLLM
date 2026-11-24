"""在 multi_blend_v2 的组件概率上试 meta 分类器（stacking）。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
SEED = 42


def main():
    d = np.load(ROOT / "outputs" / "multi_blend_v2.npz")
    y = d["y"]; keys = list(d["keys"])
    X = np.hstack([np.log(d[k] + 1e-9) for k in keys])
    print("X", X.shape, "keys", len(keys))
    df = pd.read_csv(ROOT / "data" / "train.csv")
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    for C in [0.03, 0.1, 0.3, 1.0]:
        oof = np.empty(len(y), dtype=int)
        for tr, va in sgkf.split(X, y, groups=df["prompt_id"]):
            sc = StandardScaler().fit(X[tr])
            clf = LogisticRegression(C=C, max_iter=3000, class_weight="balanced")
            clf.fit(sc.transform(X[tr]), y[tr])
            oof[va] = clf.predict(sc.transform(X[va]))
        print(f"C={C}: {balanced_accuracy_score(y, oof):.4f}")


if __name__ == "__main__":
    main()
