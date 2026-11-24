"""
聚类组数 k 的敏感性分析。

improved.py 用 k = 样本数/18 估计 prompt 数。
隐藏测试集每题的实际回答数未必正好 18，这里在验证折上试不同 k，
看分数是否稳定、聚类纯度如何变化。
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from improved import FeatureBuilder, center_by_groups, cluster_prompts  # noqa: E402

SEED = 42
FOLDS = 5


def purity(labels, truth):
    total = 0
    for g in np.unique(labels):
        idx = labels == g
        total += pd.Series(truth[idx]).value_counts().iloc[0]
    return total / len(labels)


def main():
    df = pd.read_csv(ROOT / "data" / "train.csv")
    y = df["model"].to_numpy()
    sgkf = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    ks = [22, 26, 30, 35, 40]  # 对应每题 24.5 / 20.8 / 18 / 15.4 / 13.5 条
    scores = {k: [] for k in ks}
    purities = {k: [] for k in ks}

    for fold, (tr_idx, va_idx) in enumerate(
        sgkf.split(df["text"], y, groups=df["prompt_id"]), start=1
    ):
        t0 = time.time()
        tr = df.iloc[tr_idx].reset_index(drop=True)
        va = df.iloc[va_idx].reset_index(drop=True)
        builder = FeatureBuilder()
        Xtr = builder.fit_transform(tr["text"], tr["prompt_id"].to_numpy())
        clf = LinearSVC(C=1.0, class_weight="balanced", max_iter=5000, random_state=SEED)
        clf.fit(Xtr, tr["model"])

        for k in ks:
            labels = cluster_prompts(va["text"].tolist(), n_clusters=k)
            Xva = builder.transform(va["text"], labels)
            pred = clf.predict(Xva)
            scores[k].append(balanced_accuracy_score(y[va_idx], pred))
            purities[k].append(purity(labels, va["prompt_id"].to_numpy()))
        print(f"fold {fold} done {time.time()-t0:.0f}s", flush=True)

    print("\n=== k 敏感性 ===")
    for k in ks:
        print(f"k={k:3d} (每题约 {540/k:.1f} 条): "
              f"score={np.mean(scores[k]):.4f}±{np.std(scores[k]):.3f}, "
              f"purity={np.mean(purities[k]):.3f}")


if __name__ == "__main__":
    main()
