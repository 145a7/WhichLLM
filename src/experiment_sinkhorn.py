"""
Sinkhorn 类别均衡校准实验。

Balanced Accuracy 奖励每类召回均衡，而 SVM 的预测分布往往偏向易分类。
Sinkhorn 在不使用标签的情况下，把概率矩阵的行归一化与列边际（均匀先验）交替调整，
使预测类别分布更接近均匀。这里在每折验证集上做 transductive 校准并评估。
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from improved import FeatureBuilder, cluster_prompts  # noqa: E402

SEED = 42
FOLDS = 5


def sinkhorn(P, iters=30):
    """P: (n, C) 概率。返回列边际接近均匀的缩放后矩阵。"""
    Q = P.copy()
    n, c = Q.shape
    target = n / c
    for _ in range(iters):
        Q /= Q.sum(axis=1, keepdims=True) + 1e-12
        Q /= (Q.sum(axis=0, keepdims=True) / target) + 1e-12
    return Q


def main():
    df = pd.read_csv(ROOT / "data" / "train.csv")
    y = df["model"].to_numpy()
    classes = sorted(df["model"].unique())
    midx = {m: i for i, m in enumerate(classes)}
    yi = np.array([midx[v] for v in y])
    sgkf = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)

    base_scores, sink_scores = [], []
    for k, (tr_idx, va_idx) in enumerate(
        sgkf.split(df["text"], yi, groups=df["prompt_id"]), start=1
    ):
        t0 = time.time()
        tr = df.iloc[tr_idx].reset_index(drop=True)
        va = df.iloc[va_idx].reset_index(drop=True)
        builder = FeatureBuilder()
        Xtr = builder.fit_transform(tr["text"], tr["prompt_id"].to_numpy())
        groups = cluster_prompts(va["text"].tolist())
        Xva = builder.transform(va["text"], groups)
        clf = LinearSVC(C=1.0, class_weight="balanced", max_iter=5000, random_state=SEED)
        clf.fit(Xtr, tr["model"])
        s = clf.decision_function(Xva)
        P = softmax(s * 2.0, axis=1)
        base_scores.append(balanced_accuracy_score(yi[va_idx], P.argmax(1)))
        sink_scores.append(balanced_accuracy_score(yi[va_idx], sinkhorn(P).argmax(1)))
        print(f"fold {k}: base={base_scores[-1]:.4f}, sinkhorn={sink_scores[-1]:.4f} "
              f"({time.time()-t0:.0f}s)", flush=True)

    print("\n=== 汇总 ===")
    print(f"base    {np.mean(base_scores):.4f} ± {np.std(base_scores):.4f}")
    print(f"sinkhorn{np.mean(sink_scores):.4f} ± {np.std(sink_scores):.4f}")


if __name__ == "__main__":
    main()
