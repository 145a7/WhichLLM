"""
评估冻结 DeBERTa embedding。

比较：
1. embedding only（标准化 + LogisticRegression）
2. embedding + 组内中心化 embedding（Oracle prompt 分组）
3. embedding + 测试时聚类中心化 embedding
4. embedding + improved 的 TF-IDF/风格特征（如果时间允许）
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from improved import cluster_prompts  # noqa: E402

SEED = 42
FOLDS = 5


def center_groups(X, groups):
    X = X.copy()
    groups = np.asarray(groups)
    for g in np.unique(groups):
        idx = np.where(groups == g)[0]
        if len(idx) > 1:
            X[idx] -= X[idx].mean(axis=0, keepdims=True)
    return normalize(X)


def run(df, E, centered, cluster, C=1.0):
    y = df["model"].to_numpy()
    sgkf = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    oof = np.empty(len(df), dtype=object)
    for tr_idx, va_idx in sgkf.split(df["text"], y, groups=df["prompt_id"]):
        Xtr = E[tr_idx]
        Xva = E[va_idx]
        if centered:
            tr_p = df["prompt_id"].iloc[tr_idx].to_numpy()
            va_p = df["prompt_id"].iloc[va_idx].to_numpy()
            if cluster:
                va_p = cluster_prompts(df["text"].iloc[va_idx].tolist())
            Xtr = np.hstack([Xtr, center_groups(Xtr, tr_p) * 0.5])
            Xva = np.hstack([Xva, center_groups(Xva, va_p) * 0.5])
        sc = StandardScaler().fit(Xtr)
        clf = LogisticRegression(C=C, class_weight="balanced", max_iter=3000)
        clf.fit(sc.transform(Xtr), y[tr_idx])
        oof[va_idx] = clf.predict(sc.transform(Xva))
    return balanced_accuracy_score(y, oof)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="deberta_xsmall_L128")
    parser.add_argument("--c", type=float, default=1.0)
    args = parser.parse_args()
    df = pd.read_csv(ROOT / "data" / "train.csv")
    E = np.load(ROOT / "outputs" / f"emb_{args.tag}_train.npy")
    print("embedding", E.shape, "C", args.c)

    print("embedding only          :", round(run(df, E, False, False, args.c), 4), flush=True)
    print("embedding + oracle 中心化:", round(run(df, E, True, False, args.c), 4), flush=True)
    print("embedding + 聚类中心化   :", round(run(df, E, True, True, args.c), 4), flush=True)


if __name__ == "__main__":
    main()
