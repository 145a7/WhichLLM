"""
对比不同分类器在 DeBERTa 中心化 embedding 上的表现：
LR / LinearSVC / RBF-SVM / kNN / LDA。
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from improved import center_by_groups, cluster_prompts  # noqa: E402

SEED = 42
FOLDS = 5


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="deberta_base_L384_mean")
    args = parser.parse_args()
    df = pd.read_csv(ROOT / "data" / "train.csv")
    E = np.load(ROOT / "outputs" / f"emb_{args.tag}_train.npy")
    y = df["model"].to_numpy()
    sgkf = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)

    clfs = {
        "LR C=0.1": lambda: LogisticRegression(C=0.1, class_weight="balanced", max_iter=3000),
        "LinearSVC C=0.1": lambda: LinearSVC(C=0.1, class_weight="balanced", max_iter=5000),
        "RBF SVC C=10": lambda: SVC(C=10, gamma="scale", class_weight="balanced"),
        "kNN15 cosine": lambda: KNeighborsClassifier(n_neighbors=15, metric="cosine", weights="distance"),
        "LDA shrinkage": lambda: LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
    }
    oof = {k: np.empty(len(df), dtype=object) for k in clfs}

    for fold, (tr_idx, va_idx) in enumerate(
        sgkf.split(df["text"], y, groups=df["prompt_id"]), start=1
    ):
        t0 = time.time()
        groups = cluster_prompts(df["text"].iloc[va_idx].tolist())
        sc = StandardScaler().fit(E[tr_idx])
        Etr, Eva = sc.transform(E[tr_idx]), sc.transform(E[va_idx])
        ctr = center_by_groups(Etr, df["prompt_id"].iloc[tr_idx].to_numpy())
        cva = center_by_groups(Eva, groups)
        csc = StandardScaler().fit(ctr)
        Xtr = np.hstack([Etr, csc.transform(ctr)])
        Xva = np.hstack([Eva, csc.transform(cva)])

        for name, factory in clfs.items():
            clf = factory()
            clf.fit(Xtr, y[tr_idx])
            oof[name][va_idx] = clf.predict(Xva)
        print(f"fold {fold} done {time.time()-t0:.0f}s", flush=True)

    print("=== 结果 ===")
    for name in clfs:
        print(f"{name:18s} {balanced_accuracy_score(y, oof[name]):.4f}")


if __name__ == "__main__":
    main()
