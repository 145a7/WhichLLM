"""
融合：improved（TF-IDF/风格 SVC）+ DeBERTa-base 中心化 embedding（LogisticRegression）。

两边优势不同：
  - sparse 模型强在字符/标点/局部风格；
  - embedding 模型强在语义/句式整体表示。
用 OOF 概率平均找最佳权重，也测 rank 平均。
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from improved import FeatureBuilder, center_by_groups, cluster_prompts  # noqa: E402

SEED = 42
FOLDS = 5


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="deberta_base_L256")
    parser.add_argument("--c", type=float, default=1.0, help="embedding LR 的 C")
    args = parser.parse_args()

    df = pd.read_csv(ROOT / "data" / "train.csv")
    E = np.load(ROOT / "outputs" / f"emb_{args.tag}_train.npy")
    y = df["model"].to_numpy()
    classes = sorted(df["model"].unique())
    yidx = np.array([classes.index(v) for v in y])
    sgkf = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)

    p_sparse = np.zeros((len(df), len(classes)))
    p_emb = np.zeros((len(df), len(classes)))

    for fold, (tr_idx, va_idx) in enumerate(
        sgkf.split(df["text"], yidx, groups=df["prompt_id"]), start=1
    ):
        t0 = time.time()
        tr = df.iloc[tr_idx].reset_index(drop=True)
        va = df.iloc[va_idx].reset_index(drop=True)

        # 1) sparse SVC
        builder = FeatureBuilder()
        Xtr = builder.fit_transform(tr["text"], tr["prompt_id"].to_numpy())
        groups = cluster_prompts(va["text"].tolist())
        Xva = builder.transform(va["text"], groups)
        svc = LinearSVC(C=1.0, class_weight="balanced", max_iter=5000, random_state=SEED)
        svc.fit(Xtr, tr["model"])
        p_sparse[va_idx] = softmax(svc.decision_function(Xva) * 2.0, axis=1)

        # 2) embedding LR：E + 组内中心化 E
        sc = StandardScaler().fit(E[tr_idx])
        Etr, Eva = sc.transform(E[tr_idx]), sc.transform(E[va_idx])
        ctr = center_by_groups(Etr, tr["prompt_id"].to_numpy())
        cva = center_by_groups(Eva, groups)
        csc = StandardScaler().fit(ctr)
        ctr, cva = csc.transform(ctr), csc.transform(cva)
        Xe_tr = np.hstack([Etr, ctr])
        Xe_va = np.hstack([Eva, cva])
        lr = LogisticRegression(C=args.c, class_weight="balanced", max_iter=3000)
        lr.fit(Xe_tr, tr["model"])
        p_emb[va_idx] = lr.predict_proba(Xe_va)
        print(f"fold {fold} done {time.time()-t0:.0f}s", flush=True)

    print("\n=== 单模型 ===")
    print("sparse:", round(balanced_accuracy_score(yidx, p_sparse.argmax(1)), 4))
    print("embed :", round(balanced_accuracy_score(yidx, p_emb.argmax(1)), 4))

    print("\n=== 概率融合 ===")
    best = (0, None)
    for w in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        p = w * p_sparse + (1 - w) * p_emb
        s = balanced_accuracy_score(yidx, p.argmax(1))
        print(f"sparse={w:.1f}: {s:.4f}")
        if s > best[0]:
            best = (s, w)
    print(f"\n最佳: sparse 权重 {best[1]}, OOF {best[0]:.4f}")

    np.savez(ROOT / "outputs" / "blend_probs.npz",
             y=yidx, sparse=p_sparse, emb=p_emb, classes=np.array(classes))


if __name__ == "__main__":
    main()
