"""
多模型 log 融合：sparse SVC + 多个 DeBERTa embedding（mean/last4/small/both）。

每折保存各模型的 OOF 概率，然后用坐标上升找 log 融合权重：
    p ∝ p_sparse^w0 * p_emb1^w1 * p_emb2^w2 * ...
目标：Balanced Accuracy。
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
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from improved import FeatureBuilder, center_by_groups, cluster_prompts  # noqa: E402

SEED = 42
FOLDS = 5


def embed_probs(E, tr_idx, va_idx, df, groups, C=0.1):
    sc = StandardScaler().fit(E[tr_idx])
    Etr, Eva = sc.transform(E[tr_idx]), sc.transform(E[va_idx])
    ctr = center_by_groups(Etr, df["prompt_id"].iloc[tr_idx].to_numpy())
    cva = center_by_groups(Eva, groups)
    csc = StandardScaler().fit(ctr)
    ctr, cva = csc.transform(ctr), csc.transform(cva)
    lr = LogisticRegression(C=C, class_weight="balanced", max_iter=3000)
    lr.fit(np.hstack([Etr, ctr]), df["model"].iloc[tr_idx])
    return lr.predict_proba(np.hstack([Eva, cva]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tags", nargs="+", default=[
        "deberta_base_L384_mean",
        "deberta_base_L384_last4",
        "deberta_small_L384_mean",
    ])
    parser.add_argument("--c", type=float, default=0.1)
    args = parser.parse_args()

    df = pd.read_csv(ROOT / "data" / "train.csv")
    y = df["model"].to_numpy()
    classes = sorted(df["model"].unique())
    yidx = np.array([classes.index(v) for v in y])
    Ems = {t: np.load(ROOT / "outputs" / f"emb_{t}_train.npy") for t in args.tags}
    sgkf = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)

    keys = ["sparse"] + args.tags
    P = {k: np.zeros((len(df), len(classes))) for k in keys}

    for fold, (tr_idx, va_idx) in enumerate(
        sgkf.split(df["text"], yidx, groups=df["prompt_id"]), start=1
    ):
        t0 = time.time()
        tr = df.iloc[tr_idx].reset_index(drop=True)
        va = df.iloc[va_idx].reset_index(drop=True)
        builder = FeatureBuilder()
        Xtr = builder.fit_transform(tr["text"], tr["prompt_id"].to_numpy())
        groups = cluster_prompts(va["text"].tolist())
        Xva = builder.transform(va["text"], groups)
        svc = LinearSVC(C=1.0, class_weight="balanced", max_iter=5000, random_state=SEED)
        svc.fit(Xtr, tr["model"])
        P["sparse"][va_idx] = softmax(svc.decision_function(Xva) * 2.0, axis=1)

        for tag in args.tags:
            P[tag][va_idx] = embed_probs(Ems[tag], tr_idx, va_idx, df, groups, args.c)
        print(f"fold {fold} done {time.time()-t0:.0f}s", flush=True)

    print("\n=== 单模型 ===")
    for k in keys:
        print(f"{k:28s} {balanced_accuracy_score(yidx, P[k].argmax(1)):.4f}")

    # log 融合
    L = np.stack([np.log(P[k] + 1e-9) for k in keys], axis=0)  # (m, n, 18)
    w = np.ones(len(keys)) / len(keys)
    # 以 sparse 0.68 / 第一 embedding 0.32 为起点
    w[0] = 0.68
    w[1:] = 0.32 / (len(keys) - 1)

    def score(w):
        return balanced_accuracy_score(yidx, (w[:, None, None] * L).sum(0).argmax(1))

    best = score(w)
    print("\n初始权重", dict(zip(keys, np.round(w, 3))), "OOF", round(best, 4))
    for it in range(3):
        for i in range(len(keys)):
            grid = np.linspace(0, 1, 21)
            local_best = (best, w[i])
            for gi in grid:
                ww = w.copy()
                ww[i] = gi
                ww = ww / ww.sum()
                s = score(ww)
                if s > local_best[0]:
                    local_best = (s, ww[i])
            w[i] = local_best[1]
            w = w / w.sum()
            best = local_best[0]
        print(f"iter {it+1}", dict(zip(keys, np.round(w, 3))), "OOF", round(best, 4), flush=True)

    np.savez(ROOT / "outputs" / "multi_blend_probs.npz",
             y=yidx, **{k: P[k] for k in keys}, w=w, keys=np.array(keys))


if __name__ == "__main__":
    main()
