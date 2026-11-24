"""
多模型融合 v2：sparse SVC + 各 DeBERTa embedding 的 LDA / LR 概率。

LDA 在中心化 embedding 上比 LR 好（0.4953 vs 0.4716），因此把 embedding 侧
换成 LDA，再做 log 融合与坐标上升权重。
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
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


def make_embed_features(E, tr_idx, va_idx, df, groups):
    sc = StandardScaler().fit(E[tr_idx])
    Etr, Eva = sc.transform(E[tr_idx]), sc.transform(E[va_idx])
    ctr = center_by_groups(Etr, df["prompt_id"].iloc[tr_idx].to_numpy())
    cva = center_by_groups(Eva, groups)
    csc = StandardScaler().fit(ctr)
    return np.hstack([Etr, csc.transform(ctr)]), np.hstack([Eva, csc.transform(cva)])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tags", nargs="+", default=[
        "deberta_base_L384_mean", "deberta_base_L384_last4", "deberta_small_L384_mean"
    ])
    parser.add_argument("--lda", action="store_true", default=True)
    parser.add_argument("--lr", action="store_true", default=True)
    args = parser.parse_args()

    df = pd.read_csv(ROOT / "data" / "train.csv")
    y = df["model"].to_numpy()
    classes = sorted(df["model"].unique())
    yidx = np.array([classes.index(v) for v in y])
    Ems = {t: np.load(ROOT / "outputs" / f"emb_{t}_train.npy") for t in args.tags}
    sgkf = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)

    keys = ["sparse"]
    for t in args.tags:
        keys.append(f"{t}|lda")
        keys.append(f"{t}|lr")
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
            Xe_tr, Xe_va = make_embed_features(Ems[tag], tr_idx, va_idx, df, groups)
            lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
            lda.fit(Xe_tr, tr["model"])
            P[f"{tag}|lda"][va_idx] = lda.predict_proba(Xe_va)
            lr = LogisticRegression(C=0.1, class_weight="balanced", max_iter=3000)
            lr.fit(Xe_tr, tr["model"])
            P[f"{tag}|lr"][va_idx] = lr.predict_proba(Xe_va)
        print(f"fold {fold} done {time.time()-t0:.0f}s", flush=True)

    print("\n=== 单模型 ===")
    for k in keys:
        print(f"{k:42s} {balanced_accuracy_score(yidx, P[k].argmax(1)):.4f}")

    L = np.stack([np.log(P[k] + 1e-9) for k in keys], axis=0)
    w = np.ones(len(keys)) / len(keys)
    w[0] = 0.65
    w[1:] = 0.35 / (len(keys) - 1)

    def score(w):
        return balanced_accuracy_score(yidx, (w[:, None, None] * L).sum(0).argmax(1))

    best = score(w)
    print("\n初始", round(best, 4))
    for it in range(4):
        for i in range(len(keys)):
            lb = (best, w[i])
            for gi in np.linspace(0, 1, 21):
                ww = w.copy(); ww[i] = gi; ww = ww / ww.sum()
                s = score(ww)
                if s > lb[0]:
                    lb = (s, ww[i])
            w[i] = lb[1]; w = w / w.sum(); best = lb[0]
        print(f"iter {it+1}", dict(zip(keys, np.round(w, 3))), round(best, 4), flush=True)

    np.savez(ROOT / "outputs" / "multi_blend_v2.npz",
             y=yidx, **{k: P[k] for k in keys}, w=w, keys=np.array(keys))


if __name__ == "__main__":
    main()
