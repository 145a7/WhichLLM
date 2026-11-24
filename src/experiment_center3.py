"""
改进版增量实验：
1. 组内 rank 风格特征（比减均值更抗异常值）；
2. 中心化 SVD 块（把词/字符 TF-IDF 压到 100 维后按 prompt 中心化）；
3. 与当前最佳 full + centered style 组合比较。

用 Oracle prompt 分组，先看信号；有增益再考虑接聚类。
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from baseline import StyleFeatures  # noqa: E402

SEED = 42
FOLDS = 5


def center_groups(X, groups):
    X = X.copy()
    groups = np.asarray(groups)
    for g in np.unique(groups):
        idx = np.where(groups == g)[0]
        if len(idx) > 1:
            X[idx] -= X[idx].mean(axis=0, keepdims=True)
    return X


def rank_groups(X, groups):
    """组内百分位 rank，范围 [-0.5, 0.5]。"""
    R = np.zeros_like(X)
    groups = np.asarray(groups)
    for g in np.unique(groups):
        idx = np.where(groups == g)[0]
        if len(idx) <= 1:
            continue
        block = X[idx]
        order = block.argsort(axis=0)
        ranks = np.empty_like(order, dtype=np.float64)
        for j in range(block.shape[1]):
            ranks[order[:, j], j] = np.arange(len(idx))
        R[idx] = ranks / (len(idx) - 1) - 0.5
    return R


def main():
    df = pd.read_csv(ROOT / "data" / "train.csv")
    y = df["model"].to_numpy()
    sgkf = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)

    specs = {
        "cen_style": [("cen", 0.5)],
        "cen_style+rank": [("cen", 0.5), ("rank", 0.3)],
        "cen_style+censvd": [("cen", 0.5), ("csvd", 0.3)],
        "cen_style+rank+censvd": [("cen", 0.5), ("rank", 0.3), ("csvd", 0.3)],
        "abs+cen+censvd": [("abs", 0.5), ("cen", 0.5), ("csvd", 0.3)],
    }
    oof = {k: np.empty(len(df), dtype=object) for k in specs}

    for fold, (tr_idx, va_idx) in enumerate(
        sgkf.split(df["text"], y, groups=df["prompt_id"]), start=1
    ):
        t0 = time.time()
        tr_text = df["text"].iloc[tr_idx].tolist()
        va_text = df["text"].iloc[va_idx].tolist()
        tr_p = df["prompt_id"].iloc[tr_idx].to_numpy()
        va_p = df["prompt_id"].iloc[va_idx].to_numpy()

        word = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2,
                               max_features=200_000, sublinear_tf=True,
                               strip_accents="unicode", token_pattern=r"(?u)\b\w[\w'-]+\b")
        Xw, Xwv = word.fit_transform(tr_text), word.transform(va_text)
        char = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3,
                               max_features=300_000, sublinear_tf=True, lowercase=False)
        Xc, Xcv = char.fit_transform(tr_text), char.transform(va_text)

        svd = TruncatedSVD(n_components=100, random_state=SEED, n_iter=5)
        Ztr = svd.fit_transform(hstack([Xw, Xc], format="csr"))
        Zva = svd.transform(hstack([Xwv, Xcv], format="csr"))
        CZtr, CZva = center_groups(Ztr, tr_p), center_groups(Zva, va_p)
        # SVD 各维尺度差异大，按训练集标准差缩放
        zsc = StandardScaler().fit(CZtr)
        CZtr, CZva = zsc.transform(CZtr), zsc.transform(CZva)

        st = StyleFeatures()
        Str, Sva = st.fit_transform(tr_text), st.transform(va_text)
        sc = StandardScaler().fit(Str)
        Atr, Ava = sc.transform(Str), sc.transform(Sva)
        Ctr, Cva = center_groups(Atr, tr_p), center_groups(Ava, va_p)
        Rtr, Rva = rank_groups(Atr, tr_p), rank_groups(Ava, va_p)

        blocks = {
            "abs": (csr_matrix(Atr), csr_matrix(Ava)),
            "cen": (csr_matrix(Ctr), csr_matrix(Cva)),
            "rank": (csr_matrix(Rtr), csr_matrix(Rva)),
            "csvd": (csr_matrix(CZtr), csr_matrix(CZva)),
        }
        for name, spec in specs.items():
            Xtr = hstack([Xw, Xc] + [blocks[k][0] * w for k, w in spec], format="csr")
            Xva = hstack([Xwv, Xcv] + [blocks[k][1] * w for k, w in spec], format="csr")
            clf = LinearSVC(C=1.0, class_weight="balanced", max_iter=5000, random_state=SEED)
            clf.fit(Xtr, y[tr_idx])
            oof[name][va_idx] = clf.predict(Xva)
        print(f"fold {fold} done {time.time()-t0:.0f}s", flush=True)

    print("\n=== Oracle 结果 ===")
    for name in specs:
        print(f"{name:26s} {balanced_accuracy_score(y, oof[name]):.4f}")


if __name__ == "__main__":
    main()
