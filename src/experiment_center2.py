"""
完整 TF-IDF + 组内相对风格（Oracle prompt 分组）。

动机：组内中心化对风格特征提升很大（0.270 -> 0.332），但对 SVD 特征只提升 0.013。
这里保留完整的词/字符 TF-IDF（不降维），把风格特征拆成：
  - 绝对风格（baseline 已有）
  - 相对风格（减去同一 prompt 的均值）
测试不同组合与权重。
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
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


def main():
    df = pd.read_csv(ROOT / "data" / "train.csv")
    y = df["model"].to_numpy()
    sgkf = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)

    specs = {
        "abs(0.5)": [("abs", 0.5)],
        "cen(0.5)": [("cen", 0.5)],
        "cen(1.0)": [("cen", 1.0)],
        "abs(0.5)+cen(0.5)": [("abs", 0.5), ("cen", 0.5)],
        "abs(0.5)+cen(1.0)": [("abs", 0.5), ("cen", 1.0)],
    }
    oof = {name: np.empty(len(df), dtype=object) for name in specs}

    for k, (tr_idx, va_idx) in enumerate(
        sgkf.split(df["text"], y, groups=df["prompt_id"]), start=1
    ):
        t0 = time.time()
        tr_text = df["text"].iloc[tr_idx].tolist()
        va_text = df["text"].iloc[va_idx].tolist()
        tr_prompt = df["prompt_id"].iloc[tr_idx].to_numpy()
        va_prompt = df["prompt_id"].iloc[va_idx].to_numpy()

        word = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2,
                               max_features=200_000, sublinear_tf=True,
                               strip_accents="unicode", token_pattern=r"(?u)\b\w[\w'-]+\b")
        Xw, Xwv = word.fit_transform(tr_text), word.transform(va_text)
        char = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3,
                               max_features=300_000, sublinear_tf=True, lowercase=False)
        Xc, Xcv = char.fit_transform(tr_text), char.transform(va_text)

        st = StyleFeatures()
        Str, Sva = st.fit_transform(tr_text), st.transform(va_text)
        sc = StandardScaler().fit(Str)
        Atr, Ava = sc.transform(Str), sc.transform(Sva)
        Ctr, Cva = center_groups(Atr, tr_prompt), center_groups(Ava, va_prompt)

        blocks = {
            "word": (Xw, Xwv),
            "char": (Xc, Xcv),
            "abs": (csr_matrix(Atr), csr_matrix(Ava)),
            "cen": (csr_matrix(Ctr), csr_matrix(Cva)),
        }
        for name, spec in specs.items():
            Xtr = hstack([blocks["word"][0], blocks["char"][0]]
                         + [blocks[key][0] * w for key, w in spec], format="csr")
            Xva = hstack([blocks["word"][1], blocks["char"][1]]
                         + [blocks[key][1] * w for key, w in spec], format="csr")
            clf = LinearSVC(C=1.0, class_weight="balanced", max_iter=5000, random_state=SEED)
            clf.fit(Xtr, y[tr_idx])
            oof[name][va_idx] = clf.predict(Xva)
        print(f"fold {k} done {time.time()-t0:.0f}s", flush=True)

    print("\n=== 结果 ===")
    for name in specs:
        print(f"{name:24s} {balanced_accuracy_score(y, oof[name]):.4f}")
    np.savez(ROOT / "outputs" / "center2_oof.npz", y=y, **{k: v for k, v in oof.items()})


if __name__ == "__main__":
    main()
