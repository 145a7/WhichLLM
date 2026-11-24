"""
Oracle 组内中心化实验（上界估计）。

测试集的 prompt 与训练集不同，但同一 prompt 的 18 条回答共享主题。
如果能把同一 prompt 的回答聚到一起，就可以减去组内均值，削弱主题、突出风格。
本脚本先用真实的 prompt_id 做中心化，估计这个方向的收益上界。

对比：
1. SVD(word+char)+style，不中心化
2. 同上，按 prompt 中心化
3. style only，不中心化 / 中心化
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
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from baseline import StyleFeatures  # noqa: E402

SEED = 42
FOLDS = 5
SVD_DIM = 300


def build_dense(train_text, valid_text):
    """词/字符 TF-IDF -> SVD 300 维；再拼标准化后的风格特征。"""
    word = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2,
                           max_features=200_000, sublinear_tf=True,
                           strip_accents="unicode", token_pattern=r"(?u)\b\w[\w'-]+\b")
    Xw = word.fit_transform(train_text)
    Xwv = word.transform(valid_text)
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3,
                           max_features=300_000, sublinear_tf=True, lowercase=False)
    Xc = char.fit_transform(train_text)
    Xcv = char.transform(valid_text)

    svd = TruncatedSVD(n_components=SVD_DIM, random_state=SEED, n_iter=5)
    Ztr = svd.fit_transform(hstack([Xw, Xc], format="csr"))
    Zva = svd.transform(hstack([Xwv, Xcv], format="csr"))

    st = StyleFeatures()
    Str, Sva = st.fit_transform(train_text), st.transform(valid_text)
    scaler = StandardScaler().fit(Str)

    Xtr = np.hstack([Ztr, scaler.transform(Str)])
    Xva = np.hstack([Zva, scaler.transform(Sva)])
    return Xtr.astype(np.float32), Xva.astype(np.float32)


def center_groups(X, groups):
    """按组减去组均值，然后 L2 归一化。groups 与 X 行一一对应。"""
    X = X.copy()
    groups = np.asarray(groups)
    for g in np.unique(groups):
        idx = np.where(groups == g)[0]
        if len(idx) > 1:
            X[idx] -= X[idx].mean(axis=0, keepdims=True)
    return normalize(X, norm="l2")


def evaluate(df, centered: bool, style_only: bool = False):
    y = df["model"].to_numpy()
    sgkf = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    oof = np.empty(len(df), dtype=object)
    t0 = time.time()
    for tr_idx, va_idx in sgkf.split(df["text"], y, groups=df["prompt_id"]):
        if style_only:
            st = StyleFeatures()
            Xtr = st.fit_transform(df["text"].iloc[tr_idx])
            Xva = st.transform(df["text"].iloc[va_idx])
            sc = StandardScaler().fit(Xtr)
            Xtr, Xva = sc.transform(Xtr), sc.transform(Xva)
        else:
            Xtr, Xva = build_dense(df["text"].iloc[tr_idx], df["text"].iloc[va_idx])
        if centered:
            Xtr = center_groups(Xtr, df["prompt_id"].iloc[tr_idx].to_numpy())
            Xva = center_groups(Xva, df["prompt_id"].iloc[va_idx].to_numpy())
        clf = LinearSVC(C=1.0, class_weight="balanced", max_iter=5000, random_state=SEED)
        clf.fit(Xtr, y[tr_idx])
        oof[va_idx] = clf.predict(Xva)
    score = balanced_accuracy_score(y, oof)
    print(f"style_only={style_only} centered={centered}: {score:.4f} ({time.time()-t0:.0f}s)",
          flush=True)
    return score


def main():
    df = pd.read_csv(ROOT / "data" / "train.csv")
    evaluate(df, centered=False, style_only=False)
    evaluate(df, centered=True, style_only=False)
    evaluate(df, centered=False, style_only=True)
    evaluate(df, centered=True, style_only=True)


if __name__ == "__main__":
    main()
