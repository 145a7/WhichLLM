"""
测试时 prompt 聚类模拟。

Oracle 实验里，按真实 prompt 中心化风格特征可到 0.4037。
但测试集没有 prompt_id，需要先聚类恢复“哪些回答属于同一个 prompt”。
本脚本在验证折上模拟：
1. 用内容词 TF-IDF + SVD + KMeans 聚类；
2. 计算聚类纯度（同一簇里是否主要是同一个 prompt）；
3. 用聚类均值代替真实 prompt 均值做中心化，看分数掉多少。
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.cluster import AgglomerativeClustering, KMeans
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


def center_by_labels(X, labels):
    X = X.copy()
    for g in np.unique(labels):
        idx = np.where(labels == g)[0]
        if len(idx) > 1:
            X[idx] -= X[idx].mean(axis=0, keepdims=True)
    return X


def cluster_texts(texts, k, method="kmeans"):
    """只用内容词聚类，避免模型风格把同 prompt 的文本拆开。"""
    vec = TfidfVectorizer(
        lowercase=True, ngram_range=(1, 2), min_df=2, max_df=0.6,
        stop_words="english", sublinear_tf=True,
        token_pattern=r"(?u)\b\w[\w'-]+\b", max_features=100_000,
    )
    X = vec.fit_transform(texts)
    Z = TruncatedSVD(n_components=min(100, X.shape[1] - 1), random_state=SEED).fit_transform(X)
    Z = normalize(Z)
    if method == "kmeans":
        return KMeans(n_clusters=k, n_init=10, random_state=SEED).fit_predict(Z)
    if method == "agglomerative":
        return AgglomerativeClustering(n_clusters=k, metric="cosine", linkage="average").fit_predict(Z)
    raise ValueError(method)


def purity(labels, truth):
    total = 0
    for g in np.unique(labels):
        idx = labels == g
        counts = pd.Series(truth[idx]).value_counts()
        total += counts.iloc[0]
    return total / len(labels)


def pair_purity(labels, truth):
    """同 prompt 的样本对落在同一簇的比例（随机采样 2 万对）。"""
    rng = np.random.default_rng(SEED)
    same = 0
    hit = 0
    for _ in range(20_000):
        i, j = rng.integers(0, len(labels), 2)
        if i == j or truth[i] != truth[j]:
            continue
        same += 1
        hit += labels[i] == labels[j]
    return hit / max(same, 1)


def main():
    df = pd.read_csv(ROOT / "data" / "train.csv")
    y = df["model"].to_numpy()
    sgkf = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)

    scores = {"oracle": [], "cluster": [], "none": [], "cluster_agg": []}
    purities, pair_purities = [], []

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
        Ctr_true = center_by_labels(Atr, tr_prompt)

        # 训练集用真实 prompt 中心化
        Xtr = hstack([Xw, Xc, csr_matrix(Ctr_true) * 0.5], format="csr")
        clf = LinearSVC(C=1.0, class_weight="balanced", max_iter=5000, random_state=SEED)
        clf.fit(Xtr, y[tr_idx])

        def predict(style_valid):
            Xva = hstack([Xwv, Xcv, csr_matrix(style_valid) * 0.5], format="csr")
            return clf.predict(Xva)

        # 对照：绝对风格
        pred_none = predict(Ava)
        # Oracle：真实 prompt 中心化
        pred_oracle = predict(center_by_labels(Ava, va_prompt))
        # 聚类中心化
        k_clusters = max(2, round(len(va_text) / 18))
        lab_km = cluster_texts(va_text, k_clusters, "kmeans")
        lab_agg = cluster_texts(va_text, k_clusters, "agglomerative")
        pred_km = predict(center_by_labels(Ava, lab_km))
        pred_agg = predict(center_by_labels(Ava, lab_agg))

        for name, pred in [("none", pred_none), ("oracle", pred_oracle),
                           ("cluster", pred_km), ("cluster_agg", pred_agg)]:
            scores[name].append(balanced_accuracy_score(y[va_idx], pred))
        purities.append(purity(lab_km, va_prompt))
        pair_purities.append(pair_purity(lab_km, va_prompt))
        print(f"fold {k}: purity={purities[-1]:.3f}, pair={pair_purities[-1]:.3f}, "
              f"none={scores['none'][-1]:.3f}, oracle={scores['oracle'][-1]:.3f}, "
              f"km={scores['cluster'][-1]:.3f}, agg={scores['cluster_agg'][-1]:.3f} "
              f"({time.time()-t0:.0f}s)", flush=True)

    print("\n=== 汇总（5 折平均）===")
    for name in scores:
        print(f"{name:12s} {np.mean(scores[name]):.4f} ± {np.std(scores[name]):.4f}")
    print(f"聚类纯度 {np.mean(purities):.3f}, 同 prompt 对同簇率 {np.mean(pair_purities):.3f}")


if __name__ == "__main__":
    main()
