"""
分析脚本：为什么某些模型难分？内容类特征是否值得加？

输出：
1. 混淆矩阵里最强的混淆对；
2. 各模型 TF-IDF 质心的余弦相似度（词级 / 字符级）；
3. 各模型的基础风格统计（长度、句长、标点、Markdown、引号等）；
4. 易混模型对之间的高区分度 n-gram（log-odds）。
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.preprocessing import normalize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

MODELS = None


def load():
    df = pd.read_csv(ROOT / "data" / "train.csv")
    return df


def confusion_pairs():
    cm = pd.read_csv(ROOT / "outputs" / "confusion_matrix.csv", index_col=0)
    # 有些编辑器/Excel 会给 CSV 的标签补空格，这里先清理
    cm.index = cm.index.astype(str).str.strip()
    cm.columns = cm.columns.astype(str).str.strip()
    pairs = []
    for true in cm.index:
        for pred in cm.columns:
            if true != pred and cm.loc[true, pred] > 0:
                pairs.append((int(cm.loc[true, pred]), true, pred))
    pairs.sort(reverse=True)
    print("\n=== 最强混淆对（真实 -> 被预测）===")
    for n, t, p in pairs[:25]:
        print(f"{n:3d}  {t:24s} -> {p}")


def centroid_similarity(df):
    print("\n=== 模型质心余弦相似度（词 TF-IDF）===")
    vec = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2,
                          sublinear_tf=True, token_pattern=r"(?u)\b\w[\w'-]+\b")
    X = vec.fit_transform(df["text"])
    labels = sorted(df["model"].unique())
    cents = []
    for m in labels:
        idx = (df["model"] == m).to_numpy()
        cents.append(np.asarray(X[idx].mean(axis=0)).ravel())
    C = normalize(np.vstack(cents))
    S = C @ C.T
    np.fill_diagonal(S, -1)
    pairs = []
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            pairs.append((S[i, j], labels[i], labels[j]))
    pairs.sort(reverse=True)
    for s, a, b in pairs[:20]:
        print(f"{s:.4f}  {a:24s} {b}")

    print("\n=== 模型质心余弦相似度（字符 char_wb 3-5）===")
    cvec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3,
                           sublinear_tf=True, lowercase=False, max_features=200_000)
    Xc = cvec.fit_transform(df["text"])
    cents = [np.asarray(Xc[(df["model"] == m).to_numpy()].mean(axis=0)).ravel() for m in labels]
    C = normalize(np.vstack(cents))
    S = C @ C.T
    np.fill_diagonal(S, -1)
    pairs = []
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            pairs.append((S[i, j], labels[i], labels[j]))
    pairs.sort(reverse=True)
    for s, a, b in pairs[:20]:
        print(f"{s:.4f}  {a:24s} {b}")


def style_table(df):
    print("\n=== 风格统计（均值）===")
    rows = []
    for m, g in df.groupby("model"):
        texts = g["text"].astype(str)
        wc = texts.str.split().str.len()
        sents = texts.str.count(r"[.!?]+")
        comma = texts.str.count(",") * 100 / wc
        semi = texts.str.count(";") * 100 / wc
        emdash = texts.str.count("—") * 100 / wc
        curly = texts.str.count("’") * 100 / wc
        markdown = texts.str.count(r"\*\*|^#+ ") * 100 / wc
        rows.append({
            "model": m, "wc": wc.mean(), "sent_len": (wc / sents.clip(lower=1)).mean(),
            "comma": comma.mean(), "semi": semi.mean(), "emdash": emdash.mean(),
            "curly_apos": curly.mean(), "markdown": markdown.mean(),
        })
    out = pd.DataFrame(rows).set_index("model").round(3)
    print(out.to_string())


def log_odds_terms(df, model_a, model_b, topn=20):
    """用 log-odds + informative Dirichlet prior 找两个模型的高区分度词。"""
    sub = df[df["model"].isin([model_a, model_b])]
    vec = CountVectorizer(lowercase=True, ngram_range=(1, 2), min_df=3,
                          token_pattern=r"(?u)\b\w[\w'-]+\b")
    X = vec.fit_transform(sub["text"])
    vocab = np.array(vec.get_feature_names_out())
    ya = (sub["model"] == model_a).to_numpy()
    ca = np.asarray(X[ya].sum(axis=0)).ravel()
    cb = np.asarray(X[~ya].sum(axis=0)).ravel()
    # 加 0.5 平滑，避免 log(0)
    pa = (ca + 0.5) / (ca.sum() + 0.5 * len(vocab))
    pb = (cb + 0.5) / (cb.sum() + 0.5 * len(vocab))
    delta = np.log(pa / pb)
    var = 1 / (ca + 0.5) + 1 / (cb + 0.5)
    z = delta / np.sqrt(var)
    order = np.argsort(z)
    print(f"\n=== {model_a} vs {model_b} 的区分词（z-score）===")
    print(f"-- 更偏向 {model_a} --")
    for i in order[-topn:][::-1]:
        print(f"{z[i]:7.2f}  {vocab[i]:24s}  a={ca[i]:4.0f} b={cb[i]:4.0f}")
    print(f"-- 更偏向 {model_b} --")
    for i in order[:topn]:
        print(f"{z[i]:7.2f}  {vocab[i]:24s}  a={ca[i]:4.0f} b={cb[i]:4.0f}")


def main():
    df = load()
    confusion_pairs()
    centroid_similarity(df)
    style_table(df)
    log_odds_terms(df, "kimi-k3", "qwen3.8-max")
    log_odds_terms(df, "kimi-k3", "gpt-5.5")
    log_odds_terms(df, "gpt-5.6-luna", "gpt-5.6-sol")
    log_odds_terms(df, "gpt-5.6-sol", "gpt-5.6-terra")
    log_odds_terms(df, "gpt-5.6-luna", "gpt-5.6-terra")


if __name__ == "__main__":
    main()
