"""
“提示词重点 + 篇幅分配”特征实验。

由于数据没有 prompt 原文，用同 prompt 的 18 条回答的内容词质心作为主题代理。
每个回答计算：
  - 组内相对篇幅、句数、句长
  - 对组质心的覆盖度
  - 句子级主题集中度（熵）
  - 数字/例子/转折/总结密度、TTR
然后拼到 improved 特征上，按 prompt 分组 CV。
"""

from __future__ import annotations

import re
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
from sklearn.preprocessing import normalize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from improved import FeatureBuilder, cluster_prompts  # noqa: E402

SEED = 42
FOLDS = 5


def sents(text):
    return [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]


def allocation_features(texts, groups, content_vec):
    """返回 (n, d) 稠密分配特征。"""
    X = normalize(content_vec.transform(texts))
    groups = np.asarray(groups)
    out = []
    for i, text in enumerate(texts):
        g = groups[i]
        idx = np.where(groups == g)[0]
        centroid = np.asarray(X[idx].mean(axis=0)).ravel()
        centroid = centroid / (np.linalg.norm(centroid) + 1e-9)
        wc = len(text.split())
        wc_group = np.mean([len(texts[j].split()) for j in idx]) or 1
        ss = sents(text)
        sims = []
        for s in ss[:30]:
            v = content_vec.transform([s])
            sims.append(float((v @ centroid.reshape(-1, 1)).ravel()[0]))
        sims = np.asarray(sims)
        if len(sims) > 1 and sims.sum() > 0:
            p = np.clip(sims, 1e-9, None) / sims.sum()
            ent = float(-(p * np.log(p)).sum() / np.log(len(p)))
        else:
            ent = 0.0
        out.append([
            wc,
            wc / max(wc_group, 1),
            float((X[i] @ centroid.reshape(-1, 1)).ravel()[0]),
            ent,
            len(ss),
            wc / max(len(ss), 1),
            len(re.findall(r"\b\d+(?:\.\d+)?\b", text)),
            len(re.findall(r"\b(for example|for instance|such as|e\.g\.)\b", text, re.I)),
            len(re.findall(r"\b(however|although|though|yet|but)\b", text, re.I)),
            len(re.findall(r"\b(in conclusion|overall|in summary|ultimately)\b", text, re.I)),
            len(set(re.findall(r"[a-z']+", text.lower()))) / max(wc, 1),
        ])
    return np.asarray(out, dtype=np.float32)


def main():
    df = pd.read_csv(ROOT / "data" / "train.csv")
    y = df["model"].to_numpy()
    sgkf = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)

    specs = {"sparse": None, "sparse+alloc(0.3)": 0.3, "sparse+alloc(0.6)": 0.6}
    oof = {k: np.empty(len(df), dtype=object) for k in specs}

    for fold, (tr_idx, va_idx) in enumerate(
        sgkf.split(df["text"], y, groups=df["prompt_id"]), start=1
    ):
        t0 = time.time()
        tr = df.iloc[tr_idx].reset_index(drop=True)
        va = df.iloc[va_idx].reset_index(drop=True)

        builder = FeatureBuilder()
        Xtr = builder.fit_transform(tr["text"], tr["prompt_id"].to_numpy())
        groups = cluster_prompts(va["text"].tolist())
        Xva = builder.transform(va["text"], groups)

        # 内容词向量只在训练集拟合；验证集用聚类组
        cvec = TfidfVectorizer(
            lowercase=True, ngram_range=(1, 2), min_df=2, max_df=0.6,
            stop_words="english", sublinear_tf=True,
            token_pattern=r"(?u)\b\w[\w'-]+\b",
        )
        cvec.fit(tr["text"])
        Atr = allocation_features(tr["text"].tolist(), tr["prompt_id"].to_numpy(), cvec)
        Ava = allocation_features(va["text"].tolist(), groups, cvec)
        sc = StandardScaler().fit(Atr)
        Atr, Ava = sc.transform(Atr), sc.transform(Ava)

        for name, w in specs.items():
            if w is None:
                Xa, Xb = Xtr, Xva
            else:
                Xa = hstack([Xtr, csr_matrix(Atr) * w], format="csr")
                Xb = hstack([Xva, csr_matrix(Ava) * w], format="csr")
            clf = LinearSVC(C=1.0, class_weight="balanced", max_iter=5000, random_state=SEED)
            clf.fit(Xa, y[tr_idx])
            oof[name][va_idx] = clf.predict(Xb)
        print(f"fold {fold} done {time.time()-t0:.0f}s", flush=True)

    print("\n=== 结果 ===")
    for name in specs:
        print(f"{name:22s} {balanced_accuracy_score(y, oof[name]):.4f}")


if __name__ == "__main__":
    main()
