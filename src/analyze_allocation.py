"""
分析“提示词重点 + 篇幅分配”类特征。

数据里没有 prompt 原文，只有 prompt_id；因此用同一 prompt 的 18 条回答的
内容词质心作为“题目主题”的代理，计算每条回答：
  - 对组质心的覆盖度（cosine）
  - 相对篇幅（本文字数 / 同组平均字数）
  - 句子级主题集中度（每句对组质心的相似度熵）
  - 例子/数字/转折/总结等“展开方式”的计数
然后按模型聚合，重点看 GPT 同源系列。
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def sentences(text):
    return [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]


def main():
    df = pd.read_csv(ROOT / "data" / "train.csv")
    # 内容词：去停用词，避免 the/of 这类词主导质心
    vec = TfidfVectorizer(
        lowercase=True, ngram_range=(1, 2), min_df=2, max_df=0.6,
        stop_words="english", sublinear_tf=True,
        token_pattern=r"(?u)\b\w[\w'-]+\b",
    )
    X = vec.fit_transform(df["text"])
    X = normalize(X)

    rows = []
    for pid, idx in df.groupby("prompt_id").groups.items():
        idx = np.asarray(idx)
        centroid = np.asarray(X[idx].mean(axis=0)).ravel()
        centroid = centroid / (np.linalg.norm(centroid) + 1e-9)
        wc_group = df.loc[idx, "text"].str.split().str.len().mean()

        for i in idx:
            text = df.at[i, "text"]
            sents = sentences(text)
            wc = len(text.split())
            # 句子级覆盖度熵：句子越均匀覆盖主题，熵越高；越低越集中
            sims = []
            for s in sents:
                v = vec.transform([s])
                sims.append(float((v @ centroid.reshape(-1, 1)).ravel()[0]))
            sims = np.asarray(sims[:30])
            if len(sims) > 1 and sims.sum() > 0:
                p = np.clip(sims, 1e-9, None) / sims.sum()
                ent = float(-(p * np.log(p)).sum() / np.log(len(p)))
            else:
                ent = 0.0
            rows.append({
                "id": df.at[i, "id"],
                "model": df.at[i, "model"],
                "prompt_id": pid,
                "wc": wc,
                "rel_len": wc / max(wc_group, 1),
                "coverage": float((X[i] @ centroid.reshape(-1, 1)).ravel()[0]),
                "sent_entropy": ent,
                "n_sent": len(sents),
                "n_para": text.count("\n\n") + 1,
                "n_bullet": len(re.findall(r"(?m)^\s*[-*•]\s+", text)),
                "n_num": len(re.findall(r"\b\d+(?:\.\d+)?\b", text)),
                "n_example": len(re.findall(r"\b(for example|for instance|such as|e\.g\.)\b", text, re.I)),
                "n_contrast": len(re.findall(r"\b(however|although|though|yet|but)\b", text, re.I)),
                "n_conclusion": len(re.findall(r"\b(in conclusion|overall|in summary|ultimately)\b", text, re.I)),
                "ttr": len(set(re.findall(r"[a-z']+", text.lower()))) / max(wc, 1),
            })
    A = pd.DataFrame(rows)

    agg = A.groupby("model").agg(
        wc=("wc", "mean"), rel_len=("rel_len", "mean"),
        coverage=("coverage", "mean"), sent_entropy=("sent_entropy", "mean"),
        n_sent=("n_sent", "mean"), n_para=("n_para", "mean"),
        n_bullet=("n_bullet", "mean"), n_num=("n_num", "mean"),
        n_example=("n_example", "mean"), n_contrast=("n_contrast", "mean"),
        n_conclusion=("n_conclusion", "mean"), ttr=("ttr", "mean"),
    ).round(3)

    print("=== 全部模型（按字数排序）===")
    print(agg.sort_values("wc", ascending=False).to_string())

    gpt = ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra"]
    print("\n=== GPT 系列 ===")
    print(agg.loc[gpt].to_string())

    print("\n=== GPT 系列相对同 prompt 平均篇幅（>1 更啰嗦）===")
    print(A[A.model.isin(gpt)].groupby("model")["rel_len"].agg(["mean", "std"]).round(3).to_string())

    A.to_csv(ROOT / "outputs" / "allocation_features.csv", index=False)


if __name__ == "__main__":
    main()
