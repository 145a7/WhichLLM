"""
方案 A：模型专属词组 / 搭配 / 模板挖掘。

核心：
1. 在训练折上抽 2~4 元词组（CountVectorizer，binary）；
2. 统计每个词组在“每个模型 × 每个 prompt”里的出现情况；
3. 只保留在 >= min_prompts 个不同 prompt 上都出现、且明显偏向某个模型的词组
   （score = max_prompt_presence - 0.5 * mean_presence）；
4. 用选出的词组二值特征拼到 improved 特征上，按 prompt 分组 CV。

验证集完全不用标签选词，避免泄漏。
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from improved import FeatureBuilder, cluster_prompts  # noqa: E402

SEED = 42
FOLDS = 5


def select_phrases(Xp, models, prompts, min_prompts=8, top_k=3000):
    """Xp: (n_docs, V) binary；返回保留的列索引。

    先按 (model, prompt) 聚合 presence，再计算每个词组的模型偏向分数。
    """
    uniq_models = sorted(set(models))
    uniq_prompts = sorted(set(prompts))
    mi = {m: i for i, m in enumerate(uniq_models)}
    pi = {p: i for i, p in enumerate(uniq_prompts)}
    n_groups = len(uniq_models) * len(uniq_prompts)

    # 文档 -> (model, prompt) 组 id
    group_ids = np.array([mi[m] * len(uniq_prompts) + pi[p] for m, p in zip(models, prompts)])
    # G: (n_docs, n_groups) 的 one-hot
    G = csr_matrix(
        (np.ones(len(group_ids), dtype=np.float32), (np.arange(len(group_ids)), group_ids)),
        shape=(len(group_ids), n_groups),
    )
    # presence[group, feature] = 该组是否出现该词组
    presence = (G.T @ Xp) > 0  # (n_groups, V) sparse bool
    presence = presence.astype(np.float32)

    pres_by_model = np.zeros((len(uniq_models), Xp.shape[1]), dtype=np.float32)
    for m, name in enumerate(uniq_models):
        rows = [m * len(uniq_prompts) + j for j in range(len(uniq_prompts))]
        # 统计该模型在多少个不同 prompt 上出现过（0..150）
        pres_by_model[m] = np.asarray(presence[rows].sum(axis=0)).ravel()

    max_pres = pres_by_model.max(axis=0)
    mean_pres = pres_by_model.mean(axis=0)
    # 偏向某个模型，同时惩罚"所有模型都常用"的通用词组
    score = max_pres - mean_pres
    eligible = max_pres >= min_prompts
    score[~eligible] = -1.0
    top = np.argsort(-score)[:top_k]
    return top[score[top] > 0], score


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-prompts", type=int, default=8)
    parser.add_argument("--top-k", type=int, default=3000)
    args = parser.parse_args()

    df = pd.read_csv(ROOT / "data" / "train.csv")
    y = df["model"].to_numpy()
    sgkf = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    specs = {"sparse": None, "phrase(0.3)": 0.3, "phrase(0.6)": 0.6}
    oof = {k: np.empty(len(df), dtype=object) for k in specs}
    selected_sizes = []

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

        cvec = CountVectorizer(
            lowercase=True, ngram_range=(2, 4), min_df=2,
            max_features=500_000, binary=True,
            token_pattern=r"(?u)\b\w[\w'-]+\b",
        )
        Ptr = cvec.fit_transform(tr["text"])
        Pva = cvec.transform(va["text"])
        keep, _ = select_phrases(
            Ptr, tr["model"].tolist(), tr["prompt_id"].tolist(),
            min_prompts=args.min_prompts, top_k=args.top_k,
        )
        selected_sizes.append(len(keep))
        Ptr = Ptr[:, keep]
        Pva = Pva[:, keep]
        print(f"fold {fold}: 选出 {len(keep)} 个词组，"
              f"候选 {Ptr.shape[1]}，用时 {time.time()-t0:.0f}s", flush=True)

        for name, w in specs.items():
            if w is None:
                Xa, Xb = Xtr, Xva
            else:
                Xa = hstack([Xtr, Ptr * w], format="csr")
                Xb = hstack([Xva, Pva * w], format="csr")
            clf = LinearSVC(C=1.0, class_weight="balanced", max_iter=5000, random_state=SEED)
            clf.fit(Xa, y[tr_idx])
            oof[name][va_idx] = clf.predict(Xb)

    print(f"\n平均选出 {np.mean(selected_sizes):.0f} 个词组")
    print("=== 结果 ===")
    for name in specs:
        print(f"{name:14s} {balanced_accuracy_score(y, oof[name]):.4f}")


if __name__ == "__main__":
    main()
