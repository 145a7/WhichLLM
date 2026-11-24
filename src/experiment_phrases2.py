"""
方案 A v2：更严格的模型专属词组筛选。

v1 的问题：`of the`、`it is` 这类通用词组也能拿高分，加进去只是噪声。
v2 改成：
  - 3~5 元词组（避免大量通用二元组）
  - 要求词组在 >=5 个不同 prompt 上出现
  - 要求某个模型占该词组总出现次数的 >=18%（share）
  - 去掉完全由停用词组成的词组
  - 选出的词组用 TF-IDF（而不是二值）表示
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer, TfidfTransformer
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from improved import FeatureBuilder, cluster_prompts  # noqa: E402

SEED = 42
FOLDS = 5


def select_phrases(Xp, models, prompts, min_prompts=5, min_share=0.18,
                   min_total=10, top_k=800):
    uniq_models = sorted(set(models))
    uniq_prompts = sorted(set(prompts))
    mi = {m: i for i, m in enumerate(uniq_models)}
    pi = {p: i for i, p in enumerate(uniq_prompts)}
    n_groups = len(uniq_models) * len(uniq_prompts)
    group_ids = np.array([mi[m] * len(uniq_prompts) + pi[p] for m, p in zip(models, prompts)])

    G = csr_matrix(
        (np.ones(len(group_ids), dtype=np.float32), (np.arange(len(group_ids)), group_ids)),
        shape=(len(group_ids), n_groups),
    )
    presence = ((G.T @ Xp) > 0).astype(np.float32)  # (n_groups, V)

    pres_by_model = np.zeros((len(uniq_models), Xp.shape[1]), dtype=np.float32)
    total_by_model = np.zeros((len(uniq_models), Xp.shape[1]), dtype=np.float32)
    for m in range(len(uniq_models)):
        rows = [m * len(uniq_prompts) + j for j in range(len(uniq_prompts))]
        pres_by_model[m] = np.asarray(presence[rows].sum(axis=0)).ravel()
        total_by_model[m] = np.asarray(Xp[np.array(models) == uniq_models[m]].sum(axis=0)).ravel()

    max_pres = pres_by_model.max(axis=0)
    total_all = total_by_model.sum(axis=0)
    share = total_by_model.max(axis=0) / (total_all + 1.0)
    eligible = (max_pres >= min_prompts) & (share >= min_share) & (total_all >= min_total)

    score = max_pres * np.log1p(share * len(uniq_models))
    score[~eligible] = -1.0
    order = np.argsort(-score)
    return order[:top_k], score, share, max_pres


def main():
    df = pd.read_csv(ROOT / "data" / "train.csv")
    y = df["model"].to_numpy()
    sgkf = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)

    specs = {"sparse": None, "phrase_tfidf(0.2)": 0.2, "phrase_tfidf(0.4)": 0.4}
    oof = {k: np.empty(len(df), dtype=object) for k in specs}
    kept_counts = []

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
            lowercase=True, ngram_range=(3, 5), min_df=3, max_features=300_000,
            binary=False, token_pattern=r"(?u)\b\w[\w'-]+\b",
        )
        Ctr = cvec.fit_transform(tr["text"])
        Cva = cvec.transform(va["text"])
        vocab = cvec.get_feature_names_out()

        keep, score, share, max_pres = select_phrases(
            Ctr, tr["model"].tolist(), tr["prompt_id"].tolist(),
            min_prompts=5, min_share=0.18, min_total=10, top_k=800,
        )
        # 去掉纯停用词短语
        clean = [i for i in keep if not all(w in ENGLISH_STOP_WORDS for w in vocab[i].split())]
        keep = np.array(clean[:800])
        kept_counts.append(len(keep))
        print(f"fold {fold}: 选出 {len(keep)} 个词组 / 候选 {Ctr.shape[1]}，"
              f"用时 {time.time()-t0:.0f}s", flush=True)

        Ptr = Ctr[:, keep]
        Pva = Cva[:, keep]
        tf = TfidfTransformer(sublinear_tf=True).fit(Ptr)
        Ptr, Pva = tf.transform(Ptr), tf.transform(Pva)

        for name, w in specs.items():
            if w is None:
                Xa, Xb = Xtr, Xva
            else:
                Xa = hstack([Xtr, Ptr * w], format="csr")
                Xb = hstack([Xva, Pva * w], format="csr")
            clf = LinearSVC(C=1.0, class_weight="balanced", max_iter=5000, random_state=SEED)
            clf.fit(Xa, y[tr_idx])
            oof[name][va_idx] = clf.predict(Xb)

    print(f"\n平均选出 {np.mean(kept_counts):.0f} 个词组")
    print("=== 结果 ===")
    for name in specs:
        print(f"{name:22s} {balanced_accuracy_score(y, oof[name]):.4f}")


if __name__ == "__main__":
    main()
