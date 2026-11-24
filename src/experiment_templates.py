"""
修正版：模型独有“句首/句尾模板”特征。

完整句子骨架在 150 个 prompt 上复现太少（最多 2 次），不适合做特征；
句首/句尾 4-token 模板有一定复现，且可以做排他筛选。
本脚本：
1. 预计算每条文本的 skeleton/opener/closer 计数；
2. 每折只在训练集上选“某模型 >=3 个 prompt、其他模型 <=1 个 prompt”的排他模板；
3. 用 TF-IDF 表示，拼到 improved 特征上做分组 CV。
"""

from __future__ import annotations

import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from improved import FeatureBuilder, cluster_prompts  # noqa: E402
from mine_templates import templates_of  # noqa: E402

SEED = 42
FOLDS = 5


def select_exclusive(counts_list, models, prompts, min_pres=3, max_second=1, top_k=250):
    """counts_list: 每个 doc 一个 Counter；返回排他模板列表。"""
    occur = defaultdict(lambda: defaultdict(set))
    for cnt, model, prompt in zip(counts_list, models, prompts):
        for t in cnt:
            occur[t][model].add(prompt)
    uniq_models = sorted(set(models))
    rows = []
    for t, per_model in occur.items():
        pres = [len(per_model.get(m, set())) for m in uniq_models]
        order = np.argsort(pres)[::-1]
        max_pres = pres[order[0]]
        second = pres[order[1]] if len(pres) > 1 else 0
        if max_pres >= min_pres and second <= max_second:
            rows.append((max_pres - second, max_pres, t))
    rows.sort(reverse=True)
    return [t for _, _, t in rows[:top_k]]


def matrix_from_counts(counts_list, templates):
    if not templates:
        return csr_matrix((len(counts_list), 1), dtype=np.float32)
    idx = {t: i for i, t in enumerate(templates)}
    rows, cols, data = [], [], []
    for r, cnt in enumerate(counts_list):
        for t, v in cnt.items():
            j = idx.get(t)
            if j is not None:
                rows.append(r); cols.append(j); data.append(v)
    return csr_matrix((data, (rows, cols)), shape=(len(counts_list), len(templates)),
                      dtype=np.float32)


def main():
    df = pd.read_csv(ROOT / "data" / "train.csv")
    y = df["model"].to_numpy()
    sgkf = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)

    # 所有文档预计算一次模板计数
    sk_all, op_all, cl_all = [], [], []
    for text in df["text"]:
        sk, op, cl = templates_of(text)
        sk_all.append(Counter(sk)); op_all.append(Counter(op)); cl_all.append(Counter(cl))
    print("模板预计算完成", flush=True)

    specs = {
        "sparse": [],
        "openers(0.2)": [("op", 0.2)],
        "openers+closers(0.2)": [("op", 0.2), ("cl", 0.2)],
        "all_templates(0.2)": [("op", 0.2), ("cl", 0.2), ("sk", 0.2)],
    }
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

        # 用训练折选模板，验证折不参与
        sk_keep = select_exclusive([sk_all[i] for i in tr_idx], tr["model"].tolist(),
                                   tr["prompt_id"].tolist())
        op_keep = select_exclusive([op_all[i] for i in tr_idx], tr["model"].tolist(),
                                   tr["prompt_id"].tolist())
        cl_keep = select_exclusive([cl_all[i] for i in tr_idx], tr["model"].tolist(),
                                   tr["prompt_id"].tolist())
        print(f"fold {fold}: sk={len(sk_keep)} op={len(op_keep)} cl={len(cl_keep)}", flush=True)

        mats = {}
        for name, keep, all_counts in [("sk", sk_keep, sk_all), ("op", op_keep, op_all),
                                       ("cl", cl_keep, cl_all)]:
            Ptr = matrix_from_counts([all_counts[i] for i in tr_idx], keep)
            Pva = matrix_from_counts([all_counts[i] for i in va_idx], keep)
            tf = TfidfTransformer(sublinear_tf=True).fit(Ptr)
            mats[name] = (tf.transform(Ptr), tf.transform(Pva))

        for sname, spec in specs.items():
            Xa, Xb = Xtr, Xva
            for key, w in spec:
                Xa = hstack([Xa, mats[key][0] * w], format="csr")
                Xb = hstack([Xb, mats[key][1] * w], format="csr")
            clf = LinearSVC(C=1.0, class_weight="balanced", max_iter=5000, random_state=SEED)
            clf.fit(Xa, y[tr_idx])
            oof[sname][va_idx] = clf.predict(Xb)
        print(f"fold {fold} done {time.time()-t0:.0f}s", flush=True)

    print("\n=== 结果 ===")
    for name in specs:
        print(f"{name:24s} {balanced_accuracy_score(y, oof[name]):.4f}")


if __name__ == "__main__":
    main()
