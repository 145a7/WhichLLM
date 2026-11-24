"""
最终方案：sparse SVC + DeBERTa embedding 多模型 log 融合。

组件（5 折；测试集用 5 折模型概率平均）：
  - sparse：词/字符 TF-IDF + 绝对/组内相对风格，LinearSVC；
  - 每个 embedding tag 接 LDA 和 LogisticRegression：
      tag ∈ base-L384-mean / base-L384-last4 / small-L384-mean
      输入 = [E, 组内中心化 E]

融合：p ∝ ∏ p_i^{w_i}，权重来自 OOF 坐标上升。
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from improved import FeatureBuilder, center_by_groups, cluster_prompts  # noqa: E402

SEED = 42
FOLDS = 5
TAGS = [
    "deberta_base_L384_mean",
    "deberta_base_L384_last4",
    "deberta_small_L384_mean",
    "deberta_large_L384_mean",
]
WEIGHTS = {
    "sparse": 0.556,
    "deberta_base_L384_mean|lda": 0.0,
    "deberta_base_L384_mean|lr": 0.048,
    "deberta_base_L384_last4|lda": 0.048,
    "deberta_base_L384_last4|lr": 0.048,
    "deberta_small_L384_mean|lda": 0.0,
    "deberta_small_L384_mean|lr": 0.048,
    "deberta_large_L384_mean|lda": 0.102,
    "deberta_large_L384_mean|lr": 0.149,
}


def fit_embed(E, tr, va, test, groups_va, groups_te):
    """返回 (valid_probs, test_probs) 两个 dict。"""
    tr_idx = tr["_row"].to_numpy()
    va_idx = va["_row"].to_numpy()
    te_idx = test["_row"].to_numpy()

    sc = StandardScaler().fit(E[tr_idx])
    Etr, Eva, Ete = sc.transform(E[tr_idx]), sc.transform(E[va_idx]), sc.transform(E[te_idx])

    ctr = center_by_groups(Etr, tr["prompt_id"].to_numpy())
    cva = center_by_groups(Eva, groups_va)
    cte = center_by_groups(Ete, groups_te)
    csc = StandardScaler().fit(ctr)

    Xtr = np.hstack([Etr, csc.transform(ctr)])
    Xva = np.hstack([Eva, csc.transform(cva)])
    Xte = np.hstack([Ete, csc.transform(cte)])

    lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    lda.fit(Xtr, tr["model"])
    lr = LogisticRegression(C=0.1, class_weight="balanced", max_iter=3000)
    lr.fit(Xtr, tr["model"])
    return {"lda": lda.predict_proba(Xva), "lr": lr.predict_proba(Xva)}, \
           {"lda": lda.predict_proba(Xte), "lr": lr.predict_proba(Xte)}


def predict_components(tr, va, test, test_groups, Ems):
    Pva, Pte = {}, {}

    builder = FeatureBuilder()
    Xtr = builder.fit_transform(tr["text"], tr["prompt_id"].to_numpy())
    groups_va = cluster_prompts(va["text"].tolist())
    Xva = builder.transform(va["text"], groups_va)
    Xte = builder.transform(test["text"], test_groups)

    svc = LinearSVC(C=1.0, class_weight="balanced", max_iter=5000, random_state=SEED)
    svc.fit(Xtr, tr["model"])
    Pva["sparse"] = softmax(svc.decision_function(Xva) * 2.0, axis=1)
    Pte["sparse"] = softmax(svc.decision_function(Xte) * 2.0, axis=1)

    for tag in TAGS:
        va_p, te_p = fit_embed(Ems[tag], tr, va, test, groups_va, test_groups)
        for clf in ("lda", "lr"):
            Pva[f"{tag}|{clf}"] = va_p[clf]
            Pte[f"{tag}|{clf}"] = te_p[clf]
    return Pva, Pte


def blend(P, keys):
    L = np.stack([np.log(P[k] + 1e-9) for k in keys], axis=0)
    w = np.array([WEIGHTS[k] for k in keys], dtype=np.float64)
    w = w / w.sum()
    return np.exp((w[:, None, None] * L).sum(0))


def write_submission(test, pred, sample, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    if sample is not None:
        sub = sample[["id"]].copy()
        mapping = dict(zip(test["id"], pred))
        missing = [i for i in sub["id"] if i not in mapping]
        assert not missing, f"有 {len(missing)} 个测试 id 没有预测"
        sub["model"] = sub["id"].map(mapping)
    else:
        sub = pd.DataFrame({"id": test["id"], "model": pred})
    sub.to_parquet(out_dir / "final_submission.parquet", index=False)
    sub.to_csv(out_dir / "final_submission.csv", index=False)
    if Path("/kaggle/working").exists():
        sub.to_parquet("/kaggle/working/submission.parquet", index=False)
        print("已写出 /kaggle/working/submission.parquet")
    print(f"已写出 {out_dir/'final_submission.parquet'}（{len(sub)} 行）")
    print(sub.head().to_string(index=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=str(ROOT / "data"))
    parser.add_argument("--output-dir", default=str(ROOT / "outputs"))
    args = parser.parse_args()

    train = pd.read_csv(Path(args.data_dir) / "train.csv").reset_index(drop=True)
    test = pd.read_csv(Path(args.data_dir) / "test.csv").reset_index(drop=True)
    train["_row"] = np.arange(len(train))
    test["_row"] = np.arange(len(test))
    sample_path = Path(args.data_dir) / "sample_submission.parquet"
    sample = pd.read_parquet(sample_path) if sample_path.exists() else None

    classes = sorted(train["model"].unique())
    yidx = np.array([classes.index(v) for v in train["model"]])
    Ems = {t: np.load(ROOT / "outputs" / f"emb_{t}_train.npy") for t in TAGS}
    test_groups = cluster_prompts(test["text"].tolist())
    print(f"test 聚类组数: {0 if test_groups is None else len(np.unique(test_groups))}")

    keys = ["sparse"] + [f"{t}|{c}" for t in TAGS for c in ("lda", "lr")]
    oof = {k: np.zeros((len(train), len(classes))) for k in keys}
    test_sum = {k: np.zeros((len(test), len(classes))) for k in keys}

    sgkf = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    for fold, (tr_idx, va_idx) in enumerate(
        sgkf.split(train["text"], yidx, groups=train["prompt_id"]), start=1
    ):
        t0 = time.time()
        tr = train.iloc[tr_idx].copy()
        va = train.iloc[va_idx].copy()
        Pva, Pte = predict_components(tr, va, test, test_groups, Ems)
        for k in keys:
            oof[k][va_idx] = Pva[k]
            test_sum[k] += Pte[k] / FOLDS
        print(f"fold {fold} done {time.time()-t0:.0f}s", flush=True)

    P_oof = blend(oof, keys)
    print("\nOOF 单模型/融合：")
    for k in keys:
        print(f"  {k:38s} {balanced_accuracy_score(yidx, oof[k].argmax(1)):.4f}")
    print(f"  {'BLEND':38s} {balanced_accuracy_score(yidx, P_oof.argmax(1)):.4f}")

    pred = [classes[i] for i in blend(test_sum, keys).argmax(1)]
    write_submission(test, pred, sample, Path(args.output_dir))


if __name__ == "__main__":
    main()
