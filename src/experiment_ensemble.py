"""
集成实验：baseline（绝对风格）+ improved（prompt 相对风格）。

两者使用相同的词/字符 TF-IDF，但 improved 多了组内中心化风格，
误差可能互补。用 OOF 概率平均，找最佳权重。
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from baseline import build_pipeline  # noqa: E402
from improved import FeatureBuilder, cluster_prompts  # noqa: E402

SEED = 42
FOLDS = 5


def main():
    df = pd.read_csv(ROOT / "data" / "train.csv")
    y = df["model"].to_numpy()
    classes = sorted(df["model"].unique())
    midx = {m: i for i, m in enumerate(classes)}
    yi = np.array([midx[v] for v in y])
    sgkf = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)

    p_base = np.zeros((len(df), len(classes)))
    p_imp = np.zeros((len(df), len(classes)))

    for k, (tr_idx, va_idx) in enumerate(
        sgkf.split(df["text"], yi, groups=df["prompt_id"]), start=1
    ):
        t0 = time.time()
        tr = df.iloc[tr_idx].reset_index(drop=True)
        va = df.iloc[va_idx].reset_index(drop=True)

        base = build_pipeline()
        base.fit(tr["text"], tr["model"])
        p_base[va_idx] = softmax(base.decision_function(va["text"]) * 2.0, axis=1)

        builder = FeatureBuilder()
        Xtr = builder.fit_transform(tr["text"], tr["prompt_id"].to_numpy())
        groups = cluster_prompts(va["text"].tolist())
        Xva = builder.transform(va["text"], groups)
        from sklearn.svm import LinearSVC
        clf = LinearSVC(C=1.0, class_weight="balanced", max_iter=5000, random_state=SEED)
        clf.fit(Xtr, tr["model"])
        p_imp[va_idx] = softmax(clf.decision_function(Xva) * 2.0, axis=1)
        print(f"fold {k} done {time.time()-t0:.0f}s", flush=True)

    print("\n=== OOF ===")
    print("baseline :", round(balanced_accuracy_score(yi, p_base.argmax(1)), 4))
    print("improved :", round(balanced_accuracy_score(yi, p_imp.argmax(1)), 4))
    for w in [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]:
        p = w * p_base + (1 - w) * p_imp
        print(f"blend baseline={w:.1f}: {balanced_accuracy_score(yi, p.argmax(1)):.4f}")


if __name__ == "__main__":
    main()
