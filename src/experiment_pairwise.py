"""
成对（one-vs-one）可分性实验：
对 GPT-5.6 三兄弟、以及 GPT 全部 5 个模型，两两训练二分类器（按 prompt 分组 CV），
看 pairwise 是否比多分类更容易，以及 one-vs-one 是否有希望。
"""

from __future__ import annotations

import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from baseline import build_pipeline  # noqa: E402

SEED = 42
FOLDS = 5


def pairwise_acc(df, a, b):
    sub = df[df["model"].isin([a, b])].reset_index(drop=True)
    y = sub["model"].to_numpy()
    sgkf = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    oof = np.empty(len(sub), dtype=object)
    for tr_idx, va_idx in sgkf.split(sub["text"], y, groups=sub["prompt_id"]):
        pipe = build_pipeline()
        pipe.fit(sub["text"].iloc[tr_idx], y[tr_idx])
        oof[va_idx] = pipe.predict(sub["text"].iloc[va_idx])
    return balanced_accuracy_score(y, oof)


def main():
    df = pd.read_csv(ROOT / "data" / "train.csv")
    groups = {
        "GPT-5.6 trio": ["gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra"],
        "GPT all 5": ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra"],
    }
    for name, models in groups.items():
        print(f"\n=== {name} 两两二分类（chance=0.5）===")
        for a, b in combinations(models, 2):
            score = pairwise_acc(df, a, b)
            print(f"{a:16s} vs {b:16s}: {score:.3f}", flush=True)


if __name__ == "__main__":
    main()
