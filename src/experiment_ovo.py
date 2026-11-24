"""
One-vs-One（OVO）实验：GPT 全部 5 个模型。

动机：5 类全局模型只有 0.420，但两两二分类大多在 0.60~0.84。
把 10 个 pairwise 分类器组合起来，可能比单个 5 类模型更好。
"""

from __future__ import annotations

import sys
import time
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
MODELS = ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra"]


def main():
    df = pd.read_csv(ROOT / "data" / "train.csv")
    sub = df[df["model"].isin(MODELS)].reset_index(drop=True)
    y = sub["model"].to_numpy()
    sgkf = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)

    oof_vote = np.empty(len(sub), dtype=object)
    oof_bt = np.empty(len(sub), dtype=object)
    t0 = time.time()

    for tr_idx, va_idx in sgkf.split(sub["text"], y, groups=sub["prompt_id"]):
        tr_text = sub["text"].iloc[tr_idx]
        va_text = sub["text"].iloc[va_idx]
        votes = np.zeros((len(va_idx), len(MODELS)))
        bt = np.zeros((len(va_idx), len(MODELS)))

        for i, j in combinations(range(len(MODELS)), 2):
            a, b = MODELS[i], MODELS[j]
            mask = sub["model"].iloc[tr_idx].isin([a, b]).to_numpy()
            pipe = build_pipeline()
            pipe.fit(tr_text.iloc[np.where(mask)[0]], y[tr_idx][mask])
            s = pipe.decision_function(va_text)  # >0 偏向 b
            votes[:, j] += (s > 0).astype(int)
            votes[:, i] += (s <= 0).astype(int)
            bt[:, j] += s
            bt[:, i] -= s

        oof_vote[va_idx] = [MODELS[k] for k in votes.argmax(1)]
        oof_bt[va_idx] = [MODELS[k] for k in bt.argmax(1)]
        print("fold done", flush=True)

    print(f"\n耗时 {time.time()-t0:.0f}s")
    print("5 类全局（对照）: 0.4200")
    print("OVO 投票        :", round(balanced_accuracy_score(y, oof_vote), 4))
    print("OVO Bradley-Terry:", round(balanced_accuracy_score(y, oof_bt), 4))


if __name__ == "__main__":
    main()
