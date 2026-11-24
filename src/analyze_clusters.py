"""
小圈子专项实验：
- 对易混模型组单独训练 3/5 类分类器，看是否比 18 类全局模型更容易分；
- 比较 full / style-only / word+char 三种特征；
- 所有实验仍按 prompt_id 分组，避免主题泄漏。
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from baseline import StyleFeatures, build_pipeline  # noqa: E402

SEED = 42
FOLDS = 5

CLUSTERS = {
    "gpt_5.6_trio": ["gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra"],
    "gpt_all_5": ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra"],
    "gpt_kimi_qwen_7": [
        "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
        "kimi-k3", "qwen3.8-max",
    ],
    "claude_glm_7": [
        "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
        "glm-5.3", "glm-5.3-flash",
    ],
    "gemini_4": [
        "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
    ],
    "kimi_qwen_gpt55": ["kimi-k3", "qwen3.8-max", "gpt-5.5"],
    "gemini_flash_3": ["gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"],
    "glm_pair": ["glm-5.3", "glm-5.3-flash"],
}


def run_cluster(df, name, models):
    sub = df[df["model"].isin(models)].reset_index(drop=True)
    y = sub["model"].to_numpy()
    print(f"\n=== {name}: {models} ===")
    print("样本数:", len(sub), "prompt 数:", sub.prompt_id.nunique())

    sgkf = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    oof = np.empty(len(sub), dtype=object)
    t0 = time.time()
    for tr_idx, va_idx in sgkf.split(sub["text"], y, groups=sub["prompt_id"]):
        pipe = build_pipeline()
        pipe.fit(sub["text"].iloc[tr_idx], y[tr_idx])
        oof[va_idx] = pipe.predict(sub["text"].iloc[va_idx])
    score = balanced_accuracy_score(y, oof)
    print(f"full 特征 3/5 类 OOF Balanced Acc: {score:.4f}  ({time.time()-t0:.0f}s)")

    labels = sorted(set(y))
    cm = confusion_matrix(y, oof, labels=labels)
    rec = cm.diagonal() / np.maximum(cm.sum(1), 1)
    for m, r in zip(labels, rec):
        print(f"  {m:24s} recall={r:.3f}")
    print("  混淆矩阵:")
    print(pd.DataFrame(cm, index=labels, columns=labels).to_string())


def main():
    df = pd.read_csv(ROOT / "data" / "train.csv")
    for name, models in CLUSTERS.items():
        run_cluster(df, name, models)


if __name__ == "__main__":
    main()
