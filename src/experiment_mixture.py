"""
混淆簇专家 + 全局模型融合实验。

思路：不按实验室硬分层（lab 只有 0.55），而是按混淆关系分成 3 个互斥簇：
  S1: GPT 5 个 + Kimi + Qwen（7 类）
  S2: Claude 5 个 + GLM 2 个（7 类）
  S3: Gemini 4 个（4 类）
全局 18 类模型给出簇概率质量，簇内专家给出具体模型概率，再按 alpha 融合。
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

SEED = 42
FOLDS = 5
TEMP = 2.0

CLUSTERS = {
    "gpt_kimi_qwen": [
        "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
        "kimi-k3", "qwen3.8-max",
    ],
    "claude_glm": [
        "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5",
        "claude-sonnet-5", "glm-5.3", "glm-5.3-flash",
    ],
    "gemini": [
        "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
    ],
}


def scores_to_proba(pipe, texts):
    s = pipe.decision_function(texts)
    if s.ndim == 1:
        s = np.column_stack([-s, s])
    return softmax(s * TEMP, axis=1)


def main():
    df = pd.read_csv(ROOT / "data" / "train.csv")
    models = sorted(df["model"].unique())
    midx = {m: i for i, m in enumerate(models)}
    y = df["model"].map(midx).to_numpy()

    sgkf = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    p_global = np.zeros((len(df), len(models)))
    p_spec = {name: np.zeros((len(df), len(models))) for name in CLUSTERS}

    for k, (tr_idx, va_idx) in enumerate(
        sgkf.split(df["text"], y, groups=df["prompt_id"]), start=1
    ):
        t0 = time.time()
        tr_text = df["text"].iloc[tr_idx]
        va_text = df["text"].iloc[va_idx]

        pipe = build_pipeline()
        pipe.fit(tr_text, y[tr_idx])
        p_global[va_idx] = scores_to_proba(pipe, va_text)

        for name, members in CLUSTERS.items():
            mask = df["model"].iloc[tr_idx].isin(members).to_numpy()
            sub_pipe = build_pipeline()
            sub_pipe.fit(tr_text.iloc[np.where(mask)[0]], y[tr_idx][mask])
            p_sub = scores_to_proba(sub_pipe, va_text)
            cols = [midx[m] for m in members]
            p_spec[name][np.ix_(va_idx, cols)] = p_sub
        print(f"fold {k} done {time.time()-t0:.0f}s", flush=True)

    print("\n=== 融合结果（5 折 OOF）===")
    base = balanced_accuracy_score(y, p_global.argmax(1))
    print(f"alpha=0（纯全局）: {base:.4f}")

    for alpha in [0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0]:
        p = (1 - alpha) * p_global.copy()
        for name, members in CLUSTERS.items():
            cols = [midx[m] for m in members]
            mass = p_global[:, cols].sum(axis=1, keepdims=True)  # 全局模型认为属于该簇的概率
            p[:, cols] += alpha * mass * p_spec[name][:, cols]
        score = balanced_accuracy_score(y, p.argmax(1))
        print(f"alpha={alpha:.1f}: {score:.4f}")

    # 硬重排：全局 top1/top2 落在同一簇时，用簇专家决定
    pred = p_global.argmax(1)
    top2 = np.argsort(-p_global, axis=1)[:, :2]
    changed = 0
    for i in range(len(df)):
        a, b = top2[i]
        for name, members in CLUSTERS.items():
            cols = [midx[m] for m in members]
            if a in cols and b in cols:
                local = p_spec[name][i, cols]
                new = cols[int(local.argmax())]
                if new != pred[i]:
                    changed += 1
                    pred[i] = new
                break
    print(f"硬重排（top2 同簇）: {balanced_accuracy_score(y, pred):.4f}  (改判 {changed} 条)")


if __name__ == "__main__":
    main()
