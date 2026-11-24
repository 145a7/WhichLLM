"""
分层分类实验：
1. 先分 6 个实验室（lab），再在实验室内分具体模型；
2. 与 18 类全局模型对比；
3. 所有划分仍按 prompt_id 分组。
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
TEMP = 2.0  # 把 SVM decision_function 转成概率时的温度


def lab_of(model: str) -> str:
    if model.startswith("claude"):
        return "anthropic"
    if model.startswith("gemini"):
        return "google"
    if model.startswith("gpt"):
        return "openai"
    if model.startswith("qwen"):
        return "alibaba"
    if model.startswith("glm"):
        return "zhipu"
    if model.startswith("kimi"):
        return "moonshot"
    raise ValueError(model)


def fit_scores(text_train, y_train, text_valid):
    pipe = build_pipeline()
    pipe.fit(text_train, y_train)
    s = pipe.decision_function(text_valid)
    if s.ndim == 1:  # 二分类时 decision_function 是一维
        s = np.column_stack([-s, s])
    return pipe, softmax(s * TEMP, axis=1)


def main():
    df = pd.read_csv(ROOT / "data" / "train.csv")
    df["lab"] = df["model"].map(lab_of)
    models = sorted(df["model"].unique())
    labs = sorted(df["lab"].unique())
    midx = {m: i for i, m in enumerate(models)}
    lidx = {l: i for i, l in enumerate(labs)}

    y = df["model"].map(midx).to_numpy()
    ylab = df["lab"].map(lidx).to_numpy()

    sgkf = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    flat_oof = np.empty(len(df), dtype=int)
    hier_oof = np.empty(len(df), dtype=int)
    hier_hard_oof = np.empty(len(df), dtype=int)
    lab_true, lab_pred = [], []

    for k, (tr_idx, va_idx) in enumerate(
        sgkf.split(df["text"], y, groups=df["prompt_id"]), start=1
    ):
        t0 = time.time()
        tr_text = df["text"].iloc[tr_idx]
        va_text = df["text"].iloc[va_idx]

        # 18 类全局模型
        _, p_flat = fit_scores(tr_text, y[tr_idx], va_text)
        flat_oof[va_idx] = p_flat.argmax(1)

        # 6 类 lab 模型
        _, p_lab = fit_scores(tr_text, ylab[tr_idx], va_text)
        lab_pred.extend(p_lab.argmax(1).tolist())
        lab_true.extend(ylab[va_idx].tolist())

        # 每个 lab 内部再训练一个模型
        within = {}
        for lab in labs:
            # qwen / kimi 实验室只有 1 个模型，不需要再分，概率恒为 1
            if df.loc[df["lab"] == lab, "model"].nunique() < 2:
                within[lab] = np.ones((len(va_idx), 1))
                continue
            lab_mask = (df["lab"].iloc[tr_idx] == lab).to_numpy()
            if lab_mask.sum() < 20:
                continue
            _, p_within = fit_scores(
                tr_text.iloc[np.where(lab_mask)[0]],
                y[tr_idx][lab_mask],
                va_text,
            )
            within[lab] = p_within

        # soft 分层：P(model) = P(lab) * P(model | lab)
        p_hier = np.zeros((len(va_idx), len(models)))
        for lab in labs:
            li = lidx[lab]
            members = [midx[m] for m in models if lab_of(m) == lab]
            p_hier[:, members] = p_lab[:, [li]] * within[lab]
        hier_oof[va_idx] = p_hier.argmax(1)

        # hard 分层：先选 lab，再在该 lab 内选 model
        pred_lab = p_lab.argmax(1)
        pred_hard = np.empty(len(va_idx), dtype=int)
        for i, li in enumerate(pred_lab):
            lab = labs[li]
            members = [midx[m] for m in models if lab_of(m) == lab]
            local = within[lab][i]
            pred_hard[i] = members[int(local.argmax())]
        hier_hard_oof[va_idx] = pred_hard
        print(f"fold {k} done {time.time()-t0:.0f}s", flush=True)

    print("\n=== 结果（5 折 OOF）===")
    print("18 类全局           :", round(balanced_accuracy_score(y, flat_oof), 4))
    print("分层 soft 融合      :", round(balanced_accuracy_score(y, hier_oof), 4))
    print("分层 hard 路由      :", round(balanced_accuracy_score(y, hier_hard_oof), 4))
    print("6 类 lab 准确率     :", round(balanced_accuracy_score(lab_true, lab_pred), 4))

    from sklearn.metrics import confusion_matrix
    print("\nlab 混淆矩阵（行=真实，列=预测）")
    print(pd.DataFrame(confusion_matrix(lab_true, lab_pred), index=labs, columns=labs).to_string())

    # 保存 OOF 预测，方便后续融合
    out = ROOT / "outputs"
    np.savez(out / "hier_oof.npz", y=y, flat=flat_oof, hier=hier_oof, hard=hier_hard_oof,
             lab_true=np.array(lab_true), lab_pred=np.array(lab_pred), models=np.array(models))


if __name__ == "__main__":
    main()
