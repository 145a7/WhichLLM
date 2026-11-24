"""
把 DeBERTa embedding 拼到 improved 特征上，看是否有互补增益。

特征：
  sparse = 词/字符 TF-IDF + 绝对风格 + 组内相对风格（improved.py 的 FeatureBuilder）
  dense  = DeBERTa 冻结 embedding（标准化）
可选再加“组内中心化的 embedding”。
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from improved import FeatureBuilder, center_by_groups, cluster_prompts  # noqa: E402

SEED = 42
FOLDS = 5


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="deberta_base_L256")
    args = parser.parse_args()
    df = pd.read_csv(ROOT / "data" / "train.csv")
    E = np.load(ROOT / "outputs" / f"emb_{args.tag}_train.npy")
    y = df["model"].to_numpy()
    sgkf = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)

    specs = {
        "sparse": [],
        "E+cE": [("E", 1.0), ("cE", 1.0)],
        "sparse+E(0.3)": [("E", 0.3)],
        "sparse+cE(0.3)": [("cE", 0.3)],
        "sparse+E(0.3)+cE(0.3)": [("E", 0.3), ("cE", 0.3)],
        "sparse+E(0.6)+cE(0.6)": [("E", 0.6), ("cE", 0.6)],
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

        sc = StandardScaler().fit(E[tr_idx])
        Etr, Eva = sc.transform(E[tr_idx]), sc.transform(E[va_idx])
        ctr = center_by_groups(Etr, tr["prompt_id"].to_numpy())
        cva = center_by_groups(Eva, groups)
        # 中心化后重新标准化
        csc = StandardScaler().fit(ctr)
        ctr, cva = csc.transform(ctr), csc.transform(cva)

        blocks = {
            "E": (csr_matrix(Etr), csr_matrix(Eva)),
            "cE": (csr_matrix(ctr), csr_matrix(cva)),
        }
        for name, spec in specs.items():
            Xa = hstack([Xtr] + [blocks[k][0] * w for k, w in spec], format="csr")
            Xb = hstack([Xva] + [blocks[k][1] * w for k, w in spec], format="csr")
            clf = LinearSVC(C=1.0, class_weight="balanced", max_iter=5000, random_state=SEED)
            clf.fit(Xa, y[tr_idx])
            oof[name][va_idx] = clf.predict(Xb)
        print(f"fold {fold} done {time.time()-t0:.0f}s", flush=True)

    print("\n=== 结果 ===")
    for name in specs:
        print(f"{name:26s} {balanced_accuracy_score(y, oof[name]):.4f}")


if __name__ == "__main__":
    main()
