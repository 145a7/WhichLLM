"""LDA 在拼接 embedding（large mean + last4 + base）上的 OOF。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from improved import center_by_groups, cluster_prompts  # noqa: E402

SEED = 42


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tags", nargs="+", required=True)
    args = parser.parse_args()
    df = pd.read_csv(ROOT / "data" / "train.csv")
    Es = [np.load(ROOT / "outputs" / f"emb_{t}_train.npy") for t in args.tags]
    y = df["model"].to_numpy()
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof = np.empty(len(df), dtype=object)
    for tr_idx, va_idx in sgkf.split(df["text"], y, groups=df["prompt_id"]):
        groups = cluster_prompts(df["text"].iloc[va_idx].tolist())
        tr_p = df["prompt_id"].iloc[tr_idx].to_numpy()
        blocks_tr, blocks_va = [], []
        for E in Es:
            sc = StandardScaler().fit(E[tr_idx])
            Etr, Eva = sc.transform(E[tr_idx]), sc.transform(E[va_idx])
            ctr = center_by_groups(Etr, tr_p)
            cva = center_by_groups(Eva, groups)
            csc = StandardScaler().fit(ctr)
            blocks_tr.append(Etr); blocks_tr.append(csc.transform(ctr))
            blocks_va.append(Eva); blocks_va.append(csc.transform(cva))
        Xtr = np.hstack(blocks_tr); Xva = np.hstack(blocks_va)
        lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
        lda.fit(Xtr, y[tr_idx])
        oof[va_idx] = lda.predict(Xva)
    print(args.tags, round(balanced_accuracy_score(y, oof), 4))


if __name__ == "__main__":
    main()
