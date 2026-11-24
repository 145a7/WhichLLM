"""
方案 A v3：skip-gram（非相邻词对）。

v2 只抓连续 3~5 元词组，已被 word TF-IDF 覆盖。
这里抓“a ... b”非相邻共现：同一句内，间隔 2~4 个词的词对 a__b，
再做跨 prompt 稳定性筛选，看是否能补上长距离“口头禅”。
"""

from __future__ import annotations

import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer, TfidfTransformer
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from improved import FeatureBuilder, cluster_prompts  # noqa: E402
from experiment_phrases2 import select_phrases  # noqa: E402

SEED = 42
FOLDS = 5
WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")


class SkipGramAnalyzer:
    """CountVectorizer 的自定义 analyzer：输出同句内间隔 2~4 的词对。"""

    def __init__(self, max_gap=4, max_per_doc=2000):
        self.max_gap = max_gap
        self.max_per_doc = max_per_doc

    def __call__(self, doc):
        out = []
        for sent in re.split(r"(?<=[.!?])\s+", str(doc)):
            words = [w.lower() for w in WORD_RE.findall(sent)]
            for i, a in enumerate(words):
                for gap in range(2, self.max_gap + 1):
                    j = i + gap
                    if j >= len(words):
                        break
                    b = words[j]
                    if a in ENGLISH_STOP_WORDS and b in ENGLISH_STOP_WORDS:
                        continue
                    out.append(f"{a}__{b}")
                    if len(out) >= self.max_per_doc:
                        return out
        return out


def main():
    df = pd.read_csv(ROOT / "data" / "train.csv")
    y = df["model"].to_numpy()
    sgkf = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)

    specs = {"sparse": None, "skipgram(0.2)": 0.2, "skipgram(0.4)": 0.4}
    oof = {k: np.empty(len(df), dtype=object) for k in specs}
    kept_counts = []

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

        cvec = CountVectorizer(
            analyzer=SkipGramAnalyzer(max_gap=4), min_df=3,
            max_features=300_000, binary=True,
        )
        Ctr = cvec.fit_transform(tr["text"])
        Cva = cvec.transform(va["text"])
        keep, score, share, max_pres = select_phrases(
            Ctr, tr["model"].tolist(), tr["prompt_id"].tolist(),
            min_prompts=5, min_share=0.18, min_total=10, top_k=600,
        )
        kept_counts.append(len(keep))
        print(f"fold {fold}: 选出 {len(keep)} 个 skip-gram / 候选 {Ctr.shape[1]}，"
              f"用时 {time.time()-t0:.0f}s", flush=True)

        Ptr = Ctr[:, keep]
        Pva = Cva[:, keep]
        tf = TfidfTransformer(sublinear_tf=True).fit(Ptr)
        Ptr, Pva = tf.transform(Ptr), tf.transform(Pva)

        for name, w in specs.items():
            if w is None:
                Xa, Xb = Xtr, Xva
            else:
                Xa = hstack([Xtr, Ptr * w], format="csr")
                Xb = hstack([Xva, Pva * w], format="csr")
            clf = LinearSVC(C=1.0, class_weight="balanced", max_iter=5000, random_state=SEED)
            clf.fit(Xa, y[tr_idx])
            oof[name][va_idx] = clf.predict(Xb)

    print(f"\n平均选出 {np.mean(kept_counts):.0f} 个 skip-gram")
    print("=== 结果 ===")
    for name in specs:
        print(f"{name:18s} {balanced_accuracy_score(y, oof[name]):.4f}")


if __name__ == "__main__":
    main()
