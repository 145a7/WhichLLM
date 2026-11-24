"""
内容/语义类特征实验：
- 情绪（正负、喜/悲/怒/惧/惊）
- 比喻/感官意象（like / as if / 视觉听觉触觉词）
- 性格/语用（温暖-社交、果断-能动、谨慎）
用词表频率作为低维语义特征，接到 baseline 上做分组 CV，看是否真的有增益。
"""

from __future__ import annotations

import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from baseline import StyleFeatures, _sentences  # noqa: E402

SEED = 42
FOLDS = 5

LEX = {
    "positive": "good great wonderful beautiful hope love joy delight excellent remarkable "
                "brilliant profound meaningful alive bright warm gentle kind courage "
                "triumph wonder awe grateful generous peaceful harmony".split(),
    "negative": "bad terrible awful pain suffering fear death loss destroy collapse crisis "
                "cruel dark cold empty meaningless despair grief anger hate decay "
                "fragile broken silent lonely".split(),
    "joy": "joy happy delight smile laugh wonder beauty celebrate warmth hope grateful".split(),
    "sadness": "sad sorrow grief loss lonely cry tears mourn despair melancholy miss".split(),
    "anger": "anger angry rage furious hate violent fight conflict outrage cruel".split(),
    "fear": "fear afraid dread terror anxious worry threat danger risk panic".split(),
    "surprise": "surprise sudden shock unexpected astonishing remarkable strange curious".split(),
    "sensory": "see sight hear sound smell taste touch feel light dark color bright shadow "
               "texture warmth cold whisper echo".split(),
    "social": "we our us together community people share help care friend family "
              "relationship connect collective".split(),
    "agency": "must should will need require determine decide act build create "
              "control power force".split(),
    "hedge": "perhaps maybe might could seem appears likely possibly probably "
             "somewhat relatively arguably".split(),
}

SIMILE = re.compile(r"\b(like|as if|as though|imagine|seems? like|as \w+ as)\b", re.I)


class SemanticFeatures(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):  # noqa: N803
        return self

    def transform(self, X, y=None):  # noqa: N803
        rows = []
        for text in X:
            text = str(text)
            words = re.findall(r"[A-Za-z]+", text.lower())
            n = max(len(words), 1)
            counts = {k: sum(w in set(v) for w in words) * 100.0 / n for k, v in LEX.items()}
            pos, neg = counts["positive"], counts["negative"]
            rows.append([
                *counts.values(),
                pos - neg,
                (pos + 1) / (neg + 1),
                len(SIMILE.findall(text)) * 100.0 / n,
                len(_sentences(text)),
            ])
        return np.asarray(rows, dtype=np.float32)


def build(weight: float) -> Pipeline:
    feats = FeatureUnion(
        [
            ("word", TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2,
                                     max_features=200_000, sublinear_tf=True,
                                     strip_accents="unicode",
                                     token_pattern=r"(?u)\b\w[\w'-]+\b")),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3,
                                     max_features=300_000, sublinear_tf=True, lowercase=False)),
            ("style", Pipeline([("style", StyleFeatures()), ("scale", StandardScaler())])),
            ("sem", Pipeline([("sem", SemanticFeatures()), ("scale", StandardScaler())])),
        ],
        transformer_weights={"word": 1.0, "char": 1.0, "style": 0.5, "sem": weight},
    )
    return Pipeline([("features", feats),
                     ("clf", LinearSVC(C=1.0, class_weight="balanced",
                                       max_iter=5000, random_state=SEED))])


def evaluate(df, weight):
    y = df["model"].to_numpy()
    sgkf = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    oof = np.empty(len(df), dtype=object)
    t0 = time.time()
    for tr_idx, va_idx in sgkf.split(df["text"], y, groups=df["prompt_id"]):
        pipe = build(weight)
        pipe.fit(df["text"].iloc[tr_idx], y[tr_idx])
        oof[va_idx] = pipe.predict(df["text"].iloc[va_idx])
    score = balanced_accuracy_score(y, oof)
    print(f"sem weight={weight}: OOF {score:.4f} ({time.time()-t0:.0f}s)", flush=True)
    return score


def main():
    df = pd.read_csv(ROOT / "data" / "train.csv")
    for w in [0.3, 0.6]:
        evaluate(df, w)


if __name__ == "__main__":
    main()
