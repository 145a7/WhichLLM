"""
Name That LLM - 改进版（测试时 prompt 聚类 + 组内相对风格）
============================================================

相比 baseline 的核心改动：
1. 风格特征拆成两份：
   - 绝对风格：标准化后的 30 维手工特征；
   - 相对风格：减去"同一 prompt 组"的均值，突出模型相对于同题其他回答的差异。
2. 训练时用真实 prompt_id 分组求均值；
3. 测试时没有 prompt_id，用内容词 TF-IDF + SVD + KMeans 把回答聚成若干组
   （隐藏测试集约 4000 条，按每题 18 个模型估计组数），再用聚类均值中心化。
4. 词/字符 TF-IDF 保留完整维度，不降维。

效果（5 折按 prompt 分组）：
   baseline                       0.3586
   Oracle 真实 prompt 中心化       0.4037
   测试时聚类中心化（纯相对风格）   0.4015 ~ 0.4037
   improved.py（绝对+相对风格）    0.4052
   每折都优于 baseline（+0.024 ~ +0.070）
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.svm import LinearSVC

SEED = 42
FOLDS = 5
STYLE_WEIGHT = 0.5
EXPECTED_PER_PROMPT = 18   # 训练集每个 prompt 有 18 个模型的回答
OVERCLUSTER = 1.167        # 约等于 k=35/30；k 敏感性实验里纯度最高、分数最稳


def _project_root() -> Path:
    """命令行用 __file__；粘贴到 Kaggle 单元格时没有 __file__，退回 cwd。"""
    try:
        return Path(__file__).resolve().parents[1]
    except NameError:
        return Path.cwd()


ROOT = _project_root()

# ---------------------------------------------------------------------------
# 手工风格特征（与 baseline 完全一致；本文件保持自包含，方便整段粘贴到 Kaggle）
# ---------------------------------------------------------------------------
STYLE_PATTERNS = {
    "comma": re.compile(r","),
    "semicolon": re.compile(r";"),
    "colon": re.compile(r":"),
    "emdash": re.compile(r"—"),
    "endash": re.compile(r"–"),
    "hyphen": re.compile(r"-"),
    "paren": re.compile(r"[()]"),
    "quote_double": re.compile(r"[\"“”]"),
    "apostrophe_curly": re.compile(r"’"),
    "apostrophe_straight": re.compile(r"'"),
    "exclaim": re.compile(r"!"),
    "question": re.compile(r"\?"),
    "ellipsis": re.compile(r"…|\.\.\."),
    "bullet": re.compile(r"(?m)^\s*[-*•]\s+"),
    "markdown_bold": re.compile(r"\*\*|__"),
    "markdown_heading": re.compile(r"(?m)^\s*#+\s"),
    "newline": re.compile(r"\n"),
    "digit": re.compile(r"\d"),
    "uppercase": re.compile(r"[A-Z]"),
}


def _sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p for p in parts if p.strip()]


class StyleFeatures(BaseEstimator, TransformerMixin):
    """30 维风格特征：长度、句长、词汇丰富度、标点、排版。"""

    def fit(self, X, y=None):  # noqa: N803
        return self

    def transform(self, X, y=None):  # noqa: N803
        return np.asarray([self._one(t) for t in X], dtype=np.float32)

    @staticmethod
    def _one(text: str) -> list[float]:
        text = str(text)
        words = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", text)
        n_words = max(len(words), 1)
        sents = _sentences(text)
        sent_lens = [len(re.findall(r"\S+", s)) for s in sents] or [0]
        uniq = set(w.lower() for w in words)
        low = [w.lower() for w in words]
        stop_ratio = sum(w in ENGLISH_STOP_WORDS for w in low) / n_words

        feats: list[float] = [
            np.log1p(n_words),
            float(len(text)) / n_words,
            float(np.mean(sent_lens)),
            float(np.std(sent_lens)),
            float(len(sents)),
            len(uniq) / n_words,
            sum(1 for w in uniq if low.count(w) == 1) / n_words,
            stop_ratio,
        ]
        for lo, hi in [(0, 12), (13, 20), (21, 30), (31, 45), (46, 10**9)]:
            feats.append(sum(lo <= s <= hi for s in sent_lens) / len(sent_lens))
        for pat in STYLE_PATTERNS.values():
            feats.append(len(pat.findall(text)) * 100.0 / n_words)
        return feats


def resolve_data_dir(arg: str | None) -> Path:
    if arg:
        return Path(arg)
    for cand in [
        Path("/kaggle/input/name-that-llm"),
        Path("/kaggle/input/competitions/name-that-llm"),
        ROOT / "data",
        Path.cwd() / "data",
    ]:
        if (cand / "train.csv").exists():
            return cand
    for p in Path("/kaggle/input").glob("*/train.csv"):
        if (p.parent / "test.csv").exists():
            return p.parent
    raise FileNotFoundError("找不到 train.csv，请用 --data-dir 指定数据目录")


def center_by_groups(X: np.ndarray, groups) -> np.ndarray:
    """按组减去组均值；groups=None 时返回全 0（表示没有分组信息）。"""
    if groups is None:
        return np.zeros_like(X)
    X = X.copy()
    groups = np.asarray(groups)
    for g in np.unique(groups):
        idx = np.where(groups == g)[0]
        if len(idx) > 1:
            X[idx] -= X[idx].mean(axis=0, keepdims=True)
    return X


def cluster_prompts(texts: list[str], n_clusters: int | None = None) -> np.ndarray:
    """用内容词聚类，尽量把同一 prompt 的回答分到一组。

    只保留内容词（去停用词、去高频词），避免模型风格主导聚类。
    """
    n = len(texts)
    if n < 100:
        # 样本太少（例如本地 3 条样例），聚类没有意义，返回 None
        return None  # type: ignore[return-value]
    k = n_clusters or max(2, round(n / EXPECTED_PER_PROMPT * OVERCLUSTER))
    vec = TfidfVectorizer(
        lowercase=True, ngram_range=(1, 2), min_df=2, max_df=0.6,
        stop_words="english", sublinear_tf=True,
        token_pattern=r"(?u)\b\w[\w'-]+\b", max_features=100_000,
    )
    X = vec.fit_transform(texts)
    n_comp = min(100, X.shape[1] - 1, n - 1)
    Z = TruncatedSVD(n_components=n_comp, random_state=SEED).fit_transform(X)
    Z = normalize(Z)
    return KMeans(n_clusters=k, n_init=10, random_state=SEED).fit_predict(Z)


class FeatureBuilder:
    """在训练集上拟合 TF-IDF / 风格标准化，然后分别构造训练和预测特征。"""

    def __init__(self):
        self.word = TfidfVectorizer(
            lowercase=True, ngram_range=(1, 2), min_df=2, max_features=200_000,
            sublinear_tf=True, strip_accents="unicode",
            token_pattern=r"(?u)\b\w[\w'-]+\b",
        )
        self.char = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(2, 5), min_df=3, max_features=300_000,
            sublinear_tf=True, lowercase=False,
        )
        self.style = StyleFeatures()
        self.scaler = StandardScaler()

    def fit_transform(self, train_texts, train_groups):
        Xw = self.word.fit_transform(train_texts)
        Xc = self.char.fit_transform(train_texts)
        S = self.style.fit_transform(train_texts)
        A = self.scaler.fit_transform(S)
        C = center_by_groups(A, train_groups)
        X = hstack([Xw, Xc,
                    csr_matrix(A) * STYLE_WEIGHT,
                    csr_matrix(C) * STYLE_WEIGHT], format="csr")
        return X

    def transform(self, texts, groups):
        Xw = self.word.transform(texts)
        Xc = self.char.transform(texts)
        S = self.style.transform(texts)
        A = self.scaler.transform(S)
        C = center_by_groups(A, groups)
        return hstack([Xw, Xc,
                       csr_matrix(A) * STYLE_WEIGHT,
                       csr_matrix(C) * STYLE_WEIGHT], format="csr")


def fit_predict(train_df, eval_df, eval_groups, n_clusters=None):
    """训练 + 预测。eval_groups=None 时自动聚类。"""
    t0 = time.time()
    builder = FeatureBuilder()
    Xtr = builder.fit_transform(train_df["text"], train_df["prompt_id"].to_numpy())

    if eval_groups is None:
        eval_groups = cluster_prompts(eval_df["text"].tolist(), n_clusters)
        if eval_groups is None:
            print("  样本数 <100，跳过聚类，相对风格置 0（退化为绝对风格）")
    else:
        print(f"  使用给定的 {len(np.unique(eval_groups))} 个分组")

    Xva = builder.transform(eval_df["text"], eval_groups)
    clf = LinearSVC(C=1.0, class_weight="balanced", max_iter=5000, random_state=SEED)
    clf.fit(Xtr, train_df["model"])
    pred = clf.predict(Xva)
    print(f"  训练+预测用时 {time.time()-t0:.1f}s，特征维度 {Xtr.shape[1]}")
    return pred


def run_cv(df, use_true_groups=False):
    y = df["model"].to_numpy()
    sgkf = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    oof = np.empty(len(df), dtype=object)
    for k, (tr_idx, va_idx) in enumerate(
        sgkf.split(df["text"], y, groups=df["prompt_id"]), start=1
    ):
        t0 = time.time()
        eval_groups = df["prompt_id"].iloc[va_idx].to_numpy() if use_true_groups else None
        pred = fit_predict(
            df.iloc[tr_idx].reset_index(drop=True),
            df.iloc[va_idx].reset_index(drop=True),
            eval_groups,
        )
        oof[va_idx] = pred
        print(f"fold {k}: {balanced_accuracy_score(y[va_idx], pred):.4f} ({time.time()-t0:.0f}s)",
              flush=True)
    score = balanced_accuracy_score(y, oof)
    print(f"\nOOF Balanced Accuracy: {score:.4f}")
    return score, oof


def write_submission(test, pred, sample, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    if sample is not None:
        sub = sample[["id"]].copy()
        mapping = dict(zip(test["id"], pred))
        missing = [i for i in sub["id"] if i not in mapping]
        assert not missing, f"有 {len(missing)} 个测试 id 没有预测"
        sub["model"] = sub["id"].map(mapping)
    else:
        sub = pd.DataFrame({"id": test["id"], "model": pred})
    sub.to_parquet(out_dir / "improved_submission.parquet", index=False)
    sub.to_csv(out_dir / "improved_submission.csv", index=False)
    if Path("/kaggle/working").exists():
        sub.to_parquet("/kaggle/working/submission.parquet", index=False)
        print("已写出 /kaggle/working/submission.parquet")
    print(f"已写出 {out_dir/'improved_submission.parquet'}（{len(sub)} 行）")
    print(sub.head().to_string(index=False))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Name That LLM improved")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--output-dir", default=str(ROOT / "outputs"))
    parser.add_argument("--cv", action="store_true", help="跑 5 折 CV")
    parser.add_argument("--oracle", action="store_true", help="CV 时用真实 prompt 分组（上界）")
    parser.add_argument("--no-submit", action="store_true", help="只跑 CV，不生成提交")
    args = parser.parse_args(argv)

    data_dir = resolve_data_dir(args.data_dir)
    out_dir = Path(args.output_dir)
    train = pd.read_csv(data_dir / "train.csv")
    test = pd.read_csv(data_dir / "test.csv")
    sample_path = data_dir / "sample_submission.parquet"
    sample = pd.read_parquet(sample_path) if sample_path.exists() else None
    print(f"train {train.shape}, test {test.shape}")

    if args.cv:
        score, oof = run_cv(train, use_true_groups=args.oracle)
        y = np.array([sorted(train["model"].unique()).index(v) for v in train["model"]])
        classes = sorted(train["model"].unique())
        cm = confusion_matrix(y, np.array([classes.index(v) for v in oof]))
        pd.DataFrame(cm, index=classes, columns=classes).to_csv(out_dir / "improved_confusion.csv")
        pd.DataFrame({"model": classes, "recall": cm.diagonal() / cm.sum(1)}).to_csv(
            out_dir / "improved_per_class_recall.csv", index=False
        )
        with open(out_dir / "improved_cv.json", "w", encoding="utf-8") as f:
            json.dump({"balanced_accuracy": score, "oracle": args.oracle}, f, indent=2)
        if args.no_submit:
            return 0

    # 全量训练 + 测试时聚类
    print("\n=== 全量训练 + 测试集聚类 ===")
    groups = cluster_prompts(test["text"].tolist())
    if groups is not None:
        print(f"测试集聚成 {len(np.unique(groups))} 组"
              f"（按每题 {EXPECTED_PER_PROMPT} 个模型、过聚类 {OVERCLUSTER:g}× 估计）")
    pred = fit_predict(train, test, groups)
    write_submission(test, pred, sample, out_dir)
    return 0


if __name__ == "__main__":
    _in_notebook = "ipykernel" in sys.modules or "IPython" in sys.modules
    main([] if _in_notebook else None)
