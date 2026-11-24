"""
模型独有句式挖掘（先做描述性检查，不急着加特征）。

做法：
1. 把每句转成“功能词骨架”：功能词保留，内容词替换成 `_`，标点保留。
   例如 "It is not merely a tool, it is a way of thinking."
   -> "it is not merely _ _ , it is _ _ of _"
2. 另外抽句首 4 个 token、句尾 4 个 token，作为 opener/closer。
3. 统计每个模板在“每个模型 × 每个 prompt”里是否出现；
4. 排他性分数 = 该模型出现的 prompt 数 - 其他模型里最大的 prompt 数；
   要求该模型 >=5 个 prompt，其他模型 <=2 个 prompt。
5. 打印每个模型最独有的模板。
"""

from __future__ import annotations

import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

ROOT = Path(__file__).resolve().parents[1]
TOKEN_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?|[.,;:!?—–()\[\]\"“”]")
PUNCT = set(".,;:!?—–()[]\"“”")
STOP = set(ENGLISH_STOP_WORDS)


def sentences(text):
    return [s for s in re.split(r"(?<=[.!?])\s+", str(text).strip()) if s.strip()]


def skeleton(sent):
    toks = []
    for tok in TOKEN_RE.findall(sent):
        if tok in PUNCT:
            toks.append(tok)
        else:
            low = tok.lower()
            toks.append(low if low in STOP else "_")
    return toks


def templates_of(text):
    """返回 (skeletons, openers, closers) 三个列表。"""
    sk, op, cl = [], [], []
    for sent in sentences(text):
        toks = skeleton(sent)
        if len(toks) < 3:
            continue
        sk.append(" ".join(toks))
        if len(toks) >= 4:
            op.append(" ".join(toks[:4]))
            cl.append(" ".join(toks[-4:]))
    return sk, op, cl


def main():
    df = pd.read_csv(ROOT / "data" / "train.csv")
    print("数据:", df.shape, "模型:", df.model.nunique(), "prompt:", df.prompt_id.nunique())
    print("每模型条数:", df.model.value_counts().to_dict())

    # 每个文档的模板计数
    docs = []
    for text, model, prompt in zip(df.text, df.model, df.prompt_id):
        sk, op, cl = templates_of(text)
        docs.append({
            "model": model, "prompt": prompt,
            "skeleton": Counter(sk), "opener": Counter(op), "closer": Counter(cl),
        })

    for kind in ["skeleton", "opener", "closer"]:
        # template -> model -> set(prompt)
        occur = defaultdict(lambda: defaultdict(set))
        for d in docs:
            for t in d[kind]:
                occur[t][d["model"]].add(d["prompt"])
        models = sorted(df.model.unique())
        rows = []
        for t, per_model in occur.items():
            pres = {m: len(per_model.get(m, set())) for m in models}
            vals = sorted(pres.values(), reverse=True)
            top_model = max(pres, key=pres.get)
            max_pres = vals[0]
            second = vals[1] if len(vals) > 1 else 0
            score = max_pres - second
            if max_pres >= 2:
                rows.append({
                    "template": t, "model": top_model, "pres": max_pres,
                    "second": second, "score": score,
                    "total_prompts": len(set().union(*per_model.values())),
                })
        out = pd.DataFrame(rows).sort_values(["score", "pres"], ascending=False)
        print(f"\n=== {kind}: 共 {len(out)} 个模板（max_pres>=2）===")
        print(out.head(50).to_string(index=False))
        # 统计不同门槛下有多少“排他模板”
        for mp, sec in [(5, 2), (4, 1), (3, 1), (3, 0), (2, 0)]:
            n = ((out["pres"] >= mp) & (out["second"] <= sec)).sum() if len(out) else 0
            print(f"  门槛 pres>={mp}, second<={sec}: {n} 个")
        out.to_csv(ROOT / "outputs" / f"templates_{kind}.csv", index=False)


if __name__ == "__main__":
    main()
