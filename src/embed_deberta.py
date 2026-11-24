"""
用冻结的 DeBERTa 抽取句向量（CPU/GPU 均可）。

本地环境没有 HuggingFace 直连，模型已从 ModelScope 下载到 models/deberta-v3-xsmall。
Kaggle 上可以传 --model-name microsoft/deberta-v3-base 并加 --device cuda。

输出：
  outputs/emb_<tag>_train.npy   训练集 embedding（按 train.csv 行顺序）
  outputs/emb_<tag>_test.npy    测试集 embedding（按 test.csv 行顺序）
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# 本地把手工安装的 torch/transformers 放到搜索路径最前面
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pylibs"))

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer
from transformers.utils import logging as hf_logging

hf_logging.set_verbosity_error()


def embed(texts, tokenizer, model, device, max_length, batch_size, tag, pooling="mean"):
    embs = []
    t0 = time.time()
    with torch.inference_mode():
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            enc = tokenizer(
                batch, return_tensors="pt", padding=True, truncation=True,
                max_length=max_length,
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            out_obj = model(**enc, output_hidden_states=(pooling == "last4"))
            out = out_obj.last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            mean = (out * mask).sum(1) / mask.sum(1).clamp(min=1e-6)
            mean = torch.nn.functional.normalize(mean, p=2, dim=1)
            if pooling == "mean":
                pooled = mean
            elif pooling == "cls":
                pooled = torch.nn.functional.normalize(out[:, 0], p=2, dim=1)
            elif pooling == "both":
                cls = torch.nn.functional.normalize(out[:, 0], p=2, dim=1)
                pooled = torch.cat([cls, mean], dim=1)
            elif pooling == "last4":
                hs = out_obj.hidden_states[-4:]
                stacked = torch.stack([h * mask for h in hs], dim=0).sum(0)
                pooled = stacked.sum(1) / (mask.sum(1) * 4).clamp(min=1e-6)
                pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
            else:
                raise ValueError(pooling)
            embs.append(pooled.cpu().numpy().astype(np.float32))
            if (i // batch_size) % 20 == 0:
                done = min(i + batch_size, len(texts))
                print(f"  {tag}: {done}/{len(texts)}  {time.time()-t0:.0f}s", flush=True)
    return np.vstack(embs)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=str(ROOT / "data"))
    parser.add_argument("--model-dir", default=str(ROOT / "models" / "deberta-v3-xsmall"))
    parser.add_argument("--model-name", default=None,
                        help="给 Kaggle 用，例如 microsoft/deberta-v3-base；优先于 model-dir")
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", default="float32", choices=["float32", "float16"])
    parser.add_argument("--pooling", default="mean", choices=["mean", "cls", "both", "last4"])
    parser.add_argument("--tag", default="deberta_xsmall_L128")
    args = parser.parse_args(argv)

    model_path = args.model_name or args.model_dir
    print(f"加载模型: {model_path} (device={args.device})")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModel.from_pretrained(model_path)
    if args.dtype == "float16":
        model = model.half().to(args.device).eval()
    else:
        model = model.float().to(args.device).eval()

    train = pd.read_csv(Path(args.data_dir) / "train.csv")
    test = pd.read_csv(Path(args.data_dir) / "test.csv")

    print(f"训练集 {len(train)} 条，max_length={args.max_length}")
    Etr = embed(train["text"].tolist(), tokenizer, model, args.device,
                args.max_length, args.batch_size, "train", args.pooling)
    print(f"测试集 {len(test)} 条")
    Ete = embed(test["text"].tolist(), tokenizer, model, args.device,
                args.max_length, args.batch_size, "test", args.pooling)

    out = ROOT / "outputs"
    out.mkdir(exist_ok=True)
    np.save(out / f"emb_{args.tag}_train.npy", Etr)
    np.save(out / f"emb_{args.tag}_test.npy", Ete)
    print(f"已保存 {Etr.shape} / {Ete.shape}")


if __name__ == "__main__":
    main()
