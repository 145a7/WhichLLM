"""
DeBERTa 微调（Kaggle GPU / 本地 CPU smoke test）
================================================

用法（Kaggle GPU，模型可联网或已作为数据集挂载）：

    # 5 折分组 CV（OOF 分数）
    !python finetune_deberta_kaggle.py --cv --model-name microsoft/deberta-v3-base

    # 全量训练 + 生成 submission.parquet
    !python finetune_deberta_kaggle.py --model-name microsoft/deberta-v3-base

    # 离线：把模型文件作为 Kaggle Dataset 挂载后
    !python finetune_deberta_kaggle.py --model-name /kaggle/input/deberta-v3-base

本地 CPU 快速验证（xsmall，32 条，1 epoch）：

    python finetune_deberta_kaggle.py --smoke-test \
        --model-name models/deberta-v3-xsmall --max-length 32
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:  # Jupyter / Kaggle 单元格
    ROOT = Path.cwd()
if (ROOT / "pylibs").exists():
    sys.path.insert(0, str(ROOT / "pylibs"))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
from transformers.utils import logging as hf_logging

hf_logging.set_verbosity_error()

SEED = 42


def set_seed(seed=SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_data_dir(arg):
    if arg:
        return Path(arg)
    for p in [
        Path("/kaggle/input/name-that-llm"),
        Path("/kaggle/input/competitions/name-that-llm"),
        ROOT / "data",
        Path.cwd() / "data",
    ]:
        if (p / "train.csv").exists():
            return p
    raise FileNotFoundError("找不到 train.csv，请用 --data-dir 指定")


def resolve_model_name(name):
    """auto：优先用 Kaggle 挂载的本地模型，避免提交时联网失败。"""
    if name != "auto":
        return name
    for p in [
        "/kaggle/input/deberta-v3-base",
        "/kaggle/input/deberta-v3-small",
        "/kaggle/input/name-that-llm-deberta-v3-base",
        str(ROOT / "models" / "deberta-v3-base"),
        str(ROOT / "models" / "deberta-v3-small"),
        str(ROOT / "models" / "deberta-v3-xsmall"),
    ]:
        if Path(p).exists():
            print(f"使用本地模型: {p}")
            return p
    print("未找到本地模型，尝试联网加载 microsoft/deberta-v3-base")
    return "microsoft/deberta-v3-base"


def tokenize(texts, tokenizer, max_length):
    enc = tokenizer(
        list(texts), truncation=True, padding="max_length",
        max_length=max_length, return_tensors="pt",
    )
    return enc["input_ids"], enc["attention_mask"]


def make_loader(texts, labels, tokenizer, max_length, batch_size, shuffle):
    ids, mask = tokenize(texts, tokenizer, max_length)
    ds = TensorDataset(ids, mask, torch.tensor(labels, dtype=torch.long))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=0)


@torch.inference_mode()
def predict(model, loader, device):
    model.eval()
    logits = []
    for ids, mask, _ in loader:
        ids, mask = ids.to(device), mask.to(device)
        out = model(input_ids=ids, attention_mask=mask).logits
        logits.append(out.float().cpu())
    return torch.cat(logits).numpy()


def train_one(texts, labels, tokenizer, model_name, args, device):
    """训练一个模型并返回。labels 是 0..17 的整数。"""
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=args.num_labels
    )
    # ModelScope 的 xsmall 权重是 fp16；CPU 上统一转 fp32，GPU 上由 autocast 负责混合精度
    model = model.float().to(device)
    if args.freeze_embeddings:
        for p in model.deberta.embeddings.parameters():
            p.requires_grad = False

    train_loader = make_loader(texts, labels, tokenizer, args.max_length,
                               args.batch_size, shuffle=True)
    counts = np.bincount(labels, minlength=args.num_labels).astype(np.float64)
    weights = len(labels) / (args.num_labels * np.maximum(counts, 1))
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float).to(device))

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = max(1, len(train_loader) * args.epochs // args.grad_accum)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(total_steps * args.warmup_ratio), total_steps
    )
    use_amp = device.type == "cuda" and args.fp16
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    for epoch in range(args.epochs):
        model.train()
        t0 = time.time()
        running = 0.0
        optimizer.zero_grad(set_to_none=True)
        for step, (ids, mask, y) in enumerate(train_loader):
            ids, mask, y = ids.to(device), mask.to(device), y.to(device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(input_ids=ids, attention_mask=mask).logits
                loss = criterion(logits, y) / args.grad_accum
            if use_amp:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            running += loss.item() * args.grad_accum
            if (step + 1) % args.grad_accum == 0:
                if use_amp:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if use_amp:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
        print(f"    epoch {epoch+1}/{args.epochs}: loss={running/max(len(train_loader),1):.4f} "
              f"({time.time()-t0:.0f}s)", flush=True)
    return model


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--model-name", default="auto",
                        help="模型名或本地目录；auto 会优先找 /kaggle/input 下的模型")
    parser.add_argument("--output-dir", default=str(ROOT / "outputs"))
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--fp16", action="store_true", default=torch.cuda.is_available())
    parser.add_argument("--freeze-embeddings", action="store_true")
    parser.add_argument("--num-labels", type=int, default=18)
    parser.add_argument("--cv", action="store_true")
    parser.add_argument("--cv-only", action="store_true", help="只跑 CV，不训练全量/不生成提交")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--fold-limit", type=int, default=0,
                        help="只跑前 N 折，用于快速测速（0=全部）")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--train-eval", action="store_true",
                        help="训练后在训练集子集上算 balanced accuracy，用于诊断过拟合")
    args = parser.parse_args(argv)
    set_seed()
    args.model_name = resolve_model_name(args.model_name)

    data_dir = resolve_data_dir(args.data_dir)
    train = pd.read_csv(data_dir / "train.csv")
    test = pd.read_csv(data_dir / "test.csv")
    classes = sorted(train["model"].unique())
    assert len(classes) == args.num_labels, f"类别数 {len(classes)} != {args.num_labels}"
    cidx = {c: i for i, c in enumerate(classes)}
    y = train["model"].map(cidx).to_numpy()

    if args.smoke_test:
        rng = np.random.default_rng(SEED)
        idx = rng.choice(len(train), size=min(32, len(train)), replace=False)
        train = train.iloc[idx].reset_index(drop=True)
        y = y[idx]
        test = test.head(4).copy()
        args.epochs = 1
        args.max_length = min(args.max_length, 32)
        args.batch_size = min(args.batch_size, 2)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}, model={args.model_name}, train={len(train)}")
    if device.type == "cpu" and not args.smoke_test:
        print("警告：CPU 微调会非常慢（base 模型可能数小时），建议在 Kaggle GPU 上跑；"
              "本地只建议 --smoke-test。")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    if args.cv:
        sgkf = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=SEED)
        oof = np.full(len(train), -1, dtype=int)
        covered = np.zeros(len(train), dtype=bool)
        for k, (tr, va) in enumerate(
            sgkf.split(train["text"], y, groups=train["prompt_id"]), start=1
        ):
            if args.fold_limit and k > args.fold_limit:
                break
            print(f"  fold {k}/{args.folds} (train={len(tr)}, valid={len(va)})")
            model = train_one(
                train["text"].iloc[tr].tolist(), y[tr], tokenizer, args.model_name, args, device
            )
            if args.train_eval:
                n_show = min(600, len(tr))
                tr_loader = make_loader(
                    train["text"].iloc[tr].tolist()[:n_show], y[tr][:n_show],
                    tokenizer, args.max_length, args.batch_size, shuffle=False,
                )
                tr_pred = predict(model, tr_loader, device).argmax(1)
                print(f"    train subset balance acc={balanced_accuracy_score(y[tr][:n_show], tr_pred):.4f}",
                      flush=True)
            loader = make_loader(train["text"].iloc[va].tolist(), y[va], tokenizer,
                                 args.max_length, args.batch_size, shuffle=False)
            oof[va] = predict(model, loader, device).argmax(1)
            covered[va] = True
            print(f"    fold balance acc={balanced_accuracy_score(y[va], oof[va]):.4f}", flush=True)
        score = balanced_accuracy_score(y[covered], oof[covered])
        print(f"\nOOF Balanced Accuracy ({covered.sum()}/{len(train)} 条): {score:.4f}")
        out = Path(args.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        cm = confusion_matrix(y[covered], oof[covered], labels=list(range(args.num_labels)))
        pd.DataFrame(cm, index=classes, columns=classes).to_csv(out / "deberta_confusion.csv")
        if args.smoke_test or args.cv_only or args.fold_limit:
            return 0

    print("\n全量训练 + 预测测试集")
    model = train_one(train["text"].tolist(), y, tokenizer, args.model_name, args, device)
    loader = make_loader(test["text"].tolist(), np.zeros(len(test), dtype=int),
                         tokenizer, args.max_length, args.batch_size, shuffle=False)
    pred = [classes[i] for i in predict(model, loader, device).argmax(1)]

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    sample_path = data_dir / "sample_submission.parquet"
    if sample_path.exists():
        sample = pd.read_parquet(sample_path)
        sub = sample[["id"]].copy()
        mapping = dict(zip(test["id"], pred))
        missing = [i for i in sub["id"] if i not in mapping]
        assert not missing, f"有 {len(missing)} 个测试 id 没有预测"
        sub["model"] = sub["id"].map(mapping)
    else:
        sub = pd.DataFrame({"id": test["id"], "model": pred})
    sub.to_parquet(out / "submission.parquet", index=False)
    if Path("/kaggle/working").exists():
        sub.to_parquet("/kaggle/working/submission.parquet", index=False)
        print("已写出 /kaggle/working/submission.parquet")
    print(f"已写出 {out/'submission.parquet'}（{len(sub)} 行）")
    print(sub.head().to_string(index=False))
    return 0


if __name__ == "__main__":
    _in_notebook = "ipykernel" in sys.modules or "IPython" in sys.modules
    main([] if _in_notebook else None)
