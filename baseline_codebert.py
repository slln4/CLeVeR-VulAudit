# coding=utf-8
"""Standard single-modality CodeBERT fine-tuning baseline on DetectionProbeData."""

import argparse
import json
import logging
import os
import random
import numpy as np
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader, SequentialSampler, RandomSampler
from transformers import (
    RobertaForSequenceClassification,
    RobertaTokenizer,
    get_linear_schedule_with_warmup,
)
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from tqdm import tqdm

from dataset import DetectionProbeData

logger = logging.getLogger(__name__)


def set_seed(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.n_gpu > 0:
        torch.cuda.manual_seed_all(args.seed)


def eval_split(args, model, code_tokenizer, text_tokenizer, flag="val"):
    dataset = DetectionProbeData(code_tokenizer, text_tokenizer, args, flag=flag)
    sampler = SequentialSampler(dataset)
    dataloader = DataLoader(
        dataset,
        sampler=sampler,
        batch_size=args.eval_batch_size,
        num_workers=(0 if os.name == "nt" else 4),
    )
    model.eval()
    preds_all, labels_all = [], []
    for batch in tqdm(dataloader, desc=f"Eval({flag})"):
        input_ids, attention_mask, labels = [x.to(args.device) for x in batch]
        with torch.no_grad():
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            probs = torch.softmax(outputs.logits, dim=-1)[:, 1]
            preds = (probs > 0.5).long()
            preds_all.append(preds.cpu().numpy())
            labels_all.append(labels.cpu().numpy())

    y_preds = np.concatenate(preds_all, 0)
    y_trues = np.concatenate(labels_all, 0)
    prefix = "eval" if flag == "val" else "test"
    result = {
        f"{prefix}_accuracy": float(accuracy_score(y_trues, y_preds)),
        f"{prefix}_recall": float(recall_score(y_trues, y_preds)),
        f"{prefix}_precision": float(precision_score(y_trues, y_preds)),
        f"{prefix}_f1": float(f1_score(y_trues, y_preds)),
    }
    logger.info("***** %s results *****", flag.upper())
    for k in sorted(result.keys()):
        logger.info("  %s = %s", k, str(round(result[k], 4)))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", default="saved_models", type=str)
    parser.add_argument("--to_checkpoint", default="full_codebert_clean", type=str)
    parser.add_argument("--dataset", default="vcldata_clean", type=str)
    parser.add_argument("--pretrain_code_model_name", default="pretrained_models/codebert-base", type=str)
    parser.add_argument("--pretrain_text_model_name", default="pretrained_models/roberta-base", type=str)
    parser.add_argument("--code_length", default=512, type=int)
    parser.add_argument("--epochs", default=3, type=int)
    parser.add_argument("--train_batch_size", default=64, type=int)
    parser.add_argument("--eval_batch_size", default=128, type=int)
    parser.add_argument("--gradient_accumulation_steps", default=1, type=int)
    parser.add_argument("--learning_rate", default=2e-5, type=float)
    parser.add_argument("--weight_decay", default=0.0, type=float)
    parser.add_argument("--adam_epsilon", default=1e-8, type=float)
    parser.add_argument("--max_grad_norm", default=1.0, type=float)
    parser.add_argument("--seed", default=123456, type=int)
    parser.add_argument("--metrics_out", default="results/full_codebert_clean_metrics.json", type=str)
    args = parser.parse_args()

    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s -   %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )
    args.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.n_gpu = torch.cuda.device_count()
    set_seed(args)

    code_tokenizer = RobertaTokenizer.from_pretrained(args.pretrain_code_model_name)
    text_tokenizer = RobertaTokenizer.from_pretrained(args.pretrain_text_model_name)
    model = RobertaForSequenceClassification.from_pretrained(args.pretrain_code_model_name, num_labels=2)
    model.to(args.device)

    train_dataset = DetectionProbeData(code_tokenizer, text_tokenizer, args, flag="train")
    train_dataloader = DataLoader(
        train_dataset,
        sampler=RandomSampler(train_dataset),
        batch_size=args.train_batch_size,
        num_workers=(0 if os.name == "nt" else 4),
    )

    total_steps = args.epochs * len(train_dataloader) // max(1, args.gradient_accumulation_steps)
    optimizer = AdamW(model.parameters(), lr=args.learning_rate, eps=args.adam_epsilon, weight_decay=args.weight_decay)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=total_steps // 10, num_training_steps=max(1, total_steps)
    )

    save_dir = os.path.join(args.output_dir, args.to_checkpoint)
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(os.path.dirname(args.metrics_out), exist_ok=True)

    best_f1 = -1.0
    for epoch in range(args.epochs):
        model.train()
        running_loss = 0.0
        bar = tqdm(train_dataloader, desc=f"CodeBERT Epoch {epoch}")
        optimizer.zero_grad()
        for step, batch in enumerate(bar):
            input_ids, attention_mask, labels = [x.to(args.device) for x in batch]
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            if args.gradient_accumulation_steps > 1:
                loss = loss / args.gradient_accumulation_steps
            loss.backward()
            running_loss += loss.item() * args.gradient_accumulation_steps

            if (step + 1) % args.gradient_accumulation_steps == 0 or (step + 1) == len(train_dataloader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
            bar.set_postfix(loss=round(running_loss / (step + 1), 4))

        val_res = eval_split(args, model, code_tokenizer, text_tokenizer, flag="val")
        if val_res["eval_f1"] >= best_f1:
            best_f1 = val_res["eval_f1"]
            torch.save(model.state_dict(), os.path.join(save_dir, "model.bin"))
            logger.info("Saved best CodeBERT baseline (eval_f1=%.4f)", best_f1)

    model.load_state_dict(torch.load(os.path.join(save_dir, "model.bin")))
    test_res = eval_split(args, model, code_tokenizer, text_tokenizer, flag="test")
    print("CodeBERT Baseline Test Result:", test_res)
    with open(args.metrics_out, "w", encoding="utf-8") as f:
        json.dump(test_res, f, indent=2)


if __name__ == "__main__":
    main()
