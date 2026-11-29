# -*- coding: utf-8 -*-
"""Train a supervised 10-class CWE classifier probe on the de-biased SARD CWE-10 dataset."""

import argparse
import json
import os
import pickle
import random
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, classification_report, f1_score
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from transformers import RobertaTokenizer, get_cosine_schedule_with_warmup

from dataset import cwe2int, cwe_list
from model import ContrastiveModel, LinearProbe


class CWE10Dataset(Dataset):
    def __init__(self, pkl_path: str, tokenizer, max_len: int = 512):
        self.items = pickle.load(open(pkl_path, "rb"))
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        ex = self.items[idx]
        enc = self.tokenizer(
            ex.func,
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return (
            enc["input_ids"].squeeze(0),
            enc["attention_mask"].squeeze(0),
            torch.tensor(cwe2int[ex.cwe_id], dtype=torch.long),
        )


@torch.no_grad()
def evaluate_split(model, classifier, loader, device):
    model.eval()
    classifier.eval()
    probs_all, y_true = [], []
    for ids, mask, labels in loader:
        ids = ids.to(device)
        mask = mask.to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            rep, _ = model(ids, mask, flag="probe")
            logits = classifier(rep)
        probs = F.softmax(logits.float(), dim=-1)
        probs_all.append(probs.cpu().numpy())
        y_true.append(labels.numpy())
    probs_all = np.concatenate(probs_all, axis=0)
    y_true = np.concatenate(y_true, axis=0)
    y_pred = np.argmax(probs_all, axis=1)
    top3_preds = np.argsort(-probs_all, axis=1)[:, :3]
    top3_acc = float(np.mean([y_true[i] in top3_preds[i] for i in range(len(y_true))]))
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted")),
        "top3_accuracy": top3_acc,
        "y_true": y_true,
        "y_pred": y_pred,
    }


def main():
    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    code_dir = "pretrained_models/codebert-base"
    text_dir = "pretrained_models/roberta-base"
    pretrain_ckpt = "saved_models/full_clever_imp/model_last.bin"
    out_dir = "saved_models/cwe10_probe"
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs("results", exist_ok=True)

    tokenizer = RobertaTokenizer.from_pretrained(code_dir)
    train_ds = CWE10Dataset(r"preprocessed_data\cwe10_clean_train.pkl", tokenizer)
    val_ds = CWE10Dataset(r"preprocessed_data\cwe10_clean_val.pkl", tokenizer)
    test_ds = CWE10Dataset(r"preprocessed_data\cwe10_clean_test.pkl", tokenizer)

    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0)

    args = argparse.Namespace(
        pretrain_code_model_name=code_dir,
        pretrain_text_model_name=text_dir,
        hidden_size=768,
    )
    model = ContrastiveModel(args).to(device)
    model.load_state_dict(torch.load(pretrain_ckpt, map_location=device), strict=False)

    for p in model.parameters():
        p.requires_grad = False
    for p in model.code_encoder.code_adapter.parameters():
        p.requires_grad = True
    for p in model.code_encoder.description_classifier.parameters():
        p.requires_grad = True
    for layer in model.code_encoder.encoder.encoder.layer[-4:]:
        for p in layer.parameters():
            p.requires_grad = True

    classifier = LinearProbe(input_dim=768, num_classes=len(cwe_list)).to(device)

    counts = Counter(cwe2int[x.cwe_id] for x in train_ds.items)
    raw_w = torch.tensor([(len(train_ds) / counts[i]) ** 0.5 for i in range(len(cwe_list))], dtype=torch.float)
    class_weights = (raw_w / raw_w.mean()).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)

    epochs = 5
    optimizer = AdamW(
        [
            {"params": [p for p in model.parameters() if p.requires_grad], "lr": 3e-5, "weight_decay": 0.01},
            {"params": classifier.parameters(), "lr": 3e-4, "weight_decay": 0.01},
        ]
    )
    total_steps = len(train_loader) * epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)

    best_macro_f1 = -1.0
    for ep in range(epochs):
        model.train()
        classifier.train()
        running_loss = 0.0
        for step, (ids, mask, labels) in enumerate(train_loader):
            ids = ids.to(device)
            mask = mask.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                rep, _ = model(ids, mask, flag="probe")
                logits = classifier(rep)
                loss = criterion(logits.float(), labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad] + list(classifier.parameters()), 1.0
            )
            optimizer.step()
            scheduler.step()
            running_loss += loss.item()
            if (step + 1) % 200 == 0 or (step + 1) == len(train_loader):
                print(f"Epoch {ep} [{step+1}/{len(train_loader)}] loss={running_loss/(step+1):.4f}", flush=True)

        val_res = evaluate_split(model, classifier, val_loader, device)
        print(
            f"Epoch {ep} VAL -> Acc={val_res['accuracy']:.4f}, Macro-F1={val_res['macro_f1']:.4f}, "
            f"Weighted-F1={val_res['weighted_f1']:.4f}, Top3-Acc={val_res['top3_accuracy']:.4f}",
            flush=True,
        )
        if val_res["macro_f1"] > best_macro_f1:
            best_macro_f1 = val_res["macro_f1"]
            torch.save(model.state_dict(), os.path.join(out_dir, "adapted_model.bin"))
            torch.save(classifier.state_dict(), os.path.join(out_dir, "classifier.bin"))
            print(f"  -> Saved new best CWE-10 checkpoint (Macro-F1={best_macro_f1:.4f})", flush=True)

    # Final evaluation on unseen test split
    model.load_state_dict(torch.load(os.path.join(out_dir, "adapted_model.bin"), map_location=device), strict=False)
    classifier.load_state_dict(torch.load(os.path.join(out_dir, "classifier.bin"), map_location=device))
    test_res = evaluate_split(model, classifier, test_loader, device)
    report = classification_report(
        test_res["y_true"],
        test_res["y_pred"],
        target_names=[f"CWE-{c}" for c in cwe_list],
        digits=4,
    )
    print("\n=== Unseen Clean CWE-10 Test Results ===")
    print(
        f"Test Acc={test_res['accuracy']:.4f} | Macro-F1={test_res['macro_f1']:.4f} | "
        f"Weighted-F1={test_res['weighted_f1']:.4f} | Top3-Acc={test_res['top3_accuracy']:.4f}"
    )
    print(report)

    summary = {
        "test_accuracy": round(test_res["accuracy"], 4),
        "test_macro_f1": round(test_res["macro_f1"], 4),
        "test_weighted_f1": round(test_res["weighted_f1"], 4),
        "test_top3_accuracy": round(test_res["top3_accuracy"], 4),
        "train_count": len(train_ds),
        "val_count": len(val_ds),
        "test_count": len(test_ds),
    }
    json.dump(summary, open(r"results\cwe10_probe_results.json", "w", encoding="utf-8"), indent=2)


if __name__ == "__main__":
    main()
