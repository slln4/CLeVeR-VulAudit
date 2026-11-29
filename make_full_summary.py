# -*- coding: utf-8 -*-
"""Collect metrics from the full 280k de-biased SCNet ablation logs into results/full_summary.json."""

import json
import os
import re


def parse_final_test_metrics(log_path: str):
    if not os.path.exists(log_path):
        return None
    raw = open(log_path, "rb").read()
    enc = "utf-16" if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8"
    text = raw.decode(enc, errors="ignore")
    matches = re.findall(r"Test result:\s*(\{[^}]+\})", text)
    if matches:
        return json.loads(matches[-1].replace("'", '"'))
    res = {}
    for k in ["test_accuracy", "test_recall", "test_precision", "test_f1"]:
        m = re.findall(rf"{k}\s*=\s*([0-9.]+)", text)
        if m:
            res[k] = float(m[-1])
    return res if res else None


def main():
    os.makedirs("results", exist_ok=True)
    summary = {}
    if os.path.exists("results/full_codebert_clean_metrics.json"):
        summary["CodeBERT Fine-Tune (Full Clean)"] = json.load(
            open("results/full_codebert_clean_metrics.json", encoding="utf-8")
        )

    mapping = [
        ("Orig CLeVeR Zero-Shot (Full)", "results/full_clever_orig_pretrain.log"),
        ("Imp CLeVeR +MoCo+Cos Zero-Shot (Full)", "results/full_clever_imp_pretrain.log"),
        ("Imp CLeVeR Full(+Top4+Focal+Calib)", "results/full_clever_imp_probe_full.log"),
    ]
    for label, path in mapping:
        m = parse_final_test_metrics(path)
        if m:
            summary[label] = m

    out_path = "results/full_summary.json"
    json.dump(summary, open(out_path, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(f"Saved {out_path}:")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
