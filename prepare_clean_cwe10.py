# -*- coding: utf-8 -*-
"""Build de-biased 10-class CWE train/val/test splits from full SARD vcldata without comment or identifier leakage."""

import copy
import pickle
import random
from collections import Counter

from dataset import cwe_list
from prepare_clean_full import clean_func_code


def build_split(in_path: str):
    items = pickle.load(open(in_path, "rb"))
    target_set = set(cwe_list)
    cleaned = []
    for ex in items:
        if ex.label == "1" and ex.cwe_id in target_set:
            nx = copy.copy(ex)
            nx.func = clean_func_code(ex.func)
            nx.func_name = "func_target"
            cleaned.append(nx)
    return cleaned


if __name__ == "__main__":
    random.seed(42)
    train_all = build_split(r"preprocessed_data\vcldata_train.pkl")
    random.shuffle(train_all)
    n_val = int(len(train_all) * 0.125)
    val_items = train_all[:n_val]
    train_items = train_all[n_val:]
    test_items = build_split(r"preprocessed_data\vcldata_test.pkl")

    pickle.dump(train_items, open(r"preprocessed_data\cwe10_clean_train.pkl", "wb"))
    pickle.dump(val_items, open(r"preprocessed_data\cwe10_clean_val.pkl", "wb"))
    pickle.dump(test_items, open(r"preprocessed_data\cwe10_clean_test.pkl", "wb"))

    print(f"Train: {len(train_items)} | {dict(Counter(x.cwe_id for x in train_items))}")
    print(f"Val:   {len(val_items)} | {dict(Counter(x.cwe_id for x in val_items))}")
    print(f"Test:  {len(test_items)} | {dict(Counter(x.cwe_id for x in test_items))}")
