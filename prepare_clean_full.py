# -*- coding: utf-8 -*-
"""Create full de-biased 280k vcldata_clean train/test splits without comment or identifier leakage."""

import copy
import pickle
import re
import time
from collections import Counter


def clean_func_code(code: str) -> str:
    """Strip C/C++ comments and anonymize leaky identifiers (bad/good/flaw/fix/CWE*)."""
    code = re.sub(r"/\*.*?\*/", " ", code, flags=re.S)
    code = re.sub(r"//.*", " ", code)

    mapping = {}
    leaky_pat = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")

    def _repl(match):
        tok = match.group(0)
        low = tok.lower()
        if "bad" in low or "good" in low or "flaw" in low or "fix" in low or low.startswith("cwe"):
            if tok not in mapping:
                mapping[tok] = f"id_{len(mapping)}"
            return mapping[tok]
        return tok

    code = leaky_pat.sub(_repl, code)
    code = re.sub(r"\n\s*\n+", "\n", code)
    return code.strip()


def process_split(in_path: str, out_path: str):
    t0 = time.time()
    items = pickle.load(open(in_path, "rb"))
    cleaned = []
    for ex in items:
        nx = copy.copy(ex)
        nx.func = clean_func_code(ex.func)
        nx.func_name = "func_target"
        cleaned.append(nx)
    pickle.dump(cleaned, open(out_path, "wb"))
    label_counts = Counter(x.label for x in cleaned)
    print(f"Saved {len(cleaned)} items -> {out_path} ({time.time() - t0:.1f}s) | Labels: {dict(label_counts)}")
    return cleaned


if __name__ == "__main__":
    process_split("preprocessed_data/vcldata_train.pkl", "preprocessed_data/vcldata_clean_train.pkl")
    process_split("preprocessed_data/vcldata_test.pkl", "preprocessed_data/vcldata_clean_test.pkl")
