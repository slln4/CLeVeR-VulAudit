# -*- coding: utf-8 -*-
"""Inference and CWE diagnosis engine for the improved CLeVeR vulnerability detector."""

import argparse
import os
import re
import time
import torch
import torch.nn.functional as F
from transformers import RobertaTokenizer

from model import ContrastiveModel, LinearProbe


CWE_CATALOG = [
    {
        "cwe_id": "CWE-78",
        "name_zh": "操作系统命令注入",
        "prompt": "A vulnerability of OS Command Injection.",
        "advice": "避免将未校验的外部输入直接拼接进 system()/popen()，优先使用参数化 execve() 或严格白名单校验。",
    },
    {
        "cwe_id": "CWE-121",
        "name_zh": "栈缓冲区溢出",
        "prompt": "A vulnerability of Stack-based Buffer Overflow.",
        "advice": "禁止使用 strcpy/strcat/gets/sprintf 等无界拷贝函数，改用 strncpy/snprintf 并显式检查栈数组长度。",
    },
    {
        "cwe_id": "CWE-122",
        "name_zh": "堆缓冲区溢出",
        "prompt": "A vulnerability of Heap-based Buffer Overflow.",
        "advice": "使用 malloc/calloc/realloc 分配堆内存后，写入前必须校验实际写入字节数不超过分配大小。",
    },
    {
        "cwe_id": "CWE-129",
        "name_zh": "数组索引校验不当",
        "prompt": "A vulnerability of Improper Validation of Array Index.",
        "advice": "访问数组下标前必须同时检查下界 (>= 0) 与上界 (< array_len)，防止越界读写。",
    },
    {
        "cwe_id": "CWE-190",
        "name_zh": "整数溢出或回绕",
        "prompt": "A vulnerability of Integer Overflow.",
        "advice": "在涉及内存大小计算或循环边界的乘法/加法前，检查是否超出类型最大值（如 INT_MAX / SIZE_MAX）。",
    },
    {
        "cwe_id": "CWE-284",
        "name_zh": "访问控制不当",
        "prompt": "A vulnerability of Improper Access Control.",
        "advice": "确保敏感文件打开、系统调用及权限检查遵循最小权限原则并校验调用者身份。",
    },
    {
        "cwe_id": "CWE-390",
        "name_zh": "检测到错误但未处理",
        "prompt": "A vulnerability of Detection of Error Condition Without Action.",
        "advice": "检查关键 API（如 malloc/fopen/recv）的返回值并在失败分支做安全回滚与资源释放。",
    },
    {
        "cwe_id": "CWE-400",
        "name_zh": "资源消耗不受控",
        "prompt": "A vulnerability of Uncontrolled Resource Consumption.",
        "advice": "为外部可控的分配大小、循环次数和文件描述符数量设置明确上限，防止 DoS 或内存耗尽。",
    },
    {
        "cwe_id": "CWE-416",
        "name_zh": "释放后重用 (UAF)",
        "prompt": "A vulnerability of Use After Free.",
        "advice": "调用 free(ptr) 释放堆指针后应立即将指针置为 NULL，并确保后续不再解引用或重复释放。",
    },
    {
        "cwe_id": "CWE-476",
        "name_zh": "空指针解引用",
        "prompt": "A vulnerability of NULL Pointer Dereference.",
        "advice": "对指针执行解引用 (*ptr / ptr->field) 前，务必校验指针非 NULL（尤其在内存分配或查找失败后）。",
    },
]


def clean_code_for_model(code: str) -> str:
    """Strip comments so real-world code matches the de-biased training distribution."""
    code = re.sub(r"/\*.*?\*/", " ", code, flags=re.S)
    code = re.sub(r"//.*", " ", code)
    code = re.sub(r"\n\s*\n+", "\n", code)
    return code.strip()


def extract_c_functions(source_code: str):
    """Extract top-level C/C++ functions with line numbers, falling back to full snippet."""
    src = source_code.replace("\r\n", "\n")
    lines = src.split("\n")
    n = len(src)
    functions = []

    i = 0
    brace_depth = 0
    in_line_comment = False
    in_block_comment = False
    in_string = False
    in_char = False

    func_start_idx = None
    sig_search_from = 0

    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""

        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
            i += 1
            continue
        if in_block_comment:
            if ch == "*" and nxt == "/":
                in_block_comment = False
                i += 2
                continue
            i += 1
            continue
        if in_string:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == '"':
                in_string = False
            i += 1
            continue
        if in_char:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == "'":
                in_char = False
            i += 1
            continue

        if ch == "/" and nxt == "/":
            in_line_comment = True
            i += 2
            continue
        if ch == "/" and nxt == "*":
            in_block_comment = True
            i += 2
            continue
        if ch == '"':
            in_string = True
            i += 1
            continue
        if ch == "'":
            in_char = True
            i += 1
            continue

        if ch == "{":
            if brace_depth == 0:
                header_segment = src[sig_search_from:i]
                # Find last statement boundary (;, }, #directive line)
                last_semi = header_segment.rfind(";")
                last_close = header_segment.rfind("}")
                boundary = max(last_semi, last_close)
                if boundary != -1:
                    func_start_idx = sig_search_from + boundary + 1
                else:
                    func_start_idx = sig_search_from
                # Skip leading blank/preprocessor lines
                seg = src[func_start_idx:i]
                m_pre = list(re.finditer(r"^\s*#.*$", seg, flags=re.M))
                if m_pre:
                    func_start_idx += m_pre[-1].end()
                while func_start_idx < i and src[func_start_idx] in " \t\r\n":
                    func_start_idx += 1
            brace_depth += 1
        elif ch == "}":
            if brace_depth > 0:
                brace_depth -= 1
                if brace_depth == 0 and func_start_idx is not None:
                    func_end_idx = i + 1
                    func_code = src[func_start_idx:func_end_idx].strip()
                    header = src[func_start_idx:src.find("{", func_start_idx)].strip()
                    # Check it looks like a function (has parentheses, not struct/enum/typedef/namespace)
                    if "(" in header and not re.match(r"^\s*(?:struct|enum|union|typedef|namespace)\b", header):
                        m_name = re.search(r"([A-Za-z_][A-Za-z0-9_:~]*)\s*\(", header)
                        func_name = m_name.group(1) if m_name else f"func_{len(functions) + 1}"
                        start_line = src[:func_start_idx].count("\n") + 1
                        end_line = src[:func_end_idx].count("\n") + 1
                        functions.append(
                            {
                                "name": func_name,
                                "start_line": start_line,
                                "end_line": end_line,
                                "code": func_code,
                            }
                        )
                    sig_search_from = func_end_idx
                    func_start_idx = None
        i += 1

    if not functions and src.strip():
        m_name = re.search(r"([A-Za-z_][A-Za-z0-9_:~]*)\s*\(", src)
        functions.append(
            {
                "name": m_name.group(1) if m_name else "snippet_block",
                "start_line": 1,
                "end_line": len(lines),
                "code": src.strip(),
            }
        )
    return functions


class VulnerabilityAuditor:
    """Loads the improved CLeVeR detector + contrastive CWE matcher for interactive auditing."""

    def __init__(
        self,
        code_model_dir="pretrained_models/codebert-base",
        text_model_dir="pretrained_models/roberta-base",
        adapted_ckpt="saved_models/full_probe_imp/adapted_model.bin",
        classifier_ckpt="saved_models/full_probe_imp/classifier.bin",
        cwe_adapted_ckpt="saved_models/cwe10_probe/adapted_model.bin",
        cwe_classifier_ckpt="saved_models/cwe10_probe/classifier.bin",
        pretrain_ckpt="saved_models/full_clever_imp/model_last.bin",
        code_length=512,
    ):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        self.code_length = code_length

        self.code_tokenizer = RobertaTokenizer.from_pretrained(code_model_dir)
        self.text_tokenizer = RobertaTokenizer.from_pretrained(text_model_dir)

        args = argparse.Namespace(
            pretrain_code_model_name=code_model_dir,
            pretrain_text_model_name=text_model_dir,
            hidden_size=768,
        )

        # Primary detector (Top-4 layers + Adapter + Focal Loss Classifier)
        self.det_model = ContrastiveModel(args).to(self.device)
        self.det_model.load_state_dict(torch.load(adapted_ckpt, map_location=self.device), strict=False)
        self.det_model.eval()

        self.classifier = LinearProbe(input_dim=768, num_classes=2).to(self.device)
        self.classifier.load_state_dict(torch.load(classifier_ckpt, map_location=self.device))
        self.classifier.eval()

        # Supervised 10-class CWE diagnosis probe (falls back to zero-shot if missing)
        self.use_supervised_cwe = os.path.exists(cwe_adapted_ckpt) and os.path.exists(cwe_classifier_ckpt)
        if self.use_supervised_cwe:
            self.cwe_model = ContrastiveModel(args).to(self.device)
            self.cwe_model.load_state_dict(torch.load(cwe_adapted_ckpt, map_location=self.device), strict=False)
            self.cwe_model.eval()

            self.cwe_classifier = LinearProbe(input_dim=768, num_classes=len(CWE_CATALOG)).to(self.device)
            self.cwe_classifier.load_state_dict(torch.load(cwe_classifier_ckpt, map_location=self.device))
            self.cwe_classifier.eval()
        else:
            self.zs_model = ContrastiveModel(args).to(self.device)
            self.zs_model.load_state_dict(torch.load(pretrain_ckpt, map_location=self.device), strict=False)
            self.zs_model.eval()

            with torch.no_grad():
                embs = []
                for item in CWE_CATALOG:
                    enc = self.text_tokenizer(
                        item["prompt"],
                        max_length=64,
                        padding="max_length",
                        truncation=True,
                        return_tensors="pt",
                    )
                    emb = self.zs_model.desc_encoder(
                        enc["input_ids"].to(self.device),
                        enc["attention_mask"].to(self.device),
                    )
                    embs.append(emb)
                raw_embs = torch.cat(embs, dim=0)
                centered = raw_embs - raw_embs.mean(dim=0, keepdim=True)
                self.cwe_embs = F.normalize(centered, dim=1)

    @torch.no_grad()
    def audit_function(self, func_info):
        t0 = time.perf_counter()
        raw_code = func_info["code"]
        cleaned = clean_code_for_model(raw_code) or raw_code

        enc = self.code_tokenizer(
            cleaned,
            max_length=self.code_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        ids = enc["input_ids"].to(self.device)
        mask = enc["attention_mask"].to(self.device)

        rep, _ = self.det_model(ids, mask, flag="probe")
        probs = F.softmax(self.classifier(rep), dim=-1)[0]
        vuln_prob = float(probs[1].item())

        # CWE diagnosis: supervised 10-class probe (primary) or zero-shot cosine fallback
        if self.use_supervised_cwe:
            cwe_rep, _ = self.cwe_model(ids, mask, flag="probe")
            sims = F.softmax(self.cwe_classifier(cwe_rep), dim=-1)[0].cpu().tolist()
        else:
            zs_rep, _ = self.zs_model(ids, mask, flag="probe")
            sims = (F.normalize(zs_rep, dim=1) @ self.cwe_embs.t())[0].cpu().tolist()

        cwe_ranked = []
        for idx, score in sorted(enumerate(sims), key=lambda x: x[1], reverse=True)[:3]:
            meta = CWE_CATALOG[idx]
            cwe_ranked.append(
                {
                    "cwe_id": meta["cwe_id"],
                    "name_zh": meta["name_zh"],
                    "similarity": round(float(score), 4),
                    "advice": meta["advice"],
                }
            )

        if vuln_prob >= 0.50:
            risk_level = "HIGH"
            verdict_zh = "高危漏洞"
        elif vuln_prob >= 0.40:
            risk_level = "MEDIUM"
            verdict_zh = "疑似风险"
        else:
            risk_level = "SAFE"
            verdict_zh = "安全通过"

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
        return {
            "name": func_info["name"],
            "start_line": func_info["start_line"],
            "end_line": func_info["end_line"],
            "code": raw_code,
            "vuln_prob": round(vuln_prob, 4),
            "safe_prob": round(1.0 - vuln_prob, 4),
            "risk_level": risk_level,
            "verdict_zh": verdict_zh,
            "top_cwes": cwe_ranked,
            "latency_ms": elapsed_ms,
        }

    def audit_source(self, source_code: str, filename: str = "snippet.c"):
        t_start = time.perf_counter()
        funcs = extract_c_functions(source_code)
        results = [self.audit_function(f) for f in funcs]
        high_cnt = sum(1 for r in results if r["risk_level"] == "HIGH")
        med_cnt = sum(1 for r in results if r["risk_level"] == "MEDIUM")
        safe_cnt = sum(1 for r in results if r["risk_level"] == "SAFE")
        return {
            "filename": filename,
            "device": self.device_name,
            "total_functions": len(results),
            "high_risk_count": high_cnt,
            "medium_risk_count": med_cnt,
            "safe_count": safe_cnt,
            "total_latency_ms": round((time.perf_counter() - t_start) * 1000, 1),
            "functions": results,
        }


if __name__ == "__main__":
    auditor = VulnerabilityAuditor()
    demo_code = '''
void copy_user_input(char *user_input) {
    char buffer[16];
    strcpy(buffer, user_input);
}

void safe_copy(const char *user_input) {
    char buffer[64];
    if (user_input != NULL) {
        snprintf(buffer, sizeof(buffer), "%s", user_input);
    }
}

void run_shell_cmd(char *arg) {
    char cmd[128];
    sprintf(cmd, "ls -la %s", arg);
    system(cmd);
}

void uaf_bug() {
    char *p = (char *)malloc(32);
    free(p);
    p[0] = 'x';
}
'''
    report = auditor.audit_source(demo_code, "demo_audit.c")
    print(f"Device: {report['device']} | Functions: {report['total_functions']} | Total ms: {report['total_latency_ms']}")
    for r in report["functions"]:
        print(
            f"  [{r['verdict_zh']}] {r['name']} (L{r['start_line']}-L{r['end_line']}) "
            f"prob={r['vuln_prob']:.4f} | top1={r['top_cwes'][0]['cwe_id']}({r['top_cwes'][0]['name_zh']})"
        )
