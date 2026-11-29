# -*- coding: utf-8 -*-
"""FastAPI Web Console for Improved CLeVeR C/C++ Vulnerability Auditing & CWE Diagnosis."""

import json
import os
import pickle
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse
import uvicorn

from audit_engine import VulnerabilityAuditor

app = FastAPI(title="CLeVeR-Improved C/C++ 静态代码漏洞审计与 CWE 诊断系统")
auditor = None
DEMO_EXAMPLES = []


def load_demo_examples():
    if os.path.exists("demo_examples.json"):
        return json.load(open("demo_examples.json", "r", encoding="utf-8"))
    examples = []
    pkl_path = r"preprocessed_data\vcldata_test.pkl"
    if os.path.exists(pkl_path):
        from prepare_clean_full import clean_func_code
        te = pickle.load(open(pkl_path, "rb"))
        want = [
            ("CWE-78 命令注入测试样本", "1", "78"),
            ("CWE-121 栈缓冲区溢出样本", "1", "121"),
            ("CWE-190 整数溢出样本", "1", "190"),
            ("安全规范代码测试样本", "0", "None"),
        ]
        for title, lbl, cwe in want:
            for ex in te:
                cleaned = clean_func_code(ex.func)
                if ex.label == lbl and ex.cwe_id == cwe and 80 < len(cleaned) < 900:
                    examples.append({"title": title, "code": cleaned})
                    break
    if not examples:
        examples.append(
            {
                "title": "默认栈溢出示例",
                "code": "void copy_data(char *src) {\n    char dst[16];\n    strcpy(dst, src);\n}",
            }
        )
    return examples


@app.on_event("startup")
def startup_event():
    global auditor, DEMO_EXAMPLES
    auditor = VulnerabilityAuditor()
    DEMO_EXAMPLES = load_demo_examples()


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>CLeVeR-Improved C/C++ 静态代码漏洞审计与 CWE 诊断系统</title>
  <style>
    :root {
      --bg: #0b1120; --panel: #111827; --card: #1e293b; --border: #334155;
      --text: #f1f5f9; --muted: #94a3b8; --accent: #38bdf8;
      --high: #ef4444; --med: #f59e0b; --safe: #10b981;
    }
    * { box-sizing: border-box; }
    body { margin: 0; font-family: "Microsoft YaHei", "Segoe UI", system-ui, sans-serif; background: var(--bg); color: var(--text); }
    header { background: linear-gradient(90deg, #0f172a, #1e293b); border-bottom: 1px solid var(--border); padding: 18px 28px; display: flex; justify-content: space-between; align-items: center; }
    header h1 { margin: 0; font-size: 20px; font-weight: 700; color: #f8fafc; }
    header .sub { font-size: 13px; color: var(--muted); margin-top: 4px; }
    .badge { background: rgba(56, 189, 248, 0.15); color: var(--accent); border: 1px solid rgba(56, 189, 248, 0.4); padding: 6px 12px; border-radius: 999px; font-size: 12px; }
    .container { max-width: 1440px; margin: 20px auto; padding: 0 24px; display: grid; grid-template-columns: 1.05fr 1.15fr; gap: 20px; }
    @media (max-width: 1024px) { .container { grid-template-columns: 1fr; } }
    .panel { background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 20px; }
    .panel-title { font-size: 15px; font-weight: 600; margin: 0 0 12px 0; color: #e2e8f0; display: flex; justify-content: space-between; align-items: center; }
    .demo-bar { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 12px; }
    .btn { cursor: pointer; border: 1px solid var(--border); background: var(--card); color: var(--text); padding: 7px 12px; border-radius: 8px; font-size: 13px; transition: 0.15s; }
    .btn:hover { border-color: var(--accent); color: var(--accent); }
    .btn-primary { background: #0284c7; border-color: #0ea5e9; color: #fff; font-weight: 600; padding: 10px 18px; font-size: 14px; }
    .btn-primary:hover { background: #0369a1; color: #fff; }
    textarea { width: 100%; height: 420px; background: #090d16; color: #e2e8f0; border: 1px solid var(--border); border-radius: 8px; padding: 14px; font-family: Consolas, "Courier New", monospace; font-size: 13.5px; line-height: 1.5; resize: vertical; tab-size: 4; outline: none; }
    textarea:focus { border-color: var(--accent); box-shadow: 0 0 0 2px rgba(56, 189, 248, 0.15); }
    .fname-input { background: #090d16; color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 5px 10px; font-family: Consolas, monospace; font-size: 12.5px; width: 170px; }
    .toolbar { margin-top: 12px; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; }
    .kpi-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin-bottom: 16px; }
    .kpi { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 12px; text-align: center; }
    .kpi .val { font-size: 22px; font-weight: 700; }
    .kpi .lbl { font-size: 12px; color: var(--muted); margin-top: 4px; }
    .fn-card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px; margin-bottom: 12px; }
    .fn-head { display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px; }
    .fn-name { font-family: Consolas, monospace; font-weight: 700; font-size: 14px; }
    .pill { padding: 3px 10px; border-radius: 999px; font-size: 12px; font-weight: 600; }
    .pill-HIGH { background: rgba(239, 68, 68, 0.18); color: #fca5a5; border: 1px solid rgba(239, 68, 68, 0.5); }
    .pill-MEDIUM { background: rgba(245, 158, 11, 0.18); color: #fcd34d; border: 1px solid rgba(245, 158, 11, 0.5); }
    .pill-SAFE { background: rgba(16, 185, 129, 0.18); color: #6ee7b7; border: 1px solid rgba(16, 185, 129, 0.5); }
    .bar-wrap { height: 8px; background: #0f172a; border-radius: 4px; overflow: hidden; margin: 8px 0 12px 0; }
    .bar-fill { height: 100%; transition: width 0.3s; }
    .cwe-list { font-size: 12.5px; color: #cbd5e1; border-top: 1px dashed var(--border); padding-top: 8px; }
    .cwe-item { margin-top: 6px; }
    .advice { color: #94a3b8; font-size: 12px; margin-top: 4px; }
    pre.code-snip { background: #090d16; border: 1px solid #1e293b; border-radius: 6px; padding: 10px; font-family: Consolas, monospace; font-size: 12px; overflow-x: auto; max-height: 160px; margin: 8px 0 0 0; }
    .empty { text-align: center; color: var(--muted); padding: 70px 20px; font-size: 14px; }
  </style>
</head>
<body>
  <header>
    <div>
      <h1>CLeVeR-Improved C/C++ 静态代码漏洞审计与 CWE 诊断系统</h1>
      <div class="sub">基于 ACL 2025 Findings CLeVeR 改进（28 万全量去偏训练 + MoCo 队列 + 联合方向损失 + Top-4 适配器 + 有监督 CWE-10 诊断）</div>
    </div>
    <span class="badge" id="deviceBadge">Model Ready</span>
  </header>

  <div class="container">
    <div class="panel">
      <div class="panel-title">
        <span>1. 在线源码编辑器（可直接输入、粘贴或拖入 .c / .cpp 文件）</span>
        <div style="display:flex;gap:8px;">
          <input type="file" id="fileInput" accept=".c,.cpp,.h,.hpp,.cc" style="display:none" />
          <button class="btn" onclick="document.getElementById('fileInput').click()">上传文件</button>
          <button class="btn" onclick="clearEditor()">清空代码</button>
        </div>
      </div>
      <div class="demo-bar" id="demoBar"><span style="font-size:12px;color:var(--muted);align-self:center;margin-right:4px;">快捷示例：</span></div>
      <textarea id="codeInput" spellcheck="false" autofocus placeholder="请直接在此输入或粘贴 C / C++ 函数源码（支持多函数自动切分、Tab 缩进、拖拽文件，按 Ctrl+Enter 快速审计）..."></textarea>
      <div class="toolbar">
        <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;">
          <span style="font-size:12px;color:var(--muted)">文件名：</span>
          <input id="filenameInput" class="fname-input" value="manual_input.c" />
          <span style="font-size:12px;color:var(--muted)" id="editorStats">0 行 · 0 字符</span>
        </div>
        <button class="btn btn-primary" onclick="runAudit()">开始智能漏洞审计 (Ctrl+Enter)</button>
      </div>
    </div>

    <div class="panel">
      <div class="panel-title">
        <span>2. 审计结果与 CWE 诊断报告</span>
        <div style="display:flex;gap:8px;">
          <button class="btn" onclick="exportReport('md')">导出 Markdown</button>
          <button class="btn" onclick="exportReport('json')">导出 JSON</button>
        </div>
      </div>

      <div class="kpi-grid">
        <div class="kpi"><div class="val" id="kTotal">-</div><div class="lbl">解析函数数</div></div>
        <div class="kpi"><div class="val" style="color:var(--high)" id="kHigh">-</div><div class="lbl">高危漏洞</div></div>
        <div class="kpi"><div class="val" style="color:var(--safe)" id="kSafe">-</div><div class="lbl">安全通过</div></div>
        <div class="kpi"><div class="val" style="color:var(--accent)" id="kTime">-</div><div class="lbl">推理耗时(ms)</div></div>
      </div>

      <div id="resultsBox"><div class="empty">点击左侧“开始智能漏洞审计”，系统将自动切分函数、预测漏洞风险概率并匹配 Top-3 疑似 CWE 类型。</div></div>
    </div>
  </div>

<script>
let lastReport = null;
const codeEl = document.getElementById("codeInput");
const fnameEl = document.getElementById("filenameInput");
const statsEl = document.getElementById("editorStats");

function updateStats() {
  const val = codeEl.value;
  const lines = val ? val.split("\n").length : 0;
  statsEl.innerText = `${lines} 行 · ${val.length} 字符`;
}

function clearEditor() {
  codeEl.value = "";
  fnameEl.value = "manual_input.c";
  updateStats();
  codeEl.focus();
}

codeEl.addEventListener("input", updateStats);
codeEl.addEventListener("keydown", (e) => {
  if (e.key === "Tab") {
    e.preventDefault();
    const start = codeEl.selectionStart;
    const end = codeEl.selectionEnd;
    codeEl.value = codeEl.value.substring(0, start) + "    " + codeEl.value.substring(end);
    codeEl.selectionStart = codeEl.selectionEnd = start + 4;
    updateStats();
  } else if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
    e.preventDefault();
    runAudit();
  }
});

codeEl.addEventListener("dragover", (e) => e.preventDefault());
codeEl.addEventListener("drop", async (e) => {
  e.preventDefault();
  const file = e.dataTransfer.files[0];
  if (!file) return;
  fnameEl.value = file.name;
  codeEl.value = await file.text();
  updateStats();
});

async function init() {
  const r = await fetch("/api/examples");
  const data = await r.json();
  document.getElementById("deviceBadge").innerText = "GPU: " + data.device;
  const bar = document.getElementById("demoBar");
  data.examples.forEach((ex, i) => {
    const b = document.createElement("button");
    b.className = "btn";
    b.innerText = ex.title;
    b.onclick = () => {
      codeEl.value = ex.code;
      fnameEl.value = `demo_${i+1}.c`;
      updateStats();
    };
    bar.appendChild(b);
  });
  updateStats();
  codeEl.focus();
}

document.getElementById("fileInput").addEventListener("change", async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  fnameEl.value = file.name;
  codeEl.value = await file.text();
  updateStats();
});

async function runAudit() {
  const code = codeEl.value;
  if (!code.trim()) return alert("请先输入、粘贴或上传 C/C++ 代码！");
  const filename = fnameEl.value.trim() || "manual_input.c";
  document.getElementById("resultsBox").innerHTML = '<div class="empty">正在调用 28 万改进版 CLeVeR 模型进行静态分析...</div>';
  const fd = new FormData();
  fd.append("code", code);
  fd.append("filename", filename);
  const resp = await fetch("/api/scan", { method: "POST", body: fd });
  const rep = await resp.json();
  lastReport = rep;
  renderReport(rep);
}

function renderReport(rep) {
  document.getElementById("kTotal").innerText = rep.total_functions;
  document.getElementById("kHigh").innerText = rep.high_risk_count + (rep.medium_risk_count ? ` (+${rep.medium_risk_count}疑)` : "");
  document.getElementById("kSafe").innerText = rep.safe_count;
  document.getElementById("kTime").innerText = rep.total_latency_ms;

  const box = document.getElementById("resultsBox");
  box.innerHTML = "";
  rep.functions.forEach(fn => {
    const pct = (fn.vuln_prob * 100).toFixed(1);
    const barColor = fn.risk_level === "HIGH" ? "#ef4444" : (fn.risk_level === "MEDIUM" ? "#f59e0b" : "#10b981");
    const cweHtml = fn.risk_level === "SAFE"
      ? `<div class="advice">该函数未触发漏洞警报；如需人工复核，可留意相关高发模式：${fn.top_cwes[0].cwe_id}（${fn.top_cwes[0].name_zh}）</div>`
      : fn.top_cwes.map((c, idx) =>
          `<div class="cwe-item"><b>Top-${idx+1} ${c.cwe_id}（${c.name_zh}）</b> · 诊断置信度: ${(c.similarity * 100).toFixed(1)}%<div class="advice">建议：${c.advice}</div></div>`
        ).join("");
    const card = document.createElement("div");
    card.className = "fn-card";
    card.innerHTML = `
      <div class="fn-head">
        <span class="fn-name">${fn.name}() <span style="color:var(--muted);font-weight:400;">[L${fn.start_line}-L${fn.end_line} · ${fn.latency_ms}ms]</span></span>
        <span class="pill pill-${fn.risk_level}">${fn.verdict_zh} · 风险 ${pct}%</span>
      </div>
      <div class="bar-wrap"><div class="bar-fill" style="width:${pct}%;background:${barColor}"></div></div>
      <div class="cwe-list">${cweHtml}</div>
      <details><summary style="cursor:pointer;font-size:12px;color:var(--accent);margin-top:8px;">查看函数源码</summary>
        <pre class="code-snip"></pre>
      </details>
    `;
    card.querySelector("pre.code-snip").innerText = fn.code;
    box.appendChild(card);
  });
}

function exportReport(fmt) {
  if (!lastReport) return alert("请先运行一次漏洞审计！");
  let content = "", mime = "text/plain", ext = fmt;
  if (fmt === "json") {
    content = JSON.stringify(lastReport, null, 2);
    mime = "application/json";
  } else {
    content = `# C/C++ 代码静态漏洞审计报告\n\n- **扫描文件**: ${lastReport.filename}\n- **推理设备**: ${lastReport.device}\n- **解析函数数**: ${lastReport.total_functions}（高危 ${lastReport.high_risk_count} / 疑似 ${lastReport.medium_risk_count} / 安全 ${lastReport.safe_count}）\n- **总耗时**: ${lastReport.total_latency_ms} ms\n\n---\n\n`;
    lastReport.functions.forEach(fn => {
      content += `## 函数 \`${fn.name}()\` (L${fn.start_line}-L${fn.end_line})\n- **判定结果**: ${fn.verdict_zh}（漏洞概率: ${(fn.vuln_prob*100).toFixed(2)}%）\n- **疑似 CWE Top-3**:\n`;
      fn.top_cwes.forEach((c, i) => {
        content += `  ${i+1}. **${c.cwe_id} ${c.name_zh}** (置信度 ${(c.similarity*100).toFixed(1)}%) — ${c.advice}\n`;
      });
      content += `\n\`\`\`c\n${fn.code}\n\`\`\`\n\n`;
    });
  }
  const blob = new Blob([content], { type: mime });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `audit_report.${ext}`;
  a.click();
}

init();
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index():
    return HTML_PAGE


@app.get("/api/examples")
def get_examples():
    return JSONResponse({"device": auditor.device_name, "examples": DEMO_EXAMPLES})


@app.post("/api/scan")
def scan_code(code: str = Form(...), filename: str = Form("manual_input.c")):
    report = auditor.audit_source(code, filename=filename)
    return JSONResponse(report)


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=7860)
