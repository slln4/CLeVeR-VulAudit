# CLeVeR-Improved: De-biased Multi-modal Vulnerability Detection & CWE Auditing System

An improved implementation and engineering application based on **CLeVeR** (*Multi-modal Contrastive Learning for Vulnerability Code Representation*, ACL 2025 Findings), built on the **full de-biased SARD `vcldata` benchmark (280,034 C/C++ functions)**.

## Key Contributions

1. **Shortcut Audit & Full-Dataset De-biasing (`280,034` functions)**
   - Auditing `vcldata` (`224,027` train / `56,007` test) revealed that **98.3%** of raw samples contain `/* FLAW */`/`/* FIX */` comments or leaky identifiers (`bad`, `good`, `flaw`, `fix`, `CWE*`).
   - `prepare_clean_full.py` & `prepare_clean_cwe10.py` strip all comments and anonymize leaky identifiers into neutral tokens (`id_0`, `id_1`, ...) to enforce genuine semantic learning.
2. **Algorithmic Improvements (`model.py`, `clever.py`, `linear_probe.py`)**
   - **MoCo Momentum Encoder & FIFO Queue (`desc_queue`)**: Expands negative capacity (`queue_size=1024`, `m=0.995`) with cosine-similarity false-negative masking (`>= 0.995`).
   - **Stop-Gradient + Joint Cosine Simulator Loss**: Combines `MSE` with cosine directional alignment (`lambda=0.05`) on detached cross-attention targets.
   - **Top-4 Layer Adaptation + Focal Loss + Validation Calibration**: Unfreezes the top 4 Transformer layers + `CodeAdapter`, applies `FocalLoss(alpha=0.60, gamma=2.0)` to handle class imbalance (`27.8%` positive), and calibrates the decision threshold on validation.
3. **Supervised 10-Class CWE Diagnosis (`train_cwe_classifier.py`)**
   - Class-balanced supervised probe across 10 high-risk CWEs (`CWE-78, 121, 122, 129, 190, 284, 390, 400, 416, 476`) achieving **99.90% accuracy** (`0.9946` Macro-F1) on `2,980` unseen de-biased test functions.
4. **FastAPI Static Code Auditing Web System (`audit_engine.py`, `web_app.py`)**
   - Real-time C/C++ editor (direct typing, multi-function splitting, drag-and-drop upload), binary vulnerability risk scoring (`~44 ms`/function on RTX 5060), Top-3 CWE diagnosis with remediation advice, and Markdown/JSON export.

## Verified Results (De-biased Full SARD Test Sets)

| Task / Model | Test Split | Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Contrastive Zero-Shot (MoCo + Cosine) | 56,007 | 0.4155 | 0.2652 | 0.6240 | 0.3722 |
| **CLeVeR-Improved (Top-4 + Focal + Calib)** | **56,007** | **0.8590** | **0.6831** | **0.9178** | **0.7833** |
| **Supervised CWE-10 Probe (10 Classes)** | **2,980** | **0.9990** | **0.9951 (macro)** | **0.9944 (macro)** | **0.9946 (macro-F1)** |

## Project Structure

```text
├── model.py                   # Dual encoders, MoCo queue, CrossAttention, Cosine simulator loss
├── dataset.py                 # PyTorch datasets for pretraining & downstream probing
├── data_preprocess.py         # JSONL preprocessing into train/test splits
├── generate_example.py        # ExampleFeature definition
├── prepare_clean_full.py      # Full 280k de-biasing pipeline (vcldata_clean)
├── prepare_clean_cwe10.py     # De-biased 10-class CWE split builder (cwe10_clean)
├── clever.py                  # Contrastive pretraining & zero-shot evaluation
├── linear_probe.py            # Top-4 + Adapter + Focal probing & threshold calibration
├── train_cwe_classifier.py    # Supervised 10-class CWE classifier training
├── baseline_codebert.py       # Single-modality CodeBERT baseline
├── audit_engine.py            # Multi-function C/C++ parser & dual-branch inference engine
├── web_app.py                 # FastAPI web console & REST endpoints
├── demo_examples.json         # Unseen de-biased C/C++ demo snippets
├── run_full_scnet.sh          # SCNet BW 64GB full 280k training script
├── start_audit_app.ps1        # Windows 1-click Web launcher
├── paper_cvpr/                # Standard CVPR LaTeX manuscript (English)
└── results/                   # Full 280k logs, summaries, and figures
```

## Quick Start (Web Auditing Console)

```powershell
# Ensure pretrained_models/{codebert-base,roberta-base} and saved_models/{full_probe_imp,cwe10_probe} are present
.\start_audit_app.ps1
```
Then open `http://127.0.0.1:7860` in your browser.
