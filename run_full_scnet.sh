#!/bin/bash
# SCNet 异构加速卡 BW (64GB) —— 28w 全量去偏数据集 (vcldata_clean) 实验脚本
# 用法:
#   完整对比版(基线+改进版, 约 2.5~3.5 小时): nohup bash run_full_scnet.sh > scnet_full.log 2>&1 &
#   仅跑改进版(节省一半时间, 约 1.5 小时):   ONLY_IMP=1 nohup bash run_full_scnet.sh > scnet_full.log 2>&1 &
set -eo pipefail

mkdir -p results saved_models preprocessed_data

echo "=== [Pre-Check] 检查 NumPy 与 GPU 环境 ==="
python -c "import numpy as np; assert int(np.__version__.split('.')[0]) < 2, f'NumPy {np.__version__} >= 2'" || pip install "numpy<2" -q
python -c "import torch, transformers, sklearn, PIL; print('PyTorch:', torch.__version__, 'CUDA/DTK:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"

echo "=== [0/5] 准备 28w 全量去偏数据集 (vcldata_clean: 224,027 train / 56,007 test) ==="
if [ ! -f preprocessed_data/vcldata_clean_train.pkl ] || [ ! -f preprocessed_data/vcldata_clean_test.pkl ]; then
    if [ ! -f preprocessed_data/vcldata_train.pkl ] || [ ! -f preprocessed_data/vcldata_test.pkl ]; then
        if [ -f dataset/vcldata.zip ]; then
            echo "解压并预处理 dataset/vcldata.zip ..."
            python -m zipfile -e dataset/vcldata.zip dataset/
            python data_preprocess.py --dataset dataset/vcldata.jsonl --dataset_name vcldata --seed 42
        else
            echo "[ERROR] 未找到 preprocessed_data/vcldata_train.pkl 或 dataset/vcldata.zip！"
            exit 1
        fi
    fi
    python prepare_clean_full.py
else
    echo "已检测到 preprocessed_data/vcldata_clean_train.pkl，跳过清洗步骤。"
fi

if [ "${ONLY_IMP:-0}" != "1" ]; then
    echo "=== [1/5] 基线 A: 纯 CodeBERT 微调 (Full Clean 28w, 3 epochs, bs=64) ==="
    python baseline_codebert.py \
        --dataset vcldata_clean \
        --to_checkpoint full_codebert_clean \
        --epochs 3 \
        --train_batch_size 64 \
        --eval_batch_size 128 \
        --gradient_accumulation_steps 1 \
        --code_length 512 \
        --learning_rate 2e-5 \
        --seed 123456 \
        --metrics_out results/full_codebert_clean_metrics.json 2>&1 | tee results/full_codebert_clean.log

    echo "=== [2/5] 基线 B: 原版 CLeVeR 对比预训练 + Zero-Shot (Full Clean 28w, 3 epochs, bs=64) ==="
    python clever.py \
        --output_dir=saved_models \
        --pretrain_text_model_name=pretrained_models/roberta-base \
        --pretrain_code_model_name=pretrained_models/codebert-base \
        --do_train \
        --do_test \
        --eval_last \
        --eval_once_per_epoch \
        --dataset=vcldata_clean \
        --from_checkpoint=full_clever_orig \
        --to_checkpoint=full_clever_orig \
        --epochs 3 \
        --code_length 512 \
        --hidden_size 768 \
        --train_batch_size 64 \
        --eval_batch_size 128 \
        --gradient_accumulation_steps 1 \
        --learning_rate 2e-5 \
        --max_grad_norm 1.0 \
        --evaluate_during_training \
        --seed 123456 2>&1 | tee results/full_clever_orig_pretrain.log
fi

echo "=== [3/5] 改进版 CLeVeR (+MoCo Queue 1024 +Cosine 0.05) 全量预训练 (4 epochs, bs=64) ==="
python clever.py \
    --output_dir=saved_models \
    --pretrain_text_model_name=pretrained_models/roberta-base \
    --pretrain_code_model_name=pretrained_models/codebert-base \
    --do_train \
    --do_test \
    --eval_last \
    --eval_once_per_epoch \
    --dataset=vcldata_clean \
    --from_checkpoint=full_clever_imp \
    --to_checkpoint=full_clever_imp \
    --epochs 4 \
    --code_length 512 \
    --hidden_size 768 \
    --train_batch_size 64 \
    --eval_batch_size 128 \
    --gradient_accumulation_steps 1 \
    --learning_rate 2e-5 \
    --max_grad_norm 1.0 \
    --evaluate_during_training \
    --use_queue \
    --queue_size 1024 \
    --use_cosine_loss \
    --cosine_weight 0.05 \
    --seed 123456 2>&1 | tee results/full_clever_imp_pretrain.log

echo "=== [4/5] 完整改进版探针: 解冻 Top-4 层 + Adapter + Focal(alpha=0.60) + 验证集阈值校准 ==="
python linear_probe.py \
    --output_dir=saved_models \
    --pretrain_text_model_name=pretrained_models/roberta-base \
    --pretrain_code_model_name=pretrained_models/codebert-base \
    --do_train \
    --do_test \
    --eval_once_per_epoch \
    --calibrate_threshold \
    --dataset=vcldata_clean \
    --pretrain_checkpoint=full_clever_imp \
    --pretrain_ckpt_file=model_last.bin \
    --from_checkpoint=full_probe_imp \
    --to_checkpoint=full_probe_imp \
    --epochs 4 \
    --code_length 512 \
    --hidden_size 768 \
    --train_batch_size 64 \
    --eval_batch_size 128 \
    --learning_rate 3e-5 \
    --max_grad_norm 1.0 \
    --evaluate_during_training \
    --unfreeze_top_layers 4 \
    --use_focal_loss \
    --focal_alpha 0.60 \
    --focal_gamma 2.0 \
    --seed 123456 2>&1 | tee results/full_clever_imp_probe_full.log

echo "=== [5/5] 汇总全量 28w 实验结果 ==="
python make_full_summary.py
echo "=== 全部 28w 实验已完成！汇总文件位于 results/full_summary.json，最优权重位于 saved_models/full_probe_imp/ ==="
