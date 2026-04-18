#!/bin/bash

# ==============================================================================
# CẤU HÌNH VÀ CHẠY HUẤN LUYỆN
# ==============================================================================

EXPERIMENT="vnegnn_lba"
MAX_EPOCHS=100
BATCH_SIZE=16
ACCELERATOR="gpu"

echo "--------------------------------------------------------"
echo "Bắt đầu Huấn luyện VN-EGNN-LBA..."
echo "--------------------------------------------------------"

# Trong thiết lập của Cadence, mọi thư viện đã được cài thông qua khối cấu hình 
# `env.python.pip` từ `requirements.txt`!

WANDB_MODE=disabled python3 src/train.py \
    experiment=$EXPERIMENT \
    trainer.max_epochs=$MAX_EPOCHS \
    data.batch_size=$BATCH_SIZE \
    trainer.accelerator=$ACCELERATOR \
    trainer.check_val_every_n_epoch=1 \
    ++callbacks.early_stopping.patience=10 \
    ++callbacks.model_checkpoint.monitor="val/mse" \
    ++callbacks.model_checkpoint.mode="min"

echo "--------------------------------------------------------"
echo "Trình huấn luyện kết thúc hoàn thành! Các file được lưu tại /logs/"
echo "--------------------------------------------------------"
