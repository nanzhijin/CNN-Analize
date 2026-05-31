"""
模型训练主脚本

功能:
  - 从 Parquet (Spark 输出) 或原始音频加载数据
  - CNN 模型训练，含早停和 checkpoint
  - MLflow 实验追踪 (loss/acc/参数)
  - 训练完成后自动评估测试集

用法:
  python train.py                          # 默认配置
  python train.py --epochs 80 --lr 0.0005  # 自定义参数
  python train.py --source online          # 从原始音频在线提取
"""

import os
import sys
import argparse
import time
import json

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    confusion_matrix, classification_report,
)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import *
from models.cnn_model import MelSpectrogramCNN, LightweightMelCNN, get_model
from utils.dataset import MelSpectrogramDataset, OnlineMelDataset, create_dataloaders

import mlflow
import warnings
warnings.filterwarnings("ignore")


# -- 训练工具函数 ------------------------------------

class EarlyStopping:
    """早停机制：监控验证损失，patience 轮不降则停止"""

    def __init__(self, patience: int = 8, min_delta: float = 1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float("inf")
        self.early_stop = False

    def __call__(self, val_loss: float) -> bool:
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        return self.early_stop


def train_one_epoch(model, loader, loss_fn, optimizer, device):
    """单轮训练"""
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = loss_fn(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, loss_fn, device):
    """评估：返回 loss, accuracy, predictions, labels"""
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = loss_fn(outputs, labels)

        total_loss += loss.item() * images.size(0)
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    return total_loss / total, correct / total, all_preds, all_labels


# -- 主训练流程 --------------------------------------

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device}")
    print(f"[INFO] Data source: {args.source}")

    # -- 1. 数据加载 ---------------------------------
    if args.source == "parquet":
        train_ds = MelSpectrogramDataset(split="train")
        val_ds = MelSpectrogramDataset(split="val")
        test_ds = MelSpectrogramDataset(split="test")
    else:
        train_ds = OnlineMelDataset(split="train")
        val_ds = OnlineMelDataset(split="val")
        test_ds = OnlineMelDataset(split="test")

    if len(train_ds) == 0:
        raise RuntimeError(
            "No training data found. Please:\n"
            "  1. Download GTZAN dataset\n"
            "  2. Run `python spark/feature_extraction.py`\n"
            "  Or use `--source online` with raw audio in data/genres/"
        )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    print(f"[INFO] Train: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_ds)}")

    # -- 2. 模型构建 ---------------------------------
    model = get_model(args.model, num_classes=NUM_CLASSES, dropout=args.dropout)
    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[INFO] Model: {args.model} | Params: {n_params:,}")

    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=4, verbose=True
    )
    early_stopping = EarlyStopping(patience=args.early_stop_patience)

    # -- 3. MLflow 追踪 ----------------------------
    mlflow.set_experiment(EXPERIMENT_NAME)
    mlflow.start_run(run_name=f"cnn-music-{args.model}-{time.strftime('%m%d-%H%M')}")

    mlflow.log_params({
        "model": args.model,
        "source": args.source,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "weight_decay": args.weight_decay,
        "dropout": args.dropout,
        "n_params": n_params,
    })

    # -- 4. 训练循环 ---------------------------------
    best_val_acc = 0.0
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    checkpoint_path = os.path.join(CHECKPOINT_DIR, f"best_model_{args.model}.pt")

    print("\n" + "=" * 60)
    print(f"{'Epoch':<8} {'Train Loss':<12} {'Train Acc':<12} {'Val Loss':<12} {'Val Acc':<12}")
    print("=" * 60)

    for epoch in range(args.epochs):
        t_start = time.time()

        train_loss, train_acc = train_one_epoch(model, train_loader, loss_fn, optimizer, device)
        val_loss, val_acc, _, _ = evaluate(model, val_loader, loss_fn, device)

        scheduler.step(val_loss)
        _ = early_stopping(val_loss)

        # 记录
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        mlflow.log_metrics({
            "train_loss": train_loss, "train_acc": train_acc,
            "val_loss": val_loss, "val_acc": val_acc,
            "lr": optimizer.param_groups[0]["lr"],
        }, step=epoch)

        elapsed = time.time() - t_start
        print(f"{epoch+1:<8} {train_loss:<12.4f} {train_acc:<12.4f} {val_loss:<12.4f} {val_acc:<12.4f}  ({elapsed:.1f}s)")

        # 保存最佳模型
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_acc": val_acc,
                "config": {
                    "model": args.model,
                    "num_classes": NUM_CLASSES,
                    "genres": GENRES,
                    "n_mels": N_MELS,
                    "spec_size": (SPEC_HEIGHT, SPEC_WIDTH),
                    "embedding_dim": EMBEDDING_DIM,
                },
            }, checkpoint_path)
            print(f"  [OK] Best model saved (val_acc={val_acc:.4f})")

        if early_stopping.early_stop:
            print(f"\n[INFO] Early stopping triggered at epoch {epoch + 1}")
            break

    print("=" * 60)

    # -- 5. 测试集评估 -----------------------------
    print("\n[INFO] Loading best checkpoint for test evaluation...")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])

    test_loss, test_acc, test_preds, test_labels = evaluate(model, test_loader, loss_fn, device)

    # 详细指标
    precision, recall, f1, _ = precision_recall_fscore_support(
        test_labels, test_preds, average="weighted", zero_division=0
    )
    cm = confusion_matrix(test_labels, test_preds)

    print(f"\n{'-' * 50}")
    print(f"  Test Results")
    print(f"{'-' * 50}")
    print(f"  Loss:      {test_loss:.4f}")
    print(f"  Accuracy:  {test_acc:.4f}")
    print(f"  Precision: {precision:.4f} (weighted)")
    print(f"  Recall:    {recall:.4f} (weighted)")
    print(f"  F1-score:  {f1:.4f} (weighted)")
    print(f"{'-' * 50}")
    print(f"\nClassification Report:\n")
    print(classification_report(test_labels, test_preds, target_names=GENRES, zero_division=0))

    # -- 6. MLflow 最终记录 --------------------------
    mlflow.log_metrics({
        "test_accuracy": test_acc,
        "test_precision": precision,
        "test_recall": recall,
        "test_f1": f1,
        "best_val_accuracy": best_val_acc,
    })

    # 保存混淆矩阵
    cm_path = os.path.join(PROJECT_ROOT, "data", "confusion_matrix.json")
    os.makedirs(os.path.dirname(cm_path), exist_ok=True)
    with open(cm_path, "w") as f:
        json.dump({"matrix": cm.tolist(), "genres": GENRES}, f, indent=2)
    mlflow.log_artifact(cm_path)

    # 保存训练历史
    history_path = os.path.join(PROJECT_ROOT, "data", "training_history.json")
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)
    mlflow.log_artifact(history_path)

    # 注册模型
    mlflow.pytorch.log_model(model, "model")
    mlflow.end_run()

    print(f"\n[INFO] MLflow run completed.")
    print(f"[INFO] Best model: {checkpoint_path}")
    print(f"[INFO] Test accuracy: {test_acc:.4f}")

    return model, history, test_acc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CNN Music Genre Classification - Training")
    parser.add_argument("--source", choices=["parquet", "online"], default="online",
                        help="Data source: parquet (Spark output) or online (raw audio)")
    parser.add_argument("--model", choices=["standard", "lightweight"], default="standard",
                        help="Model architecture")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--weight_decay", type=float, default=WEIGHT_DECAY)
    parser.add_argument("--dropout", type=float, default=DROPOUT)
    parser.add_argument("--early_stop_patience", type=int, default=EARLY_STOPPING_PATIENCE)

    args = parser.parse_args()
    main(args)
