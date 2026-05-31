"""
模型评估脚本

功能:
  - 加载训练好的 checkpoint，在测试集上评估
  - 输出详细分类报告 + 混淆矩阵
  - 支持单条音频推理

用法:
  python evaluate.py                                    # 评估最新模型
  python evaluate.py --checkpoint models/checkpoints/best_model_standard.pt
  python evaluate.py --audio path/to/song.wav            # 单条音频推理
"""

import os
import sys
import argparse
import json

import torch
import torch.nn as nn
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import *
from models.cnn_model import get_model
from utils.dataset import MelSpectrogramDataset, OnlineMelDataset
from torch.utils.data import DataLoader
from sklearn.metrics import (
    classification_report, confusion_matrix, precision_recall_fscore_support
)


@torch.no_grad()
def evaluate_model(model, loader, device, genres):
    """完整评估"""
    model.eval()
    all_preds, all_labels = [], []

    for images, labels in loader:
        images = images.to(device)
        outputs = model(images)
        _, preds = torch.max(outputs, 1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.numpy())

    acc = (np.array(all_preds) == np.array(all_labels)).mean()
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average="weighted", zero_division=0
    )
    cm = confusion_matrix(all_labels, all_preds)

    return {
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "confusion_matrix": cm.tolist(),
        "genres": genres,
    }, all_preds, all_labels


def print_report(results, genres):
    """打印格式化报告"""
    print("\n" + "=" * 60)
    print("  Model Evaluation Report")
    print("=" * 60)
    print(f"  Accuracy:  {results['accuracy']:.4f}")
    print(f"  Precision: {results['precision']:.4f} (weighted)")
    print(f"  Recall:    {results['recall']:.4f} (weighted)")
    print(f"  F1-score:  {results['f1_score']:.4f} (weighted)")
    print("=" * 60)

    # 混淆矩阵可视化 (ASCII)
    cm = np.array(results["confusion_matrix"])
    print(f"\n  Confusion Matrix:")
    print(f"  {'':>12}", end="")
    for g in genres:
        print(f"{g[:6]:>8}", end="")
    print()

    max_val = cm.max()
    for i, genre in enumerate(genres):
        print(f"  {genre:>12}", end="")
        for j in range(len(genres)):
            val = cm[i][j]
            if val == 0:
                bar = "·"
            elif val == max_val:
                bar = "█"
            else:
                ratio = val / max_val
                bar = "▄" if ratio > 0.5 else "▁"
            print(f"{val:>7}{bar}", end="")
        print()


@torch.no_grad()
def predict_single_audio(audio_path, checkpoint_path, device, genres):
    """单条音频推理"""
    from utils.audio_utils import extract_mel_spectrogram

    # 加载模型
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model = get_model(
        checkpoint.get("config", {}).get("model", "standard"),
        num_classes=len(genres),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    # 提取频谱
    mel_spec = extract_mel_spectrogram(audio_path)
    x = torch.from_numpy(mel_spec).unsqueeze(0).to(device)  # (1, 1, H, W)

    # 推理
    logits = model(x)
    probs = torch.softmax(logits, dim=1).cpu().numpy()[0]

    print(f"\n{'=' * 50}")
    print(f"  Audio: {os.path.basename(audio_path)}")
    print(f"{'=' * 50}")

    # Top-3 预测
    top3_idx = np.argsort(probs)[::-1][:3]
    for rank, idx in enumerate(top3_idx, 1):
        bar = "█" * int(probs[idx] * 30)
        print(f"  {rank}. {genres[idx]:<15} {probs[idx]:.3f} {bar}")

    return genres[top3_idx[0]], probs[top3_idx[0]]


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device}")

    # ── 单条音频推理模式 ──────────────────────────
    if args.audio:
        checkpoint = args.checkpoint or os.path.join(CHECKPOINT_DIR, "best_model_standard.pt")
        if not os.path.exists(checkpoint):
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
        predict_single_audio(args.audio, checkpoint, device, GENRES)
        return

    # ── 批量评估模式 ──────────────────────────────
    checkpoint_path = args.checkpoint or os.path.join(CHECKPOINT_DIR, "best_model_standard.pt")
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}\n"
            f"Please train the model first: python train.py"
        )

    print(f"[INFO] Loading checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    config = checkpoint.get("config", {})
    model_name = config.get("model", "standard")

    model = get_model(model_name, num_classes=NUM_CLASSES)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    print(f"[INFO] Model loaded (epoch {checkpoint.get('epoch', '?')}, val_acc={checkpoint.get('val_acc', 0):.4f})")

    # 加载测试集
    test_ds = OnlineMelDataset(split="test") if not os.path.exists(
        os.path.join(FEATURE_DIR, "gtzan_features.parquet")
    ) else MelSpectrogramDataset(split="test")

    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)

    print(f"[INFO] Test set: {len(test_ds)} samples")

    results, preds, labels = evaluate_model(model, test_loader, device, GENRES)
    print_report(results, GENRES)

    # 保存结果
    results_path = os.path.join(PROJECT_ROOT, "data", "evaluation_results.json")
    os.makedirs(os.path.dirname(results_path), exist_ok=True)
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[INFO] Results saved to {results_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CNN Music Genre Classification - Evaluation")
    parser.add_argument("--checkpoint", type=str, help="Path to model checkpoint")
    parser.add_argument("--audio", type=str, help="Path to a single audio file for inference")
    args = parser.parse_args()
    main(args)
