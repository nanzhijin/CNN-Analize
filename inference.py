"""
单条音频推理脚本 - 最简使用入口

用法:
  python inference.py path/to/song.wav
  python inference.py path/to/song.wav --model lightweight
  python inference.py path/to/song.wav --checkpoint models/checkpoints/best_model_standard.pt
"""

import os
import sys
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import *
from evaluate import predict_single_audio
import torch


def main():
    parser = argparse.ArgumentParser(
        description="CNN Music Genre Classifier - Single Audio Inference"
    )
    parser.add_argument("audio", type=str, help="Path to audio file (.wav, .mp3)")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Path to model checkpoint")
    parser.add_argument("--model", type=str, default="standard",
                        choices=["standard", "lightweight"])
    args = parser.parse_args()

    if not os.path.exists(args.audio):
        print(f"[ERROR] Audio file not found: {args.audio}")
        sys.exit(1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint_path = args.checkpoint
    if checkpoint_path is None:
        # 尝试自动查找
        candidates = [
            os.path.join(CHECKPOINT_DIR, f"best_model_{args.model}.pt"),
            os.path.join(CHECKPOINT_DIR, "best_model_standard.pt"),
        ]
        for c in candidates:
            if os.path.exists(c):
                checkpoint_path = c
                break

    if checkpoint_path is None or not os.path.exists(checkpoint_path):
        print("[ERROR] No checkpoint found. Please train the model first: python train.py")
        sys.exit(1)

    print(f"[INFO] Checkpoint: {checkpoint_path}")
    print(f"[INFO] Device: {device}")

    genre, confidence = predict_single_audio(args.audio, checkpoint_path, device, GENRES)
    print(f"\n  ✓ Predicted genre: {genre} (confidence: {confidence:.2%})")


if __name__ == "__main__":
    main()
