"""
单条音频推理脚本 - 多模态推理入口

用法:
  python inference.py path/to/song.wav                         # 流派分类
  python inference.py path/to/song.wav --mode embedding       # 提取嵌入向量
  python inference.py path/to/song.wav --mode embedding --output emb.npy
"""

import os
import sys
import argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import *


def main():
    parser = argparse.ArgumentParser(
        description="CNN Audio Classifier / Embedding Extractor"
    )
    parser.add_argument("audio", type=str, help="Path to audio file (.wav, .mp3)")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Path to model checkpoint")
    parser.add_argument("--model", type=str, default="standard",
                        choices=["standard", "lightweight"])
    parser.add_argument("--mode", choices=["classify", "embedding"], default="classify",
                        help="classify: genre prediction; embedding: audio embedding vector")
    parser.add_argument("--output", type=str, default=None,
                        help="Save embedding to .npy file (embedding mode)")
    args = parser.parse_args()

    if not os.path.exists(args.audio):
        print(f"[ERROR] Audio file not found: {args.audio}")
        sys.exit(1)

    device = __import__("torch").device(
        "cuda" if __import__("torch").cuda.is_available() else "cpu"
    )

    checkpoint_path = args.checkpoint
    if checkpoint_path is None:
        candidates = [
            os.path.join(CHECKPOINT_DIR, f"best_model_{args.model}.pt"),
            os.path.join(CHECKPOINT_DIR, "best_model_standard.pt"),
        ]
        for c in candidates:
            if os.path.exists(c):
                checkpoint_path = c
                break

    if checkpoint_path is None or not os.path.exists(checkpoint_path):
        print("[ERROR] No checkpoint found. Train first: python train.py")
        sys.exit(1)

    print(f"[INFO] Checkpoint: {checkpoint_path}")
    print(f"[INFO] Device: {device}")

    if args.mode == "embedding":
        # ── 嵌入提取模式 ──
        from recall.audio_embedder import AudioEmbedder

        extractor = AudioEmbedder(checkpoint_path, device)
        embedding = extractor.extract_single(args.audio)

        print(f"\n  Audio: {os.path.basename(args.audio)}")
        print(f"  Embedding dim: {embedding.shape[0]}")
        print(f"  Norm: {np.linalg.norm(embedding):.4f}")
        print(f"  Vector (first 8): {embedding[:8].round(4).tolist()} ...")

        if args.output:
            np.save(args.output, embedding)
            print(f"\n  ✓ Embedding saved to {args.output}")
        else:
            print(f"\n  Use --output to save embedding to .npy file")
    else:
        # ── 分类模式 ──
        from evaluate import predict_single_audio

        genre, confidence = predict_single_audio(
            args.audio, checkpoint_path, device, GENRES
        )
        print(f"\n  ✓ Predicted genre: {genre} (confidence: {confidence:.2%})")


if __name__ == "__main__":
    main()
