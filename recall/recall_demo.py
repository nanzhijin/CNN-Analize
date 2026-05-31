"""
多模态内容召回端到端 Demo

演示完整管线:
    查询音频 -> Audio Embedding + Text Embedding -> FAISS 检索 -> Top-K 结果

支持三种查询模式:
    --modality audio   纯音频召回
    --modality text    纯文本召回 (输入 query text 而非 audio)
    --modality joint   双模态召回 (默认)
    --modality all     三路对比

用法:
    python recall/recall_demo.py data/genres/blues/00000.wav --k 5
    python recall/recall_demo.py data/genres/blues/00000.wav --modality all --k 5
    python recall/recall_demo.py --text "heavy guitar riffs and fast drums" --k 5
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    CHECKPOINT_DIR, FEATURE_DIR, GENRES, RECALL_K_VALUES,
    AUDIO_INDEX_PATH, TEXT_INDEX_PATH, JOINT_INDEX_PATH,
)
from recall.audio_embedder import AudioEmbedder
from recall.text_embedder import TextEmbedder
from recall.faiss_index import MultiModalRetriever, load_indexes_and_metadata


def resolve_checkpoint(model: str = "standard") -> str:
    """自动查找 checkpoint"""
    candidates = [
        os.path.join(CHECKPOINT_DIR, f"best_model_{model}.pt"),
        os.path.join(CHECKPOINT_DIR, f"best_model_standard.pt"),
        os.path.join(CHECKPOINT_DIR, "best_model_lightweight.pt"),
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    raise FileNotFoundError(
        f"No checkpoint found in {CHECKPOINT_DIR}. Train first: python train.py"
    )


def main():
    parser = argparse.ArgumentParser(
        description="Multi-Modal Content Recall Demo -- Audio + Text Retrieval"
    )
    parser.add_argument("audio", type=str, nargs="?", default=None,
                        help="Query audio file path")
    parser.add_argument("--text", type=str, default=None,
                        help="Query text (for text-only mode)")
    parser.add_argument("--modality", choices=["audio", "text", "joint", "all"],
                        default="all")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--model", choices=["standard", "lightweight"],
                        default="standard")
    parser.add_argument("--output", type=str, default=None,
                        help="Save results to CSV")
    args = parser.parse_args()

    if args.audio is None and args.text is None:
        parser.error("Either an audio file or --text is required")
    if args.modality in ("audio", "joint", "all") and args.audio is None:
        parser.error(f"--modality {args.modality} requires an audio file")
    if args.modality == "text" and args.text is None:
        parser.error("--modality text requires --text")

    device = "cuda" if __import__("torch").cuda.is_available() else "cpu"

    # -- 1. 加载模型和索引 --------------------------
    checkpoint = args.checkpoint or resolve_checkpoint(args.model)
    print(f"[1/4] Loading AudioEmbedder: {checkpoint}")
    audio_embedder = AudioEmbedder(checkpoint, device)

    print(f"[2/4] Loading TextEmbedder ...")
    text_embedder = TextEmbedder()

    print(f"[3/4] Loading FAISS indexes ...")
    audio_index, text_index, joint_index, metadata = load_indexes_and_metadata()

    print(f"[4/4] Building retriever ...")
    retriever = MultiModalRetriever(
        audio_index, text_index, joint_index, metadata,
        audio_embedder=audio_embedder,
        text_embedder=text_embedder,
    )

    # -- 2. 查询 --------------------------------------
    if args.modality == "text" or (args.text and args.audio is None):
        # 纯文本查询
        query_text = args.text
        print(f"\n{'=' * 65}")
        print(f"  Query (text): \"{query_text}\"")
        print(f"{'=' * 65}")
        results = retriever.query_by_text(query_text, k=args.k)
    else:
        # 音频查询
        if not os.path.exists(args.audio):
            print(f"[ERROR] Audio not found: {args.audio}")
            sys.exit(1)

        genre = retriever._lookup_genre(args.audio)
        print(f"\n{'=' * 65}")
        print(f"  Query: {os.path.basename(args.audio)}")
        print(f"  Genre: {genre}")
        print(f"  Modality: {args.modality}")
        print(f"{'=' * 65}")

        results = retriever.query_by_audio(
            args.audio, k=args.k, mode=args.modality
        )

    # -- 3. 展示结果 ----------------------------------
    if args.modality == "all":
        for mode in ["audio", "text", "joint"]:
            subset = results[results["mode"] == mode]
            if len(subset) == 0:
                continue
            print(f"\n  -- {mode.upper()} MODE (Top-{args.k}) --")
            print(f"  {'Rank':<6} {'Genre':<14} {'Score':<10} {'File'}")
            print(f"  {'-' * 55}")
            for _, row in subset.iterrows():
                fname = os.path.basename(row["file_path"])
                print(f"  {int(row['rank']):<6} {row['genre']:<14} "
                      f"{row['score']:<10.4f} {fname}")
    else:
        print(f"\n  {'Rank':<6} {'Genre':<14} {'Score':<10} {'File'}")
        print(f"  {'-' * 50}")
        for _, row in results.iterrows():
            fname = os.path.basename(row["file_path"])
            print(f"  {int(row['rank']):<6} {row['genre']:<14} "
                  f"{row['score']:<10.4f} {fname}")

    print(f"\n{'=' * 65}")

    # -- 4. 频谱图可视化（可选） ----------------------
    if args.audio and args.modality != "text":
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            from utils.audio_utils import extract_mel_spectrogram

            # 仅 joint 模式做可视化
            joint_results = results if args.modality != "all" else results[results["mode"] == "joint"]
            n_viz = min(args.k, 4)

            fig, axes = plt.subplots(1, n_viz + 1, figsize=(3.5 * (n_viz + 1), 3))

            q_spec = extract_mel_spectrogram(args.audio)
            axes[0].imshow(q_spec.squeeze(0), origin="lower", aspect="auto", cmap="magma")
            axes[0].set_title(f"Query\n{os.path.basename(args.audio)[:20]}", fontsize=8)
            axes[0].axis("off")

            for i in range(n_viz):
                if i >= len(joint_results):
                    break
                path = joint_results.iloc[i]["file_path"]
                if os.path.exists(path):
                    r_spec = extract_mel_spectrogram(path)
                    axes[i + 1].imshow(r_spec.squeeze(0), origin="lower",
                                        aspect="auto", cmap="magma")
                    axes[i + 1].set_title(f"#{i+1} {joint_results.iloc[i]['genre']}",
                                          fontsize=8)
                axes[i + 1].axis("off")

            plt.suptitle("Multi-Modal Content Recall -- Spectrogram Comparison",
                         fontsize=11, fontweight="bold")
            plt.tight_layout()
            out_path = os.path.join(FEATURE_DIR, "recall_demo_spectrograms.png")
            os.makedirs(FEATURE_DIR, exist_ok=True)
            plt.savefig(out_path, dpi=150, bbox_inches="tight")
            print(f"[INFO] Spectrogram visualization saved to {out_path}")

        except Exception as e:
            print(f"[INFO] Visualization skipped: {e}")

    if args.output:
        results.to_csv(args.output, index=False)
        print(f"[INFO] Results saved to {args.output}")


if __name__ == "__main__":
    main()
