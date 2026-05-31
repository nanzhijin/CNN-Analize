"""
Build complete multi-modal recall pipeline:
  1. Extract audio embeddings (CNN)
  2. Extract text embeddings (MiniLM)
  3. Build joint embeddings
  4. Build FAISS indexes (audio, text, joint)
  5. Run recall evaluation (3-way comparison)
  6. Run A/B test

Usage: python build_recall_index.py [--model standard|lightweight]
"""
import os, sys, argparse, numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import *
from recall.audio_embedder import AudioEmbedder
from recall.text_embedder import TextEmbedder
from recall.faiss_index import build_all_indexes, load_indexes_and_metadata
from recall.recall_evaluate import compare_modalities
from recall.ab_test import run_ab_test
from utils.dataset import OnlineMelDataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="lightweight",
                        choices=["standard", "lightweight"])
    args = parser.parse_args()

    device = "cuda" if __import__("torch").cuda.is_available() else "cpu"
    checkpoint = os.path.join(CHECKPOINT_DIR, f"best_model_{args.model}.pt")
    if not os.path.exists(checkpoint):
        print(f"[ERROR] Checkpoint not found: {checkpoint}")
        print("Train first: python quick_train.py --model", args.model)
        sys.exit(1)

    # ── 1. Load dataset ──────────────────────────
    print("=" * 60)
    print("  Step 1/6: Loading dataset")
    print("=" * 60)
    ds = OnlineMelDataset(split="train")
    print(f"  Dataset: {len(ds)} training samples")

    # ── 2. Audio embeddings ─────────────────────
    print(f"\n{'=' * 60}")
    print(f"  Step 2/6: Extracting audio embeddings ({args.model})")
    print(f"{'=' * 60}")
    audio = AudioEmbedder(checkpoint, device)
    audio_embs, labels = audio.extract_dataset(ds)
    print(f"  Audio embeddings: {audio_embs.shape}")

    # ── 3. Text embeddings ──────────────────────
    print(f"\n{'=' * 60}")
    print(f"  Step 3/6: Extracting text embeddings")
    print(f"{'=' * 60}")
    text = TextEmbedder()
    paths = [ds.records[ds._indices[i]][0] for i in range(len(ds))]
    genres_list = [os.path.basename(os.path.dirname(p)) for p in paths]
    text_embs = text.encode_from_audio_list(paths, genres_list)
    print(f"  Text embeddings: {text_embs.shape}")

    # ── 4. Joint embeddings ─────────────────────
    print(f"\n{'=' * 60}")
    print(f"  Step 4/6: Building joint embeddings")
    print(f"{'=' * 60}")
    joint_embs = np.concatenate([audio_embs, text_embs], axis=1)
    norms = np.linalg.norm(joint_embs, axis=1, keepdims=True) + 1e-8
    joint_embs = (joint_embs / norms).astype(np.float32)
    print(f"  Joint embeddings: {joint_embs.shape}")

    # ── 5. Build FAISS indexes ──────────────────
    print(f"\n{'=' * 60}")
    print(f"  Step 5/6: Building FAISS indexes")
    print(f"{'=' * 60}")
    meta = pd.DataFrame({"file_path": paths, "genre": genres_list})
    build_all_indexes(audio_embs, text_embs, joint_embs, meta)

    # Save embeddings for A/B test
    os.makedirs(FEATURE_DIR, exist_ok=True)
    np.save(os.path.join(FEATURE_DIR, "audio_embeddings.npy"), audio_embs)
    np.save(os.path.join(FEATURE_DIR, "text_embeddings.npy"), text_embs)
    np.save(os.path.join(FEATURE_DIR, "joint_embeddings.npy"), joint_embs)
    np.save(os.path.join(FEATURE_DIR, "recall_labels.npy"), labels)
    print(f"  Embeddings saved to {FEATURE_DIR}/")

    # ── 6. Evaluate & A/B test ──────────────────
    print(f"\n{'=' * 60}")
    print(f"  Step 6/6: Evaluation & A/B Test")
    print(f"{'=' * 60}")

    # 三路召回对比
    compare_modalities(audio_embs, text_embs, joint_embs, labels,
                       genre_names=GENRES)

    # A/B test
    results = run_ab_test(audio_embs, text_embs, joint_embs, labels,
                          genre_names=GENRES, n_bootstrap=10000)

    print(f"\nAll done!")
    print(f"  Model: {args.model} ({audio.model_name})")
    print(f"  N = {len(ds)} samples")
    print(f"  Audio dim: {audio_embs.shape[1]}")
    print(f"  Text dim: {text_embs.shape[1]}")
    print(f"  Joint dim: {joint_embs.shape[1]}")
    print(f"  FAISS indexes: {FEATURE_DIR}/")
    print(f"  Embeddings: {FEATURE_DIR}/")
    print(f"\nNext: python recall/recall_demo.py data/genres/blues/blues.00000.wav --k 5 --modality all")


if __name__ == "__main__":
    main()
