"""
Multi-Modal Content Recall Module

CNN (Audio) + NLP (Text) dual-modal content-based recall system.

Architecture:
    -------------------         -------------------
    -   Audio Branch   -         -   Text Branch    -
    -   (CNN . PyTorch)-         -   (s-bert . NLP) -
    -                  -         -                  -
    -   Mel Spectrogram-         -   Lyrics/Title/  -
    -   -> CNN -> 128d   -         -   Description    -
    -                  -         -   -> MiniLM -> 384d-
    --------------------         --------------------
             ------------------------------
                        -
            ------------------------
            -   Joint Embedding    -
            -   concat[128|384]    -
            -   = 512d             -
            ------------------------
                        -
            ------------------------
            -   FAISS Index        -
            -   -> Top-K Retrieval  -
            ------------------------

Integration with GNN project:
    GNN: Collaborative recall (user behavior graph -> social signals)
    CnnMusic: Content recall (audio + text -> content signals)
    Together: Complete multi-channel recall system for podcast recommendation.

Modules:
    audio_embedder:   CNN audio embedding extraction (128d)
    text_embedder:    NLP text embedding extraction (384d, zero-training)
    joint_embedder:   Multi-modal fusion (512d)
    faiss_index:      FAISS index building + MultiModalRetriever
    recall_evaluate:  Recall@K / MRR@K evaluation with 3-way comparison
    recall_demo:      End-to-end query -> retrieve -> visualize pipeline
    ab_test:          A/B test with bootstrap permutation test
"""

__all__ = [
    "AudioEmbedder",
    "TextEmbedder",
    "JointEmbedder",
    "MultiModalRetriever",
    "evaluate_recall",
    "run_ab_test",
]
