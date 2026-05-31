"""
双模态联合嵌入器

组合 CNN 音频嵌入 (128d) 和 NLP 文本嵌入 (384d)，输出 512d 联合嵌入。

融合策略:
    concat [audio_embedding | text_embedding] -> 512d
    不做加权，因为 FAISS 检索时不同维度的 scale 不一样也没关系
    （cosine similarity 对每维独立归一化）

单模态 fallback:
    - 无音频: text + zeros(128)     -> 512d (NLP 兜底)
    - 无文本: audio + zeros(384)    -> 512d (CNN 兜底)
    - 双模态: audio + text          -> 512d (最强)

用法:
    joint = JointEmbedder(audio_embedder, text_embedder)
    emb = joint.encode_single("song.wav", "blues")
    embs, labels = joint.encode_dataset(dataset)
"""

import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import EMBEDDING_DIM, TEXT_EMBEDDING_DIM, JOINT_EMBEDDING_DIM


class JointEmbedder:
    """CNN + NLP 双模态联合嵌入器"""

    def __init__(self, audio_embedder, text_embedder):
        """
        Args:
            audio_embedder: AudioEmbedder 实例
            text_embedder:  TextEmbedder 实例
        """
        self.audio = audio_embedder
        self.text = text_embedder
        self.embedding_dim = JOINT_EMBEDDING_DIM
        print(f"[JointEmbedder] Initialized | "
              f"audio={self.audio.embedding_dim}d + text={self.text.embedding_dim}d "
              f"= joint {self.embedding_dim}d")

    def encode_single(self, audio_path: str, genre: str,
                      use_audio: bool = True, use_text: bool = True) -> np.ndarray:
        """
        单条音频 -> 联合嵌入

        Args:
            audio_path: 音频文件路径
            genre: 流派名称
            use_audio: 是否使用音频分支（默认 True）
            use_text:  是否使用文本分支（默认 True）
        Returns:
            joint_embedding: (JOINT_EMBEDDING_DIM,)
        """
        parts = []

        if use_audio:
            try:
                audio_emb = self.audio.extract_single(audio_path)
            except Exception as e:
                print(f"[JointEmbedder] Audio extraction failed for {audio_path}: {e}")
                audio_emb = np.zeros(EMBEDDING_DIM, dtype=np.float32)
        else:
            audio_emb = np.zeros(EMBEDDING_DIM, dtype=np.float32)

        if use_text:
            text_str = TextEmbedder.get_text_for_audio(
                audio_path, genre, self.text.genre_descriptions
            )
            text_emb = self.text.encode_single(text_str)
        else:
            text_emb = np.zeros(TEXT_EMBEDDING_DIM, dtype=np.float32)

        parts.append(audio_emb)
        parts.append(text_emb)

        # L2 归一化联合嵌入
        joint = np.concatenate(parts)
        norm = np.linalg.norm(joint)
        if norm > 0:
            joint = joint / norm
        return joint.astype(np.float32)

    def encode_dataset(self, dataset, genres: list[str],
                       use_audio: bool = True, use_text: bool = True,
                       batch_size: int = 32) -> tuple[np.ndarray, np.ndarray]:
        """
        对整个 Dataset 提取联合嵌入

        Args:
            dataset: PyTorch Dataset (返回 spectrogram, label)
            genres: 流派名称列表 (用于文本嵌入)
            use_audio, use_text: 模态开关
            batch_size: AudioEmbedder 提取 batch size
        Returns:
            embeddings: (N, JOINT_EMBEDDING_DIM)
            labels: (N,)
        """
        n = len(dataset)
        all_labels = []

        # 提取音频嵌入
        if use_audio:
            audio_embs, labels = self.audio.extract_dataset(dataset, batch_size)
            all_labels = labels
        else:
            audio_embs = np.zeros((n, EMBEDDING_DIM), dtype=np.float32)
            # 需要手动获取 labels
            all_labels = np.array([dataset[i][1].item() for i in range(n)])

        # 提取文本嵌入
        if use_text:
            audio_paths = [dataset.records[dataset._indices[i]][0] for i in range(n)]
            text_embs = self.text.encode_from_audio_list(audio_paths, genres)
        else:
            text_embs = np.zeros((n, TEXT_EMBEDDING_DIM), dtype=np.float32)

        # 拼接 + 归一化
        joint_embs = np.concatenate([audio_embs, text_embs], axis=1)
        norms = np.linalg.norm(joint_embs, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        joint_embs = joint_embs / norms

        print(f"[JointEmbedder] Extracted {n} joint embeddings, shape={joint_embs.shape}")
        return joint_embs.astype(np.float32), all_labels
