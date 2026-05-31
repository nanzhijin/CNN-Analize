"""
CNN 音频嵌入提取器

从训练好的 CNN checkpoint 加载模型，提取音频的 128 维嵌入向量。
这些嵌入作为「音频指纹」用于内容召回和相似检索。

用法:
    extractor = AudioEmbedder("models/checkpoints/best_model_standard.pt")
    emb = extractor.extract_single("song.wav")           # (128,) 单条
    embs, labels = extractor.extract_dataset(dataset)     # (N, 128) 批量
"""

import os
import sys
import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import EMBEDDING_DIM
from models.cnn_model import get_model


class AudioEmbedder:
    """从训练好的 CNN 模型提取音频嵌入向量"""

    def __init__(self, checkpoint_path: str, device: str = "cpu"):
        """
        Args:
            checkpoint_path: .pt checkpoint 路径 (train.py 产出)
            device: "cpu" 或 "cuda"
        """
        self.device = torch.device(device) if isinstance(device, str) else device

        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        config = checkpoint.get("config", {})
        model_name = config.get("model", "standard")
        num_classes = config.get("num_classes", 10)

        self.model = get_model(model_name, num_classes=num_classes)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()

        self.embedding_dim = config.get("embedding_dim", EMBEDDING_DIM)
        self.model_name = model_name
        print(f"[AudioEmbedder] {model_name} | dim={self.embedding_dim} | device={device}")

    @torch.no_grad()
    def extract_batch(self, images: torch.Tensor) -> np.ndarray:
        """批量提取嵌入。images: (B, 1, H, W) -> embeddings: (B, embedding_dim)"""
        images = images.to(self.device)
        return self.model.extract_embedding(images).cpu().numpy()

    @torch.no_grad()
    def extract_single(self, audio_path: str) -> np.ndarray:
        """
        单条音频 -> 嵌入向量

        Args:
            audio_path: 音频文件路径 (.wav / .mp3)
        Returns:
            embedding: (embedding_dim,) float32
        """
        from utils.audio_utils import extract_mel_spectrogram

        mel_spec = extract_mel_spectrogram(audio_path)       # (1, H, W)
        x = torch.from_numpy(mel_spec).unsqueeze(0).to(self.device)  # (1, 1, H, W)
        return self.model.extract_embedding(x).cpu().numpy()[0]

    def extract_dataset(self, dataset, batch_size: int = 32) -> tuple[np.ndarray, np.ndarray]:
        """
        对整个 PyTorch Dataset 提取嵌入

        Args:
            dataset: MelSpectrogramDataset 或 OnlineMelDataset 实例
            batch_size: DataLoader batch size
        Returns:
            embeddings: (N, embedding_dim)
            labels: (N,) genre label indices
        """
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
        all_embeddings, all_labels = [], []

        for images, labels_batch in loader:
            emb = self.extract_batch(images)
            all_embeddings.append(emb)
            all_labels.append(labels_batch.numpy())

        embeddings = np.concatenate(all_embeddings, axis=0)
        labels = np.concatenate(all_labels, axis=0)
        print(f"[AudioEmbedder] Extracted {len(embeddings)} embeddings, shape={embeddings.shape}")
        return embeddings, labels
