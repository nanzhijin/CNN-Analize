"""
NLP 文本嵌入提取器

使用 sentence-transformers (MiniLM-L6) 将文本描述转换为 384 维嵌入向量。
零训练：模型预训练完毕，直接加载即用。

文本输入源:
    音乐:  歌词 + 歌名 + 流派描述
    播客:  标题 + 简介 + ASR 转录文本
    纯音乐: 仅元数据 (歌名/作者/流派描述)

用法:
    embedder = TextEmbedder()
    emb = embedder.encode_single("A soulful blues track with guitar solos...")
    embeddings = embedder.encode_batch(["text1", "text2", ...])
"""

import os
import sys
import json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import NLP_MODEL_NAME, TEXT_EMBEDDING_DIM, GENRE_DESC_PATH


class TextEmbedder:
    """sentence-transformers 文本嵌入提取器"""

    def __init__(self, model_name: str = None):
        """
        Args:
            model_name: HuggingFace 模型名，默认 MiniLM-L6
        """
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name or NLP_MODEL_NAME
        print(f"[TextEmbedder] Loading {self.model_name} ...")
        self.model = SentenceTransformer(self.model_name)
        self.embedding_dim = self.model.get_sentence_embedding_dimension()
        print(f"[TextEmbedder] Loaded | dim={self.embedding_dim}")

        # 加载 GTZAN 流派描述
        self.genre_descriptions = self._load_genre_descriptions()

    def _load_genre_descriptions(self) -> dict:
        """加载流派 -> 文本描述映射"""
        path = GENRE_DESC_PATH
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                desc = json.load(f)
            print(f"[TextEmbedder] Loaded {len(desc)} genre descriptions from {path}")
            return desc
        else:
            print(f"[TextEmbedder] WARNING: {path} not found, using genre names only")
            return {}

    @staticmethod
    def get_text_for_audio(file_path: str, genre: str, genre_descriptions: dict = None) -> str:
        """
        根据音频文件路径和流派获取对应文本。

        当前（GTZAN）: 返回流派描述文本
        生产环境:    返回 歌名 + 歌词 (音乐) / 标题 + 简介 + ASR (播客)
        """
        genre_lower = genre.lower()
        if genre_descriptions and genre_lower in genre_descriptions:
            return genre_descriptions[genre_lower]
        # Fallback: just the genre name
        return f"{genre} music"

    def encode_single(self, text: str) -> np.ndarray:
        """单条文本 -> 嵌入 (embedding_dim,)"""
        return self.model.encode(text, normalize_embeddings=True)

    def encode_batch(self, texts: list[str], show_progress: bool = True) -> np.ndarray:
        """批量文本 -> 嵌入 (N, embedding_dim)"""
        return self.model.encode(texts, normalize_embeddings=True, show_progress_bar=show_progress)

    def encode_from_audio_list(self, audio_paths: list[str],
                                genres: list[str]) -> np.ndarray:
        """
        给定音频文件列表和对应流派标签，提取文本嵌入。

        这是「离线批量文本嵌入」的标准入口：
        每条音频 -> 查流派描述 -> 编码为 384d 向量

        Args:
            audio_paths: 音频文件路径列表
            genres: 对应流派名称列表
        Returns:
            embeddings: (N, embedding_dim)
        """
        texts = [
            self.get_text_for_audio(p, g, self.genre_descriptions)
            for p, g in zip(audio_paths, genres)
        ]
        return self.encode_batch(texts)
