"""
FAISS 多模态检索索引

三路索引:
    audio_index: 仅音频 128d -> 音频主打 (音乐/声音)
    text_index:  仅文本 384d -> 文本主打 (播客/歌词)
    joint_index: 联合 512d -> 双模态最强

检索器支持三种查询模式:
    - "audio":  音频嵌入 -> 仅音频索引检索
    - "text":   文本嵌入 -> 仅文本索引检索
    - "joint":  联合嵌入 -> 联合索引检索 (默认)
    - "all":    三路都跑 -> 对比结果

用法:
    # 建索引
    audio_index, text_index, joint_index = build_all_indexes(
        audio_embs, text_embs, joint_embs, metadata_df
    )

    # 检索
    retriever = MultiModalRetriever(audio_index, text_index, joint_index, metadata)
    results = retriever.query_by_audio("song.wav", k=5, mode="joint")
"""

import os
import sys
import numpy as np
import pandas as pd
import faiss

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    AUDIO_INDEX_PATH, TEXT_INDEX_PATH, JOINT_INDEX_PATH,
    EMBEDDING_DIM, TEXT_EMBEDDING_DIM, JOINT_EMBEDDING_DIM,
    FEATURE_DIR,
)


def build_faiss_index(embeddings: np.ndarray, metric: str = "cosine") -> faiss.Index:
    """
    构建 FAISS 索引

    Args:
        embeddings: (N, D) float32 嵌入矩阵
        metric: "cosine" (余弦相似) 或 "l2" (欧氏距离)
    Returns:
        faiss.Index (IndexFlatIP for cosine, IndexFlatL2 for l2)
    """
    d = embeddings.shape[1]
    emb = embeddings.astype(np.float32).copy()

    if metric == "cosine":
        faiss.normalize_L2(emb)  # L2 norm -> inner product = cosine similarity
        index = faiss.IndexFlatIP(d)
    else:
        index = faiss.IndexFlatL2(d)

    index.add(emb)
    print(f"[FAISS] Built {metric} index | dimension={d} | n={index.ntotal}")
    return index


def build_all_indexes(
    audio_embs: np.ndarray,
    text_embs: np.ndarray,
    joint_embs: np.ndarray,
    metadata: pd.DataFrame = None,
) -> tuple:
    """
    构建三路 FAISS 索引

    Args:
        audio_embs: (N, 128) 音频嵌入
        text_embs:  (N, 384) 文本嵌入
        joint_embs: (N, 512) 联合嵌入
        metadata:   DataFrame (保存为 Parquet)
    Returns:
        (audio_index, text_index, joint_index)
    """
    audio_index = build_faiss_index(audio_embs, metric="cosine")
    text_index = build_faiss_index(text_embs, metric="cosine")
    joint_index = build_faiss_index(joint_embs, metric="cosine")

    # 保存索引
    os.makedirs(FEATURE_DIR, exist_ok=True)
    faiss.write_index(audio_index, AUDIO_INDEX_PATH)
    faiss.write_index(text_index, TEXT_INDEX_PATH)
    faiss.write_index(joint_index, JOINT_INDEX_PATH)
    print(f"[FAISS] Indexes saved to {FEATURE_DIR}/")

    # 保存 metadata
    if metadata is not None:
        meta_path = os.path.join(FEATURE_DIR, "faiss_metadata.parquet")
        metadata.to_parquet(meta_path, index=False)
        print(f"[FAISS] Metadata saved: {meta_path}")

    return audio_index, text_index, joint_index


class MultiModalRetriever:
    """
    多模态 FAISS 检索器

    支持音频 / 文本 / 联合三种查询模式，以及 "all" 模式（三路对比）。
    """

    def __init__(self, audio_index: faiss.Index, text_index: faiss.Index,
                 joint_index: faiss.Index, metadata: pd.DataFrame,
                 audio_embedder=None, text_embedder=None, joint_embedder=None):
        """
        Args:
            audio_index, text_index, joint_index: FAISS 索引
            metadata: DataFrame，至少包含 [file_path, genre] 列
            audio_embedder: AudioEmbedder 实例（用于音频查询）
            text_embedder:  TextEmbedder 实例（用于文本查询）
            joint_embedder: JointEmbedder 实例（用于联合查询）
        """
        self.indexes = {
            "audio": audio_index,
            "text": text_index,
            "joint": joint_index,
        }
        self.metadata = metadata
        self.audio_embedder = audio_embedder
        self.text_embedder = text_embedder
        self.joint_embedder = joint_embedder

    def query_by_audio(self, audio_path: str, k: int = 10,
                       mode: str = "joint") -> pd.DataFrame:
        """通过音频文件路径查询"""
        # 提取各个嵌入
        audio_emb = self.audio_embedder.extract_single(audio_path) if self.audio_embedder else None

        if mode in ("audio", "joint", "all"):
            if audio_emb is None:
                raise ValueError("AudioEmbedder required for audio/joint query")

        if mode in ("text", "joint", "all"):
            if self.text_embedder is None:
                raise ValueError("TextEmbedder required for text/joint query")
            genre = self._lookup_genre(audio_path)
            text_str = self.text_embedder.get_text_for_audio(
                audio_path, genre, self.text_embedder.genre_descriptions
            )
            text_emb = self.text_embedder.encode_single(text_str)
        else:
            text_emb = None

        return self._search(audio_emb, text_emb, k, mode)

    def query_by_text(self, text: str, k: int = 10) -> pd.DataFrame:
        """纯文本查询（不需要音频文件）"""
        if self.text_embedder is None:
            raise ValueError("TextEmbedder required for text query")
        text_emb = self.text_embedder.encode_single(text)
        return self._search(None, text_emb, k, mode="text")

    def _search(self, audio_emb: np.ndarray, text_emb: np.ndarray,
                k: int, mode: str) -> pd.DataFrame:
        """核心搜索逻辑"""
        results_list = []

        for m in (["audio", "text", "joint"] if mode == "all" else [mode]):
            # 构造 query embedding
            if m == "audio":
                q = audio_emb.reshape(1, -1).astype(np.float32)
            elif m == "text":
                q = text_emb.reshape(1, -1).astype(np.float32)
            else:  # joint
                parts = []
                parts.append(audio_emb if audio_emb is not None
                             else np.zeros(EMBEDDING_DIM, dtype=np.float32))
                parts.append(text_emb if text_emb is not None
                             else np.zeros(TEXT_EMBEDDING_DIM, dtype=np.float32))
                q = np.concatenate(parts).reshape(1, -1).astype(np.float32)

            # 归一化
            faiss.normalize_L2(q)

            # 搜索
            distances, indices = self.indexes[m].search(q, k)

            for i in range(k):
                idx = indices[0][i]
                score = float(distances[0][i])
                if idx >= 0 and idx < len(self.metadata):
                    row = self.metadata.iloc[idx]
                    results_list.append({
                        "mode": m,
                        "rank": i + 1,
                        "score": score,
                        "file_path": row["file_path"],
                        "genre": row["genre"],
                    })

        results = pd.DataFrame(results_list)
        if mode == "all":
            return results.sort_values(["mode", "rank"])
        return results

    def _lookup_genre(self, audio_path: str) -> str:
        """从 metadata 中查找音频文件的流派"""
        matches = self.metadata[self.metadata["file_path"] == audio_path]
        if len(matches) > 0:
            return matches.iloc[0]["genre"]
        # fallback: 从路径推断
        import pathlib
        return pathlib.Path(audio_path).parent.name


def load_indexes_and_metadata(
    audio_path: str = None, text_path: str = None,
    joint_path: str = None, metadata_path: str = None,
) -> tuple:
    """便捷函数：加载已保存的索引和 metadata"""
    audio_path = audio_path or AUDIO_INDEX_PATH
    text_path = text_path or TEXT_INDEX_PATH
    joint_path = joint_path or JOINT_INDEX_PATH
    metadata_path = metadata_path or os.path.join(FEATURE_DIR, "faiss_metadata.parquet")

    audio_index = faiss.read_index(audio_path)
    text_index = faiss.read_index(text_path)
    joint_index = faiss.read_index(joint_path)
    metadata = pd.read_parquet(metadata_path)

    print(f"[FAISS] Loaded indexes: audio={audio_index.ntotal}, "
          f"text={text_index.ntotal}, joint={joint_index.ntotal}")
    print(f"[FAISS] Metadata: {len(metadata)} rows")

    return audio_index, text_index, joint_index, metadata
