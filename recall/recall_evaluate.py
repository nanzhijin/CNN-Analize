"""
召回评估指标 -- 留一法 Recall@K / MRR@K

评估 CNN 嵌入空间的检索质量。每个 item 作为查询，搜索所有其他 item。
Relevance 定义: 同 genre = relevant (GTZAN 标签)。

三路对比:
    Audio-only: 仅音频嵌入 128d
    Text-only:  仅文本嵌入 384d
    Joint:      联合嵌入 512d

与 GNN 项目对比:
    GNN 项目 MRR@5: LGB=0.56, GNN=0.33 (协同召回)
    本项目 MRR@K:   Audio/Text/Joint (内容召回)
    -> 双通道互补: 协同 + 内容 = 完整召回

用法:
    python -c "from recall.recall_evaluate import compare_modalities; compare_modalities(...)"
"""

import numpy as np
import faiss


def evaluate_recall(embeddings: np.ndarray, labels: np.ndarray,
                    k_values: list = None, metric: str = "cosine",
                    verbose: bool = True) -> dict:
    """
    留一法 Recall@K 和 MRR@K 评估

    对每个 item 作为 query，搜索所有 N-1 个其他 item。
    Relevant = 同 label 的 item。

    Args:
        embeddings: (N, D) 嵌入矩阵
        labels:     (N,) 整数标签
        k_values:   评估的 K 值列表，默认 [1,3,5,10]
        metric:     "cosine" 或 "l2"
        verbose:    是否打印进度
    Returns:
        dict: {"Recall@1": 0.XX, "MRR@1": 0.XX, ...}
    """
    if k_values is None:
        k_values = [1, 3, 5, 10]

    n, d = embeddings.shape

    # 建索引
    emb = embeddings.astype(np.float32).copy()
    if metric == "cosine":
        faiss.normalize_L2(emb)
        index = faiss.IndexFlatIP(d)
    else:
        index = faiss.IndexFlatL2(d)
    index.add(emb)

    # 每个 item 作为 query
    recall = {k: [] for k in k_values}
    mrr = {k: [] for k in k_values}
    per_genre_recall = {}

    for i in range(n):
        q = emb[i:i + 1]
        q_label = labels[i]

        # 搜索所有 item
        distances, indices = index.search(q, n)

        # 排除自身
        mask = indices[0] != i
        sorted_indices = indices[0][mask]
        sorted_labels = labels[sorted_indices]

        # 找到相关 item 的位置
        relevant_positions = np.where(sorted_labels == q_label)[0]

        for k in k_values:
            hit = float(np.any(relevant_positions < k))
            recall[k].append(hit)

            if len(relevant_positions) > 0:
                first_rank = int(relevant_positions[0]) + 1
                mrr[k].append(1.0 / first_rank if first_rank <= k else 0.0)
            else:
                mrr[k].append(0.0)

        # Per-genre tracking
        genre_key = int(q_label)
        if genre_key not in per_genre_recall:
            per_genre_recall[genre_key] = {k: [] for k in k_values}
        for k in k_values:
            per_genre_recall[genre_key][k].append(recall[k][-1])

        if verbose and (i + 1) % 100 == 0:
            print(f"  [{i+1}/{n}] queries evaluated")

    # 汇总
    results = {}
    for k in k_values:
        results[f"Recall@{k}"] = float(np.mean(recall[k]))
        results[f"MRR@{k}"] = float(np.mean(mrr[k]))

    # Weighted Recall@K (逆频率加权)
    genre_counts = {g: 0 for g in set(labels.tolist())}
    for l in labels:
        genre_counts[int(l)] += 1
    for k in k_values:
        weighted = 0.0
        total_weight = 0.0
        for genre, count in genre_counts.items():
            if genre in per_genre_recall and len(per_genre_recall[genre][k]) > 0:
                w = 1.0 / count
                weighted += w * np.mean(per_genre_recall[genre][k])
                total_weight += w
        results[f"Weighted_Recall@{k}"] = float(weighted / total_weight) if total_weight > 0 else 0.0

    return results


def compare_modalities(audio_embs: np.ndarray, text_embs: np.ndarray,
                       joint_embs: np.ndarray, labels: np.ndarray,
                       k_values: list = None, genre_names: list = None) -> dict:
    """
    三路对比评估：Audio vs Text vs Joint

    Args:
        audio_embs: (N, 128)
        text_embs:  (N, 384)
        joint_embs: (N, 512)
        labels:     (N,)
        k_values:   [1, 3, 5, 10] default
        genre_names: GENRES list for reporting
    Returns:
        { "audio": {...}, "text": {...}, "joint": {...} }
    """
    if k_values is None:
        k_values = [1, 3, 5, 10]

    print("\n" + "=" * 68)
    print("  Multi-Modal Recall Evaluation (Leave-One-Out)")
    print("=" * 68)

    all_results = {}
    modalities = [
        ("Audio", audio_embs),
        ("Text",  text_embs),
        ("Joint", joint_embs),
    ]

    for name, embs in modalities:
        print(f"\n  --- {name}-only ---")
        results = evaluate_recall(embs, labels, k_values=k_values, verbose=True)
        all_results[name.lower()] = results

    # -- 格式化对比报告 --
    print("\n" + "=" * 68)
    print("  Recall Comparison -- Content-Based Retrieval")
    print("=" * 68)
    header = f"  {'Metric':<22}"
    for name, _ in modalities:
        header += f" {name:<10}"
    print(header)
    print(f"  {'-' * (22 + 10 * 3)}")

    metrics_to_show = []
    for k in k_values:
        metrics_to_show.append(f"Recall@{k}")
        metrics_to_show.append(f"Weighted_Recall@{k}")
    for k in k_values:
        metrics_to_show.append(f"MRR@{k}")

    for metric in metrics_to_show:
        row = f"  {metric:<22}"
        for name, _ in modalities:
            val = all_results[name.lower()].get(metric, 0.0)
            row += f" {val:<10.4f}"
        print(row)

    print("=" * 68)

    # -- 与 GNN 项目对比 --
    joint_mrr5 = all_results["joint"].get("MRR@5", 0.0)
    joint_recall5 = all_results["joint"].get("Recall@5", 0.0)
    audio_recall5 = all_results["audio"].get("Recall@5", 0.0)

    print(f"\n  Comparative Context (Multi-Channel Recall):")
    print(f"  -------------------------------------------------------")
    print(f"  - Channel             - MRR@5      - Strength          -")
    print(f"  -------------------------------------------------------")
    print(f"  - Content-Audio (Ours)- {all_results['audio'].get('MRR@5', 0):.4f}      - Audio similarity  -")
    print(f"  - Content-Text  (Ours)- {all_results['text'].get('MRR@5', 0):.4f}      - Text similarity   -")
    print(f"  - Content-Joint (Ours)- {joint_mrr5:.4f}      - Multi-modal       -")
    print(f"  - Collab-LGB    (GNN) - 0.5606     - Friend recall     -")
    print(f"  - Collab-GNN    (GNN) - 0.3273     - Graph cold-start  -")
    print(f"  -------------------------------------------------------")

    # 双模态增益
    if joint_recall5 > audio_recall5 and joint_recall5 > all_results["text"]["Recall@5"]:
        gain = joint_recall5 - max(audio_recall5, all_results["text"]["Recall@5"])
        print(f"\n  [OK] Dual-modal gain: +{gain:.1%} over best single modality")
    elif joint_recall5 > 0:
        print(f"\n  [!]  Joint ≈ best single modality -- check text/audio quality")

    print()

    return all_results


def print_per_genre_breakdown(embeddings: np.ndarray, labels: np.ndarray,
                               genre_names: list, k: int = 5):
    """逐流派的 Recall@K 分解 -- 找出哪个流派在拖后腿"""
    print(f"\n  Per-Genre Recall@{k} Breakdown:")
    print(f"  {'Genre':<15} {'Recall@{k}':<12} {'#Samples':<10}")
    print(f"  {'-' * 37}")

    for g_id, g_name in enumerate(genre_names):
        mask = labels == g_id
        if mask.sum() > 0:
            subset = embeddings[mask]
            sub_labels = labels[mask]
            results = evaluate_recall(subset, sub_labels,
                                       k_values=[k], verbose=False)
            r = results.get(f"Recall@{k}", 0.0)
            print(f"  {g_name:<15} {r:<12.4f} {mask.sum():<10}")
    print()
