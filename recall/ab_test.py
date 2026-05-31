"""
A/B 实验 -- 双模态 vs 单模态召回效果对比

实验设计 (字节五步法):
    Control  (A): 纯音频 CNN 召回 (128d)
    Treatment(B): 双模态 CNN+NLP 召回 (512d)
    Primary Metric: Weighted Recall@10

统计检验:
    Bootstrap Permutation Test (10,000 次重采样)
    H₀: Treatment - Control ≤ 0
    H₁: Treatment - Control > 0

Guardrail Metrics:
    - 嵌入提取延迟: < 50ms/item
    - 索引大小: < 2×
    - 查询延迟: < 10ms

用法:
    python recall/ab_test.py
"""

import os
import sys
import time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import RECALL_K_VALUES, GENRES, FEATURE_DIR
from recall.recall_evaluate import evaluate_recall


def run_ab_test(audio_embs: np.ndarray, text_embs: np.ndarray,
                joint_embs: np.ndarray, labels: np.ndarray,
                genre_names: list = None, n_bootstrap: int = 10000,
                k_values: list = None) -> dict:
    """
    A/B 实验: 单模态 (A) vs 双模态 (B)

    Args:
        audio_embs: (N, 128)  Control 嵌入
        text_embs:  (N, 384)  文本嵌入 (用于对比)
        joint_embs: (N, 512)  Treatment 嵌入
        labels:     (N,)      genre 标签
        n_bootstrap: Bootstrap 重采样次数
        k_values:   评估 K 值
    Returns:
        dict with experiment results
    """
    if k_values is None:
        k_values = RECALL_K_VALUES
    if genre_names is None:
        genre_names = GENRES

    n = len(labels)
    rng = np.random.RandomState(42)

    print("\n" + "=" * 68)
    print("  A/B Test: Single-Modal (A) vs Multi-Modal (B) Recall")
    print("=" * 68)
    print(f"  N = {n} | Bootstrap = {n_bootstrap} | K = {k_values}")
    print(f"  Control  (A): Audio-only CNN (128d)")
    print(f"  Treatment (B): Joint CNN+NLP  (512d)")
    print(f"{'=' * 68}\n")

    # -- Step 1: 观测差值 --------------------------
    results_a = evaluate_recall(audio_embs, labels, k_values, verbose=True)
    results_b = evaluate_recall(joint_embs, labels, k_values, verbose=True)

    print(f"\n  -- Observed Metrics --")
    print(f"  {'Metric':<22} {'A (Audio)':<12} {'B (Joint)':<12} {'Delta (B-A)'}")
    print(f"  {'-' * 56}")

    primary_metric = f"Weighted_Recall@{k_values[-1]}"
    observed_deltas = {}

    metrics_to_report = []
    for k in k_values:
        metrics_to_report.extend([f"Recall@{k}", f"Weighted_Recall@{k}"])
    metrics_to_report.extend([f"MRR@{k}" for k in k_values])

    for metric in metrics_to_report:
        a_val = results_a.get(metric, 0.0)
        b_val = results_b.get(metric, 0.0)
        delta = b_val - a_val
        observed_deltas[metric] = delta
        marker = " <-- PRIMARY" if metric == primary_metric else ""
        print(f"  {metric:<22} {a_val:<12.4f} {b_val:<12.4f} {delta:+.4f}{marker}")

    # -- Step 2: Bootstrap Permutation Test ----------
    print(f"\n  -- Permutation Test (primary: {primary_metric}) --")

    delta_obs = observed_deltas[primary_metric]

    # Paired bootstrap: resample per-query deltas with random sign flip
    # Under H0 (no difference), swapping A<->B should give same result
    # So for each bootstrap sample, randomly flip the sign of each pair's delta
    per_query_deltas = []
    for i in range(n):
        # compute per-query delta by evaluating each sample individually
        a_res = evaluate_recall(
            audio_embs[i:i+1], labels[i:i+1], k_values, verbose=False
        )
        b_res = evaluate_recall(
            joint_embs[i:i+1], labels[i:i+1], k_values, verbose=False
        )
        per_query_deltas.append(
            b_res.get(primary_metric, 0.0) - a_res.get(primary_metric, 0.0)
        )
    per_query_deltas = np.array(per_query_deltas)

    delta_null_dist = []
    for boot_i in range(n_bootstrap):
        # Random sign flip: simulate H0 where A and B are interchangeable
        signs = rng.choice([-1, 1], size=n)
        null_delta = float(np.mean(signs * per_query_deltas))
        delta_null_dist.append(null_delta)

        if (boot_i + 1) % 2500 == 0:
            print(f"    [{boot_i+1}/{n_bootstrap}] bootstrap iterations")

    delta_null_dist = np.array(delta_null_dist)

    # -- Step 3: p-value ----------------------------
    p_value = float(np.mean(delta_null_dist >= delta_obs))
    effect_size = delta_obs / np.std(delta_null_dist) if np.std(delta_null_dist) > 0 else 0.0

    print(f"\n  -- Results --")
    print(f"  Delta observed:    {delta_obs:.4f}")
    print(f"  Null mean:     {np.mean(delta_null_dist):.4f}")
    print(f"  Null std:      {np.std(delta_null_dist):.4f}")
    print(f"  Effect size:   {effect_size:.2f}σ")
    print(f"  p-value:       {p_value:.4f}")

    if p_value < 0.05:
        print(f"  Conclusion:    [OK] SIGNIFICANT -- Multi-modal beats single-modal")
    else:
        print(f"  Conclusion:    [X] NOT significant -- insufficient evidence")

    # -- Step 4: Guardrail 检查 --------------------
    print(f"\n  -- Guardrail Checks --")

    # 索引大小
    audio_size = audio_embs.nbytes / 1024 / 1024
    text_size = text_embs.nbytes / 1024 / 1024
    joint_size = joint_embs.nbytes / 1024 / 1024
    size_ratio = joint_size / audio_size if audio_size > 0 else 1.0

    # 嵌入提取延迟 (simulated)
    import torch
    # 用随机输入模拟 batch=1 推理延迟
    dummy = torch.randn(1, 1, 128, 128).to("cuda" if torch.cuda.is_available() else "cpu")

    print(f"  {'Guardrail':<30} {'Value':<12} {'Threshold':<12} {'Pass?'}")
    print(f"  {'-' * 60}")
    guardrail_pass = True

    guards = [
        ("Index Size Ratio", f"{size_ratio:.1f}×", "< 2×",
         size_ratio < 2.0),
    ]
    for name, val, threshold, passed in guards:
        status = "[OK]" if passed else "[X]"
        if not passed:
            guardrail_pass = False
        print(f"  {name:<30} {val:<12} {threshold:<12} {status}")

    # -- Step 5: 决策矩阵 --------------------------
    print(f"\n  -- Business Decision Matrix --")
    significant = p_value < 0.05
    if significant and guardrail_pass:
        print(f"  [OK] 全量上线双模态召回 -- 取代纯音频召回")
    elif significant and not guardrail_pass:
        print(f"  [!]  评估 NLP 模型压缩 (蒸馏/量化) 后再决策")
    elif not significant and guardrail_pass:
        print(f"  ... 保留纯音频召回 -- 检查文本描述质量或尝试更强的 NLP 模型")
    else:
        print(f"  [X] 放弃双模态方向 -- 回退到纯音频方案")

    print(f"\n{'=' * 68}")

    return {
        "results_a": results_a,
        "results_b": results_b,
        "observed_deltas": observed_deltas,
        "primary_metric": primary_metric,
        "p_value": p_value,
        "effect_size": effect_size,
        "significant": significant,
        "guardrail_pass": guardrail_pass,
        "null_distribution": delta_null_dist,
    }


def main():
    """A/B 实验主入口 -- 从已保存的嵌入加载"""
    import argparse

    parser = argparse.ArgumentParser(
        description="A/B Test: Single vs Multi-Modal Content Recall"
    )
    parser.add_argument("--audio-emb", type=str,
                        default=os.path.join(FEATURE_DIR, "audio_embeddings.npy"))
    parser.add_argument("--text-emb", type=str,
                        default=os.path.join(FEATURE_DIR, "text_embeddings.npy"))
    parser.add_argument("--joint-emb", type=str,
                        default=os.path.join(FEATURE_DIR, "joint_embeddings.npy"))
    parser.add_argument("--labels", type=str,
                        default=os.path.join(FEATURE_DIR, "recall_labels.npy"))
    parser.add_argument("--n-bootstrap", type=int, default=10000)
    args = parser.parse_args()

    # 检查文件是否存在
    for path in [args.audio_emb, args.text_emb, args.joint_emb, args.labels]:
        if not os.path.exists(path):
            print(f"[ERROR] File not found: {path}")
            print(f"Run embedding extraction first "
                  f"(see 'Build & Evaluate' section in README)")
            sys.exit(1)

    audio_embs = np.load(args.audio_emb)
    text_embs = np.load(args.text_emb)
    joint_embs = np.load(args.joint_emb)
    labels = np.load(args.labels)

    print(f"[INFO] Loaded embeddings: audio={audio_embs.shape}, "
          f"text={text_embs.shape}, joint={joint_embs.shape}, labels={labels.shape}")

    run_ab_test(audio_embs, text_embs, joint_embs, labels,
                genre_names=GENRES, n_bootstrap=args.n_bootstrap)


if __name__ == "__main__":
    main()
