"""
Spark 音频特征提取管线

功能:
  1. 扫描原始音频目录 (GTZAN genres/)
  2. 分布式提取梅尔频谱图特征
  3. 输出 Parquet 格式供下游 PyTorch 消费

架构说明:
  - PySpark 做任务调度和并行化
  - librosa 做单条音频的频谱提取 (UDF)
  - Parquet 列式存储，snappy 压缩

为什么用 Spark:
  - 播客平台音频量级可达百万条，单机无法处理
  - 本 Demo 用 GTZAN (1000条) 验证管线架构
  - 架构保持不变，规模从 1000 → 1M 只需换数据源
"""

import os
import sys
import json
import warnings
import numpy as np
from pathlib import Path

warnings.filterwarnings("ignore")

# 添加项目根目录到 path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    RAW_AUDIO_DIR, FEATURE_DIR, SAMPLE_RATE,
    N_MELS, N_FFT, HOP_LENGTH, SPEC_WIDTH, SPEC_HEIGHT, GENRES,
    SPARK_APP_NAME, SPARK_MASTER, SPARK_PARTITIONS,
)


def extract_mel_spectrogram(file_path: str) -> np.ndarray:
    """
    单条音频 → 梅尔频谱图

    Args:
        file_path: 音频文件路径 (wav/mp3/...)
    Returns:
        spectrogram: shape (N_MELS, SPEC_WIDTH), float32
    """
    import librosa
    import soundfile as sf

    try:
        # 使用 soundfile 加载音频 (Windows 上 audioread 可能缺少 ffmpeg)
        y, _sr = sf.read(file_path)
        if _sr != SAMPLE_RATE:
            y = librosa.resample(y, orig_sr=_sr, target_sr=SAMPLE_RATE)

        # 确保音频长度一致 (padding / truncating)
        target_len = SAMPLE_RATE * 30
        if len(y) < target_len:
            y = np.pad(y, (0, target_len - len(y)))
        else:
            y = y[:target_len]

        # 提取梅尔频谱图
        mel_spec = librosa.feature.melspectrogram(
            y=y, sr=sr,
            n_mels=N_MELS,
            n_fft=N_FFT,
            hop_length=HOP_LENGTH,
        )

        # 转 dB 刻度
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)

        # Resize 到固定尺寸 (128 × 128)
        # 使用简单的裁剪/填充策略而非插值，保留频谱特性
        if mel_spec_db.shape[1] > SPEC_WIDTH:
            # 中心裁剪
            start = (mel_spec_db.shape[1] - SPEC_WIDTH) // 2
            mel_spec_db = mel_spec_db[:, start:start + SPEC_WIDTH]
        elif mel_spec_db.shape[1] < SPEC_WIDTH:
            # 右侧填充
            pad_width = SPEC_WIDTH - mel_spec_db.shape[1]
            mel_spec_db = np.pad(mel_spec_db, ((0, 0), (0, pad_width)), mode="constant")

        # 归一化到 [0, 1]
        mel_spec_db = (mel_spec_db - mel_spec_db.min()) / (mel_spec_db.max() - mel_spec_db.min() + 1e-8)

        return mel_spec_db.astype(np.float32)

    except Exception as e:
        print(f"[ERROR] Failed to process {file_path}: {e}")
        return np.zeros((N_MELS, SPEC_WIDTH), dtype=np.float32)


def scan_audio_files(raw_dir: str) -> list:
    """
    扫描 GTZAN 数据集目录结构:
      genres/
        blues/  00000.wav, 00001.wav, ...
        classical/ ...
        ...

    Returns:
        list of (file_path, genre_label) tuples
    """
    records = []
    raw_path = Path(raw_dir)

    if not raw_path.exists():
        raise FileNotFoundError(
            f"GTZAN dataset not found at {raw_path}.\n"
            f"Please download from: https://www.kaggle.com/datasets/andradaolteanu/gtzan-dataset-music-genre-classification\n"
            f"Or run: kaggle datasets download andradaolteanu/gtzan-dataset-music-genre-classification\n"
            f"Then extract to: {raw_path}"
        )

    for genre_dir in raw_path.iterdir():
        if not genre_dir.is_dir():
            continue
        genre = genre_dir.name.lower()
        if genre not in GENRES:
            print(f"[WARN] Unknown genre folder: {genre}, skipping")
            continue

        for audio_file in genre_dir.glob("*.wav"):
            if audio_file.name.startswith("._"):
                continue
            records.append((str(audio_file), genre))
        for audio_file in genre_dir.glob("*.mp3"):
            if audio_file.name.startswith("._"):
                continue
            records.append((str(audio_file), genre))

    print(f"[INFO] Found {len(records)} audio files across {len(set(r[1] for r in records))} genres")
    return records


def run_spark_extraction(spark, records: list):
    """
    Spark 分布式特征提取主流程

    流程:
      1. 创建 RDD/DataFrame
      2. 广播 genre → label 映射
      3. Map: 每条音频 → 梅尔频谱图
      4. 保存为 Parquet (按分区)
    """
    from pyspark.sql.types import (
        StructType, StructField, IntegerType, StringType,
        ArrayType, FloatType, BinaryType,
    )
    import pickle

    genre_to_label = {g: i for i, g in enumerate(GENRES)}

    # 广播 genre 映射
    bc_genre_map = spark.sparkContext.broadcast(genre_to_label)

    def process_audio(file_path, genre):
        """在 executor 上运行的处理函数"""
        label = bc_genre_map.value.get(genre, -1)
        mel_spec = extract_mel_spectrogram(file_path)
        # 展平存储，加载时再 reshape
        return (file_path, genre, label, mel_spec.ravel().tolist())

    # ── 创建 RDD 并行处理 ──────────────────────────
    rdd = spark.sparkContext.parallelize(records, numSlices=SPARK_PARTITIONS)
    processed_rdd = rdd.map(lambda x: process_audio(x[0], x[1]))

    # ── 转换为 DataFrame ───────────────────────────
    schema = StructType([
        StructField("file_path", StringType(), False),
        StructField("genre", StringType(), False),
        StructField("label", IntegerType(), False),
        StructField("mel_spectrogram", ArrayType(FloatType()), False),
    ])
    df = spark.createDataFrame(processed_rdd, schema)

    # ── 添加元数据列 ───────────────────────────────
    df = df.withColumn("spec_shape", f"{N_MELS}x{SPEC_WIDTH}")

    # ── 分区写入 Parquet ───────────────────────────
    output_path = os.path.join(FEATURE_DIR, "gtzan_features.parquet")
    df.repartition(SPARK_PARTITIONS) \
      .write \
      .mode("overwrite") \
      .parquet(output_path)

    # ── 写入元数据 ─────────────────────────────────
    meta = {
        "sample_rate": SAMPLE_RATE,
        "n_mels": N_MELS,
        "n_fft": N_FFT,
        "hop_length": HOP_LENGTH,
        "spec_width": SPEC_WIDTH,
        "spec_height": SPEC_HEIGHT,
        "num_classes": len(GENRES),
        "genres": GENRES,
        "total_records": len(records),
    }
    meta_path = os.path.join(FEATURE_DIR, "metadata.json")
    os.makedirs(FEATURE_DIR, exist_ok=True)
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    print(f"[INFO] Features saved to: {output_path}")
    print(f"[INFO] Metadata saved to: {meta_path}")
    print(f"[INFO] Total records processed: {len(records)}")

    return df


def main():
    """Spark 特征提取入口"""
    from pyspark.sql import SparkSession

    # ── 创建 SparkSession ───────────────────────────
    spark = SparkSession.builder \
        .appName(SPARK_APP_NAME) \
        .master(SPARK_MASTER) \
        .config("spark.sql.shuffle.partitions", str(SPARK_PARTITIONS)) \
        .config("spark.driver.memory", "2g") \
        .config("spark.sql.adaptive.enabled", "true") \
        .getOrCreate()

    spark.sparkContext.setLogLevel("WARN")
    print(f"[INFO] SparkSession created: {spark.version}")
    print(f"[INFO] Master: {SPARK_MASTER}")

    try:
        # 1. 扫描音频文件
        records = scan_audio_files(RAW_AUDIO_DIR)

        if not records:
            print("[ERROR] No audio files found. Please download GTZAN dataset first.")
            return

        # 2. Spark 分布式特征提取
        run_spark_extraction(spark, records)

        # 3. 验证输出
        df_verify = spark.read.parquet(
            os.path.join(FEATURE_DIR, "gtzan_features.parquet")
        )
        df_verify.show(5, truncate=50)
        print(f"\n[INFO] Verification: {df_verify.count()} rows, {len(df_verify.columns)} columns")

    finally:
        spark.stop()
        print("[INFO] SparkSession stopped.")


if __name__ == "__main__":
    main()
