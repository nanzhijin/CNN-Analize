"""
CnnMusic - 全局配置
基于CNN的音频频谱分类项目
目标：GTZAN音乐流派分类（10类），展示 Spark特征工程 + PyTorch模型训练 的完整管线
"""

import os

# ── 路径配置 ──────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
RAW_AUDIO_DIR = os.path.join(DATA_DIR, "genres")          # GTZAN 原始音频
FEATURE_DIR = os.path.join(DATA_DIR, "features")           # Spark 输出的 Parquet
MODEL_DIR = os.path.join(PROJECT_ROOT, "models")
CHECKPOINT_DIR = os.path.join(MODEL_DIR, "checkpoints")

# ── 音频参数 ──────────────────────────────────────────
SAMPLE_RATE = 22050
DURATION_SEC = 30                                          # GTZAN 每段30秒
N_MELS = 128                                               # 梅尔频带数
N_FFT = 2048
HOP_LENGTH = 512
SPEC_WIDTH = 128                                           # 频谱图 resize 宽度
SPEC_HEIGHT = 128                                          # 频谱图 resize 高度

# ── 数据集参数 ────────────────────────────────────────
GENRES = [
    "blues", "classical", "country", "disco", "hiphop",
    "jazz", "metal", "pop", "reggae", "rock"
]
NUM_CLASSES = len(GENRES)
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15
RANDOM_SEED = 42

# ── 训练参数 ──────────────────────────────────────────
BATCH_SIZE = 32
EPOCHS = 50
LEARNING_RATE = 0.001
WEIGHT_DECAY = 1e-4
DROPOUT = 0.3
EARLY_STOPPING_PATIENCE = 8

# ── Spark 参数 ────────────────────────────────────────
SPARK_APP_NAME = "CnnMusic-FeatureExtraction"
SPARK_MASTER = "local[*]"
SPARK_PARTITIONS = 4                                       # 本地模式分区数

# ── MLflow 参数 ───────────────────────────────────────
EXPERIMENT_NAME = "cnn-music-genre-classification"
