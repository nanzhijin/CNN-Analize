# CnnMusic — 基于 CNN + Spark 的音频流派分类

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6-orange.svg)](https://pytorch.org)
[![Spark](https://img.shields.io/badge/Spark-3.4+-red.svg)](https://spark.apache.org)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**展示能力：** 推荐/搜索系统的内容理解管线 → Spark 分布式特征工程 + PyTorch CNN 模型训练 + MLflow 实验追踪

> 面向岗位：算法工程师（推荐/搜索/音频理解方向）

---

## 🏗️ 架构

```
原始音频 (.wav)
    │
    ▼
┌─────────────────────────────┐
│   Spark 分布式特征提取       │  ← PySpark + librosa UDF
│   梅尔频谱图 (128×128)       │     并行化处理，输出 Parquet
└─────────────┬───────────────┘
              │  Parquet
              ▼
┌─────────────────────────────┐
│   PyTorch DataLoader        │  ← 从 Parquet / 在线加载
│   train / val / test 划分   │     分层采样，按流派平衡
└─────────────┬───────────────┘
              │
              ▼
┌─────────────────────────────┐
│   CNN 模型训练               │  ← 4层卷积 + BatchNorm + Dropout
│   + MLflow 实验追踪          │     早停、学习率调度、checkpoint
└─────────────┬───────────────┘
              │
              ▼
┌─────────────────────────────┐
│   推理服务                    │  ← 单条音频 → 流派分类
│   + 混淆矩阵分析              │     Top-3 预测 + 置信度
└─────────────────────────────┘
```

## 📁 项目结构

```
CnnMusic/
├── config.py                      # 全局配置
├── train.py                       # 训练主脚本 (MLflow 追踪)
├── evaluate.py                    # 评估脚本 + 单条推理
├── inference.py                   # 最简推理入口
├── requirements.txt
├── README.md
│
├── spark/
│   └── feature_extraction.py      # Spark 分布式特征管线
│
├── models/
│   ├── cnn_model.py               # CNN 模型定义 (标准 + 轻量)
│   └── checkpoints/               # 模型 checkpoint
│
├── utils/
│   ├── dataset.py                 # PyTorch Dataset (Parquet/在线)
│   └── audio_utils.py             # 音频处理 + 数据增强
│
└── data/
    ├── genres/                     # GTZAN 原始音频 (需下载)
    ├── features/                   # Spark 输出的 Parquet
    └── *_results.json             # 评估结果
```

## 🚀 快速开始

### 1. 环境安装

```bash
pip install -r requirements.txt
```

### 2. 下载数据集

```bash
# 方式 A: Kaggle (推荐)
kaggle datasets download andradaolteanu/gtzan-dataset-music-genre-classification
unzip gtzan-dataset-music-genre-classification.zip -d data/

# 方式 B: 手动下载
# https://www.kaggle.com/datasets/andradaolteanu/gtzan-dataset-music-genre-classification
# 解压后确保目录结构为: data/genres/blues/00000.wav ...
```

### 3. 特征提取 (Spark 管线)

```bash
python spark/feature_extraction.py
```

输出: `data/features/gtzan_features.parquet` + `data/features/metadata.json`

### 4. 模型训练

```bash
# 标准 CNN (推荐)
python train.py --source parquet --model standard --epochs 50

# 在线提取模式 (无需 Spark)
python train.py --source online

# 轻量 CNN (移动端部署)
python train.py --model lightweight --lr 0.0005
```

训练日志自动追踪到 MLflow: `mlflow ui`

### 5. 评估 & 推理

```bash
# 测试集评估
python evaluate.py

# 单条音频推理
python inference.py path/to/song.wav
```

## 📊 数据集

**GTZAN — 音乐流派分类基准数据集**

| 指标 | 值 |
|------|-----|
| 流派数 | 10 (blues, classical, country, disco, hiphop, jazz, metal, pop, reggae, rock) |
| 每类样本 | 100 |
| 总样本 | 1,000 |
| 音频长度 | 30 秒 |
| 采样率 | 22,050 Hz |
| 格式 | .wav |

## 🧠 模型

### 标准 CNN (`MelSpectrogramCNN`)
- 输入: (1, 128, 128) 梅尔频谱图
- 4 层卷积 + BatchNorm + ReLU + MaxPool
- AdaptiveAvgPool → 全连接分类头
- 参数量: ~1.1M

### 轻量 CNN (`LightweightMelCNN`)
- 参数量: ~200K (1/5)
- 适合移动端/边缘部署
- 精度略降，速度大幅提升

## 🔧 技术栈

| 环节 | 技术 | 规模扩展 |
|------|------|----------|
| 特征工程 | **Spark** + librosa | 1000 → 百万条，只需扩分区 |
| 数据存储 | **Parquet** (snappy压缩) | 列式存储，高压缩比 |
| 模型训练 | **PyTorch** + MLflow | GPU 单机 → 多卡 |
| 实验管理 | **MLflow** | 参数/指标/模型版本追踪 |
| 推理 | PyTorch | TorchScript 导出，移动端部署 |

## 🎯 面试叙事

**这个项目展示的核心能力：**

1. **Spark 大数据处理** — 分布式特征管线，Parquet 输出，工程化数据流（命中 JD "掌握 Spark"）
2. **CNN 在音频频谱上的应用** — 输入从 RGB 图像变为梅尔频谱，方法不变（命中 JD "音频处理"加分项）
3. **完整实验管线** — MLflow 追踪、早停、学习率调度、分层验证（展示工程成熟度）
4. **规模化意识** — Demo 用 1000 条，架构支持百万条（面试官关心的工程思维）

**与水果 CNN 项目的关系：**
- 水果 CNN 验证了基础的 CNN + 图像分类能力
- CnnMusic 将相同的 CNN 范式迁移到音频领域
- 核心改进：Spark 管线 + MLflow + 模块化 + 规模意识

## 📝 License

MIT
