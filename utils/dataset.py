"""
PyTorch Dataset - 从 Spark 输出的 Parquet 文件加载梅尔频谱图数据

支持两种数据源:
  1. Parquet (Spark 输出) - 主流程，规模化友好
  2. 原始音频目录 (在线提取) - 应急/小规模实验

对比水果项目 FruitDataset 的改进:
  - 支持 train/val/test 分层划分
  - 从 Parquet 加载而非 JSON labels
  - 内置音频增强选项
  - 按 genre 分层采样
"""

import os
import json
import numpy as np
import torch
from torch.utils.data import Dataset
from pathlib import Path
from sklearn.model_selection import train_test_split

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    FEATURE_DIR, RAW_AUDIO_DIR, GENRES,
    SPEC_HEIGHT, SPEC_WIDTH, RANDOM_SEED,
    TRAIN_RATIO, VAL_RATIO, TEST_RATIO,
)


class MelSpectrogramDataset(Dataset):
    """从 Parquet 文件加载预处理的梅尔频谱图"""

    def __init__(
        self,
        data_dir: str = None,
        split: str = "train",        # train / val / test
        transform=None,
        use_augmentation: bool = False,
    ):
        """
        Args:
            data_dir: Parquet 文件目录 (Spark 输出)
            split: 数据集划分
            transform: torchvision 风格的 transform
            use_augmentation: 是否在 Dataset 层做增强
        """
        self.data_dir = data_dir or FEATURE_DIR
        self.split = split
        self.transform = transform
        self.use_augmentation = use_augmentation and (split == "train")

        # 加载数据
        self.samples, self.labels = self._load_data()
        print(f"[INFO] {split} set: {len(self.samples)} samples")

    def _load_data(self):
        """从 Parquet 加载数据并划分"""
        import pandas as pd

        parquet_path = os.path.join(self.data_dir, "gtzan_features.parquet")

        if not os.path.exists(parquet_path):
            raise FileNotFoundError(
                f"Features not found at {parquet_path}.\n"
                f"Please run Spark feature extraction first:\n"
                f"  python spark/feature_extraction.py"
            )

        # 读取 Parquet
        df = pd.read_parquet(parquet_path)

        # 按 genre 分层划分
        from sklearn.model_selection import train_test_split

        indices = np.arange(len(df))
        labels = df["label"].values

        # train + (val+test)
        train_idx, temp_idx = train_test_split(
            indices, test_size=(VAL_RATIO + TEST_RATIO),
            stratify=labels, random_state=RANDOM_SEED,
        )
        # val + test
        temp_labels = labels[temp_idx]
        val_idx_rel, test_idx_rel = train_test_split(
            np.arange(len(temp_idx)), test_size=TEST_RATIO / (VAL_RATIO + TEST_RATIO),
            stratify=temp_labels, random_state=RANDOM_SEED,
        )

        val_idx = temp_idx[val_idx_rel]
        test_idx = temp_idx[test_idx_rel]

        if self.split == "train":
            sel_idx = train_idx
        elif self.split == "val":
            sel_idx = val_idx
        elif self.split == "test":
            sel_idx = test_idx
        else:
            raise ValueError(f"Unknown split: {self.split}")

        # 提取选中的样本
        samples = []
        for i in sel_idx:
            row = df.iloc[i]
            mel_spec_flat = np.array(row["mel_spectrogram"], dtype=np.float32)
            mel_spec = mel_spec_flat.reshape(SPEC_HEIGHT, SPEC_WIDTH)
            samples.append(mel_spec)

        sample_labels = labels[sel_idx].tolist()
        return samples, sample_labels

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        mel_spec = self.samples[index]          # (128, 128)
        label = self.labels[index]

        # 添加 channel 维度: (1, H, W)
        mel_spec = np.expand_dims(mel_spec, axis=0)

        # 转 tensor
        mel_spec = torch.from_numpy(mel_spec)
        label = torch.tensor(label, dtype=torch.long)

        if self.transform:
            mel_spec = self.transform(mel_spec)

        return mel_spec, label


class OnlineMelDataset(Dataset):
    """
    在线提取梅尔频谱图（不依赖 Spark，适合快速实验）

    直接从原始音频目录加载，每次 __getitem__ 实时提取频谱。
    比 Parquet 慢，但不需要 Spark 步骤。
    """

    def __init__(
        self,
        audio_dir: str = None,
        split: str = "train",
        split_ratios: tuple = (TRAIN_RATIO, VAL_RATIO, TEST_RATIO),
        cache_spectrograms: bool = True,
    ):
        self.audio_dir = audio_dir or RAW_AUDIO_DIR
        self.split = split
        self.split_ratios = split_ratios
        self.cache_spectrograms = cache_spectrograms
        self._cache = {}

        # 扫描所有音频文件
        self.records = []
        audio_path = Path(self.audio_dir)
        for genre_dir in audio_path.iterdir():
            if not genre_dir.is_dir():
                continue
            genre = genre_dir.name.lower()
            if genre not in GENRES:
                continue
            label = GENRES.index(genre)
            for f in sorted(genre_dir.glob("*.wav")):
                if f.name.startswith("._"):
                    continue
                self.records.append((str(f), label))
            for f in sorted(genre_dir.glob("*.mp3")):
                if f.name.startswith("._"):
                    continue
                self.records.append((str(f), label))

        # 分层划分
        all_labels = [r[1] for r in self.records]
        indices = np.arange(len(self.records))

        train_idx, temp_idx = train_test_split(
            indices, test_size=(VAL_RATIO + TEST_RATIO),
            stratify=all_labels, random_state=RANDOM_SEED,
        )
        temp_labels_2 = [all_labels[i] for i in temp_idx]
        val_ratio_of_temp = TEST_RATIO / (VAL_RATIO + TEST_RATIO)
        val_idx_rel, test_idx_rel = train_test_split(
            np.arange(len(temp_idx)), test_size=val_ratio_of_temp,
            stratify=temp_labels_2, random_state=RANDOM_SEED,
        )

        split_map = {"train": train_idx, "val": temp_idx[val_idx_rel], "test": temp_idx[test_idx_rel]}
        self._indices = split_map[split]
        print(f"[INFO] OnlineMelDataset ({split}): {len(self._indices)} samples from {self.audio_dir}")

    def _extract_spec(self, audio_path: str) -> np.ndarray:
        """提取单条音频的梅尔频谱图"""
        from utils.audio_utils import extract_mel_spectrogram
        return extract_mel_spectrogram(audio_path)

    def __len__(self):
        return len(self._indices)

    def __getitem__(self, index):
        real_idx = self._indices[index]
        audio_path, label = self.records[real_idx]

        # 缓存检查
        if self.cache_spectrograms and real_idx in self._cache:
            mel_spec = self._cache[real_idx]
        else:
            mel_spec = self._extract_spec(audio_path)
            if self.cache_spectrograms:
                self._cache[real_idx] = mel_spec

        mel_spec = torch.from_numpy(mel_spec)
        label = torch.tensor(label, dtype=torch.long)
        return mel_spec, label


# ── 工厂函数 ────────────────────────────────────────

def create_dataloaders(source: str = "parquet", batch_size: int = 32):
    """
    创建 train/val/test DataLoader

    Args:
        source: "parquet" (Spark预处理) 或 "online" (实时提取)
        batch_size: 批次大小
    Returns:
        (train_loader, val_loader, test_loader), genre_names
    """
    from torch.utils.data import DataLoader

    DatasetClass = MelSpectrogramDataset if source == "parquet" else OnlineMelDataset

    train_ds = DatasetClass(split="train")
    val_ds = DatasetClass(split="val")
    test_ds = DatasetClass(split="test")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    return train_loader, val_loader, test_loader, GENRES


if __name__ == "__main__":
    print("Testing OnlineMelDataset...")
    ds = OnlineMelDataset(split="train")
    if len(ds) > 0:
        x, y = ds[0]
        print(f"Sample shape: {x.shape}, Label: {y}")
    else:
        print("No data found - please download GTZAN dataset first.")
