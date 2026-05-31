"""
音频处理工具函数

- 在线提取梅尔频谱图（用于推理，不依赖 Spark）
- 频谱图可视化
- 音频数据增强（训练时使用）
"""

import numpy as np
import warnings

warnings.filterwarnings("ignore")


def extract_mel_spectrogram(
    audio_path: str,
    sr: int = 22050,
    n_mels: int = 128,
    n_fft: int = 2048,
    hop_length: int = 512,
    spec_width: int = 128,
    duration: float = 30.0,
) -> np.ndarray:
    """
    在线提取单条音频的梅尔频谱图（用于推理）

    Args:
        audio_path: 音频文件路径
        sr, n_mels, n_fft, hop_length: 频谱参数
        spec_width: 输出频谱宽度
        duration: 音频截取时长 (秒)

    Returns:
        mel_spec: shape (1, n_mels, spec_width), float32
    """
    import librosa
    import soundfile as sf

    # 使用 soundfile 加载音频 (Windows 上 audioread 可能缺少 ffmpeg)
    y, _sr = sf.read(audio_path)
    if _sr != sr:
        import librosa as _librosa
        y = _librosa.resample(y, orig_sr=_sr, target_sr=sr)

    # 补齐/截断
    target_len = int(sr * duration)
    if len(y) < target_len:
        y = np.pad(y, (0, target_len - len(y)))
    else:
        y = y[:target_len]

    # 梅尔频谱
    mel_spec = librosa.feature.melspectrogram(
        y=y, sr=sr, n_mels=n_mels, n_fft=n_fft, hop_length=hop_length
    )
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)

    # 裁剪/填充到固定宽度
    if mel_spec_db.shape[1] > spec_width:
        start = (mel_spec_db.shape[1] - spec_width) // 2
        mel_spec_db = mel_spec_db[:, start:start + spec_width]
    elif mel_spec_db.shape[1] < spec_width:
        pad_width = spec_width - mel_spec_db.shape[1]
        mel_spec_db = np.pad(mel_spec_db, ((0, 0), (0, pad_width)), mode="constant")

    # 归一化
    mel_spec_db = (mel_spec_db - mel_spec_db.min()) / (mel_spec_db.max() - mel_spec_db.min() + 1e-8)

    return mel_spec_db[np.newaxis, ...].astype(np.float32)


def plot_spectrogram(
    mel_spec: np.ndarray,
    title: str = "Mel Spectrogram",
    save_path: str = None,
):
    """
    可视化梅尔频谱图

    Args:
        mel_spec: (n_mels, width) 或 (1, n_mels, width)
        title: 图标题
        save_path: 保存路径，不提供则显示
    """
    import matplotlib.pyplot as plt

    if mel_spec.ndim == 3:
        mel_spec = mel_spec.squeeze(0)

    fig, ax = plt.subplots(figsize=(10, 4))
    im = ax.imshow(mel_spec, origin="lower", aspect="auto", cmap="magma")
    ax.set_xlabel("Time Frame")
    ax.set_ylabel("Mel Frequency Band")
    ax.set_title(title)
    plt.colorbar(im, ax=ax, label="dB")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[INFO] Spectrogram saved to {save_path}")
    else:
        plt.show()


def audio_augment(y: np.ndarray, sr: int) -> np.ndarray:
    """
    训练时音频数据增强

    策略:
      - 时间拉伸 (小幅变速)
      - 音高偏移 (小幅变调，模拟不同音色)
      - 仅在训练时随机应用

    Args:
        y: 音频信号
        sr: 采样率
    Returns:
        augmented: 增强后的信号
    """
    import random

    # 时间拉伸 (0.8x ~ 1.2x)
    if random.random() < 0.5:
        rate = random.uniform(0.8, 1.2)
        y = _time_stretch(y, rate)

    # 音高偏移 (-2 ~ +2 半音)
    if random.random() < 0.3:
        import librosa
        n_steps = random.randint(-2, 2)
        y = librosa.effects.pitch_shift(y, sr=sr, n_steps=n_steps)

    return y


def _time_stretch(y: np.ndarray, rate: float) -> np.ndarray:
    """时间拉伸（保持音高不变）"""
    import librosa
    return librosa.effects.time_stretch(y, rate=rate)
