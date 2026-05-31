"""
CNN 音频频谱分类模型

输入: 梅尔频谱图 (batch, 1, 128, 128)
输出: 10类音乐流派 logits

架构设计:
  - 4层卷积 + BatchNorm + ReLU + MaxPool
  - 自适应平均池化 → 全连接 → Dropout → 分类头
  - 参数量 ~1.1M，适合中小规模数据集

对比水果CNN的改进:
  - BatchNorm 加速收敛
  - Dropout 防过拟合
  - 自适应池化适配不同输入尺寸
  - 参数量可控，可部署到移动端
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MelSpectrogramCNN(nn.Module):
    """基于梅尔频谱图的CNN分类器"""

    def __init__(self, num_classes: int = 10, dropout: float = 0.3):
        super().__init__()

        # ── 卷积特征提取 ──────────────────────────────
        self.conv_block1 = self._conv_block(1, 16, kernel_size=3, pool_size=2)
        self.conv_block2 = self._conv_block(16, 32, kernel_size=3, pool_size=2)
        self.conv_block3 = self._conv_block(32, 64, kernel_size=3, pool_size=2)
        self.conv_block4 = self._conv_block(64, 128, kernel_size=3, pool_size=2)

        # 自适应池化 → 固定尺寸特征向量
        self.adaptive_pool = nn.AdaptiveAvgPool2d((4, 4))

        # ── 分类头 ────────────────────────────────────
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(128, num_classes),
        )

        self._init_weights()

    @staticmethod
    def _conv_block(in_c: int, out_c: int, kernel_size: int, pool_size: int) -> nn.Sequential:
        """Conv2d → BatchNorm → ReLU → MaxPool 标准块"""
        return nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size, padding=1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(pool_size),
        )

    def _init_weights(self):
        """Kaiming 初始化"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    @property
    def embedding_dim(self) -> int:
        return 128

    def extract_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """
        提取音频内容嵌入向量（用于召回/相似检索）。

        在分类头的最后一层之前截断，返回 128 维音频指纹。

        Args:
            x: (batch, 1, height, width) 梅尔频谱图张量
        Returns:
            embedding: (batch, 128) 音频内容嵌入向量
        """
        x = self.conv_block1(x)     # (B, 16, H/2, W/2)
        x = self.conv_block2(x)     # (B, 32, H/4, W/4)
        x = self.conv_block3(x)     # (B, 64, H/8, W/8)
        x = self.conv_block4(x)     # (B, 128, H/16, W/16)
        x = self.adaptive_pool(x)   # (B, 128, 4, 4)
        # 执行分类头除最后一层外的所有层
        for layer in list(self.classifier.children())[:-1]:
            x = layer(x)
        return x                     # (B, 128)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, 1, height, width) 梅尔频谱图张量
        Returns:
            logits: (batch, num_classes)
        """
        x = self.extract_embedding(x)
        return self.classifier[-1](x)   # 最后一层 Linear(128, num_classes)


class LightweightMelCNN(nn.Module):
    """轻量版 CNN，适合移动端部署或快速实验
    参数量 ~200K，仅为标准版的 1/5
    """

    def __init__(self, num_classes: int = 10, dropout: float = 0.3):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 8, 3, padding=1), nn.BatchNorm2d(8), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                                           # 64×64

            nn.Conv2d(8, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                                           # 32×32

            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                                           # 16×16

            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),                              # 4×4
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    @property
    def embedding_dim(self) -> int:
        return 128

    def extract_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """
        提取音频内容嵌入向量（用于召回/相似检索）。
        返回 128 维音频指纹。
        """
        x = self.features(x)
        for layer in list(self.classifier.children())[:-1]:
            x = layer(x)
        return x                     # (B, 128)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier[-1](self.extract_embedding(x))


def get_model(model_name: str = "standard", **kwargs) -> nn.Module:
    """工厂函数：按名称获取模型"""
    registry = {
        "standard": MelSpectrogramCNN,
        "lightweight": LightweightMelCNN,
    }
    if model_name not in registry:
        raise ValueError(f"Unknown model: {model_name}. Choose from {list(registry.keys())}")
    return registry[model_name](**kwargs)


if __name__ == "__main__":
    # 快速验证模型结构
    model = MelSpectrogramCNN(num_classes=10, dropout=0.3)
    x = torch.randn(4, 1, 128, 128)
    y = model(x)
    print(f"Input:  {x.shape}")
    print(f"Output: {y.shape}")
    print(f"Params: {sum(p.numel() for p in model.parameters()):,}")

    lite = LightweightMelCNN(num_classes=10)
    y_lite = lite(x)
    print(f"\nLightweight:")
    print(f"Output: {y_lite.shape}")
    print(f"Params: {sum(p.numel() for p in lite.parameters()):,}")
