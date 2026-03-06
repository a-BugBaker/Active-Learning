

import cv2
import torch
import torch.nn as nn
from einops import rearrange
import torchvision.transforms as transforms
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

class PatchEmbedding(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_channels=3, embed_dim=768):
        super().__init__()
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.num_patches = (img_size // patch_size) ** 2

    def forward(self, x):
        x = self.proj(x)
        x = rearrange(x, 'b c h w -> b (h w) c')
        return x


class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_dim, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, dim),
            nn.Dropout(dropout))

    def forward(self, x):
        x1 = self.norm1(x)
        x = x + self.attn(x1, x1, x1)[0]
        x2 = self.norm2(x)
        x = x + self.mlp(x2)

        return x


class ViT(nn.Module):
    def __init__(self, image_size=224, patch_size=16, in_channels=3, embed_dim=768, depth=12, num_heads=12, mlp_dim=3072, num_classes=1000):
        super().__init__()
        self.patch_embed = PatchEmbedding(image_size, patch_size, in_channels, embed_dim)
        num_patches = self.patch_embed.num_patches

        # 初始化CLS标记和位置编码
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches + 1, embed_dim))

        # Transformer编码器堆叠
        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, mlp_dim)
            for _ in range(depth)])

        # 分类头
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        # 图像分块
        x = self.patch_embed(x)

        # 添加CLS标记和位置编码
        cls_tokens = self.cls_token.expand(x.shape[0], -1, -1)   # 拓展第一维到batch
        x = torch.cat((cls_tokens, x), dim=1)
        x += self.pos_embed

        # 通过Transformer编码器
        for blk in self.blocks:
            x = blk(x)

        # 分类输出
        x = self.norm(x)[:, 0]
        x = F.log_softmax(x, dim=1)
        return x


# 超参数设置
config = {
    "batch_size": 256,
    "num_epochs": 100,
    "lr": 3e-4,
    "weight_decay": 0.3,
    "warmup_epochs": 10,
    "num_workers": 4,
    "device": "cuda" if torch.cuda.is_available() else "cpu"
}
