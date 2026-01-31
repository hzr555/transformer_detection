import torch
from torch import nn
from torch.nn import functional as F, MultiheadAttention, Module
import numpy as np

from mvtec import MVTecDataset

class SelfAttention(nn.Module):
    def __init__(self, embed_size):
        super(SelfAttention, self).__init__()
        self.embed_size = embed_size

        self.query_linear = nn.Linear(embed_size, embed_size, bias=False)
        self.key_linear = nn.Linear(embed_size, embed_size, bias=False)
        self.value_linear = nn.Linear(embed_size, embed_size, bias=False)

    def forward(self, x, mask=None):
        q = self.query_linear(x)
        k = self.key_linear(x)
        v = self.value_linear(x)

        x = q @ k.transpose(-2, -1) / (self.embed_size ** 0.5)

        if mask is not None:
            x = x.masked_fill(mask == 0, -1e9)

        x = F.softmax(x, dim=-1)

        x = torch.matmul(x, v)

        return x

class MultiHeadAttention(nn.Module):
    def __init__(self, embed_size, num_heads, dropout=0.1):
        super(MultiHeadAttention, self).__init__()
        assert embed_size % num_heads == 0

        self.embed_size = embed_size
        self.num_heads = num_heads
        self.head_size = embed_size // num_heads

        self.qkv_linear = nn.Linear(embed_size, embed_size*3, bias=False)

        self.output_linear = nn.Linear(embed_size, embed_size, bias=False)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        B, N, C = x.shape

        qkv = self.qkv_linear(x).reshape(B, N, 3, self.num_heads, self.head_size).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        scores = torch.matmul(q, k.transpose(-2, -1)) / (self.head_size ** 0.5)

        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)

        weights = F.softmax(scores, dim=-1)
        weights = self.dropout(weights)

        output = torch.matmul(weights, v)

        output = output.transpose(1, 2).reshape(B, N, C)
        output = self.output_linear(output)
        output = self.dropout(output)

        return output

class MultiHeadAttention2(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)

        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, attn_mask=None):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        q = nn.functional.elu(q) + 1.
        k = nn.functional.elu(k) + 1.

        kv = torch.einsum('...sd,...se->...de', k, v)
        z = 1.0 / torch.einsum('...sd,...d->...s', q, k.sum(dim=-2))
        x = torch.einsum('...de,...sd,...s->...se', kv, q, z)
        x = x.transpose(1, 2).reshape(B, N, C)

        x = self.proj(x)
        x = self.proj_drop(x)
        return x, kv

class PatchEmbedding(nn.Module):
    def __init__(self, in_channels, patch_size, embed_size):
        super().__init__()
        self.patch_size = patch_size
        self.embed_size = embed_size

        self.projection = nn.Conv2d(
            in_channels,
            embed_size,
            kernel_size=patch_size,
            stride=patch_size
        )

    def forward(self, x):
        # x: (B, C, H, W)
        x = self.projection(x) # (B, embed_size, H/P, W/P)
        x = x.flatten(2)       # (B, embed_size, N)
        x = x.transpose(1, 2)  # (B, N, embed_size)
        return x


class PositionalEncoding2D(nn.Module):
    def __init__(self, embed_size, grid_size, dropout=0.1):
        super().__init__()
        self.embed_size = embed_size
        self.grid_size = grid_size
        self.dropout = nn.Dropout(dropout)

        # 1. 预计算位置编码
        pos_emb = self._generate_2d_sincos(embed_size, grid_size)

        # 2. 注册为 buffer (不参与梯度更新，但随模型移动到 GPU/CPU，并随模型保存)
        self.register_buffer('pos_emb', pos_emb)

    def _generate_2d_sincos(self, embed_size, grid_size):
        grid_y, grid_x = torch.meshgrid(
            torch.arange(grid_size),
            torch.arange(grid_size),
            indexing='ij'
        )
        grid_x = grid_x.reshape(-1)
        grid_y = grid_y.reshape(-1)

        dim_half = embed_size // 4
        # 使用 10000 作为底数
        omega = torch.arange(dim_half).float() / dim_half
        omega = 1. / (10000 ** omega)

        out_x = torch.einsum('n,d->nd', grid_x.float(), omega)
        out_y = torch.einsum('n,d->nd', grid_y.float(), omega)

        pos_emb = torch.cat(
            [torch.sin(out_x), torch.cos(out_x),
             torch.sin(out_y), torch.cos(out_y)],
            dim=1
        )
        # 形状: (1, grid_size*grid_size, embed_size)
        return pos_emb.unsqueeze(0)

    def forward(self, x):
        # x 形状: (B, N, C)
        # 使用 expand 而不是 repeat，更省显存
        x = x + self.pos_emb.expand(x.shape[0], -1, -1)
        return self.dropout(x)

class MLP(nn.Module):
    def __init__(self, embed_size, middle_size, out_size, dropout=0.1):
        super(MLP, self).__init__()
        middle_size = middle_size or (embed_size * 4)
        out_size = out_size or embed_size

        self.layers = nn.Sequential(
            nn.Linear(embed_size, middle_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(middle_size, out_size),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.layers(x)

class LinearMLP(nn.Module):
    def __init__(self, embed_size, middle_size=None, out_size=None, dropout=0.1):
        super(LinearMLP, self).__init__()
        middle_size = embed_size * 3 or middle_size
        out_size = embed_size or out_size

        self.layers = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(embed_size, middle_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(middle_size, out_size),
            nn.Dropout(dropout),
        )
    def forward(self, x):
        return self.layers(x)


class TransformerBlock(nn.Module):
    def __init__(self, embed_size=768, num_heads=8, dropout=0.1):
        super().__init__()
        self.num_heads = num_heads
        self.embed_size = embed_size
        self.dropout = dropout

        self.dropout_layer = nn.Dropout(dropout)

        self.mlp_layer = MLP(embed_size, embed_size * 3, embed_size, dropout)
        self.mha_layer = MultiHeadAttention(embed_size, num_heads, dropout=dropout)

        self.norm1 = nn.LayerNorm(embed_size)
        self.norm2 = nn.LayerNorm(embed_size)


    def forward(self, x):
        residual = x
        x = self.norm1(x)
        x = self.mha_layer(x)
        x = self.dropout_layer(x)
        x = x + residual

        residual = x
        x = self.norm2(x)
        x = self.mlp_layer(x)
        x = self.dropout_layer(x)
        x = x + residual

        return x


class VisionTransformer(nn.Module):
    def __init__(self, input_size=224, patch_size=16, num_heads=8, num_blocks=4, in_channels=3, dropout=0.1):
        super().__init__()
        self.input_shape = (in_channels , input_size, input_size)
        self.patch_size = patch_size
        self.num_heads = num_heads

        self.embed_size = patch_size * patch_size * in_channels
        self.num_patches = (self.input_shape[1] // patch_size) * (self.input_shape[2] // patch_size)

        self.dropout_layer = nn.Dropout(dropout)

        self.patch_layer = PatchEmbedding(in_channels=in_channels, patch_size=patch_size, embed_size=self.embed_size)
        # self.pos_encoder = PositionalEncoding2D(embed_size=embed_size, grid_size=grid_size, dropout=dropout)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, self.embed_size)) # 1, 196, 768

        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.embed_size))

        self.blocks = nn.ModuleList([
            TransformerBlock(embed_size=self.embed_size, num_heads=num_heads, dropout=dropout) for _ in range(num_blocks)
        ])

        self.norm = nn.LayerNorm(self.embed_size)

    def forward(self, x):
        x = self.patch_layer(x)
        # x = self.pos_encoder(x)

        # cls_token = self.cls_token.expand(x.shape[0], -1, -1)

        if self.pos_embed is not None:
            x = x + self.pos_embed

        for block in self.blocks:
            x = block(x)

        return self.norm(x)


if __name__ == "__main__":
    train_dataset = MVTecDataset("F:\mvtec_anomaly_detection", "bottle", image_size=224, mode="train")
    train_dataloader = torch.utils.data.DataLoader(train_dataset, batch_size=2)

    vit = VisionTransformer(embed_size=768, grid_size=14, patch_size=16, num_heads=8, dropout=0.1)

    for data in train_dataloader:
        image = data["image"]

        feature = vit(image)
        print(feature.shape)


''' 

    B  N  C
    2, 196, 768 
      
'''
