import os

from pytorch_msssim import ssim
from torch.nn.init import trunc_normal_

os.environ["HF_HOME"] = r"E:\hf_cache"
os.environ["HUGGINGFACE_HUB_CACHE"] = r"E:\hf_cache"

import timm
from attention import *
from common import *
from torch.optim import lr_scheduler, AdamW
from torch.amp import autocast, GradScaler


class Encoder(nn.Module):
    def __init__(self, model_name, layers=(2, 3)):
        super(Encoder, self).__init__()
        self.encoder = timm.create_model(
            model_name, pretrained=True,
            features_only=True, out_indices=layers  # Stage2/3/4
        )
        for param in self.encoder.parameters():
            param.requires_grad = False

    def forward(self, x):
        x = self.encoder(x)
        return x

class Decoder(nn.Module):
    def __init__(self, in_channels, middle_channels=None, out_channels=None, dropout=0.1):
        super().__init__()
        middle_channels = (in_channels * 3) or middle_channels
        out_channels = in_channels or out_channels

        self.decoder = nn.Sequential(
            nn.Conv2d(in_channels, middle_channels, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(middle_channels, middle_channels, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(middle_channels, out_channels, 3, padding=1),
        )

    def forward(self, x):
        return self.decoder(x)


class FeatureFusion(nn.Module):
    def __init__(self, dim_l2=512, dim_l3=1024, out_dim=1024):
        """
        dim_l2: Layer 2 的通道数 (ResNet101 为 512)
        dim_l3: Layer 3 的通道数 (ResNet101 为 1024)
        out_dim: 融合后输出的通道数 (这也是你后面 Transformer 的 embed_dim)
        """
        super().__init__()

        # 1. 1x1 卷积，用于将拼接后的特征融合并降维
        # 输入通道 = 512 + 1024 = 1536
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(dim_l2 + dim_l3, out_dim, kernel_size=1, bias=False),
            nn.ReLU(inplace=True)
        )

    def forward(self, f2, f3):
        f3 = F.interpolate(f3, size=f2.shape[-2:], mode='bilinear', align_corners=True)

        # cat_feat shape: [B, 1536, 28, 28]
        cat_feat = torch.cat([f2, f3], dim=1)

        # out shape: [B, out_dim, 28, 28]
        out = self.fusion_conv(cat_feat)

        return out

class VitBlock(nn.Module):
    def __init__(self, feature_size=28, num_heads=8, num_blocks=4, embed_size=1024, dropout=0.1):
        super().__init__()
        self.num_heads = num_heads
        self.embed_size = embed_size
        self.num_patches = feature_size * feature_size

        # self.pos_encoder = PositionalEncoding2D(embed_size=embed_size, grid_size=grid_size, dropout=dropout)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, self.embed_size)) # 1, 784, 1024

        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.embed_size))

        self.blocks = nn.ModuleList([
            TransformerBlock(embed_size=self.embed_size, num_heads=num_heads, dropout=dropout) for _ in range(num_blocks)
        ])

        self.norm = nn.LayerNorm(self.embed_size)

    def forward(self, x):
        x = x.flatten(2).transpose(1, 2)
        # cls_token = self.cls_token.expand(x.shape[0], -1, -1)

        # x = self.pos_encoder(x)
        if self.pos_embed is not None:
            x = x + self.pos_embed

        for block in self.blocks:
            x = block(x)

        return self.norm(x) # B, 784, 1024


class ViTill(nn.Module):
    def __init__(
            self,
            encoder: Encoder,
            decoder: Decoder,
            bottleneck,
            input_size=28,
            embed_dim=1024,
            num_heads=8,
            num_blocks=1,  # 可以堆叠多个Transformer Block
            dropout=0.1
    ):
        super().__init__()
        self.encoder = encoder
        self.bottleneck = bottleneck
        self.decoder = decoder

        # self.preprocessing = Preprocessing(embed_dim, embed_dim)
        # self.aggregator = Aggregator(embed_dim)
        self.feature_fusion = FeatureFusion(out_dim=embed_dim)

        self.embed_dim = embed_dim

        self.vit = VitBlock(
            feature_size=input_size, num_heads=num_heads,
            num_blocks=num_blocks, embed_size=embed_dim, dropout=dropout
        )

    def forward(self, x):
        # f_l2: [B, 512, 28, 28]
        # f_l3: [B, 1024, 14, 14]
        f_l2_real, f_l3_real = self.encoder(x)

        feature_real = self.feature_fusion(f_l2_real, f_l3_real) # B, 1024, 28, 28
        B, C, H, W = feature_real.shape  # B, 1024, 28, 28

        x = self.vit(feature_real) # B，784, 1024

        x = self.bottleneck(x)

        x = x.transpose(1, 2).reshape(B, C, H, W) # B, 1024, 28, 28

        return feature_real, self.decoder(x)


if __name__ == "__main__":
    train_dataset = MVTecDataset("F:\mvtec_anomaly_detection", "bottle", image_size=224, mode="train")
    train_dataloader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=8,          # 能多大多大
        shuffle=True,
        num_workers=4,          # Windows 推荐 2~4
        pin_memory=True
    )

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


    embed_dim = 1024

    encoder = Encoder('resnet101.a2_in1k', (2, 3))
    bottleneck = LinearMLP(embed_dim, embed_dim//2, embed_dim, dropout=0.1)
    decoder = Decoder(embed_dim, embed_dim*3, embed_dim)

    model = ViTill(
        encoder=encoder, decoder=decoder, bottleneck=bottleneck, input_size=28,
        embed_dim=embed_dim, num_heads=8, num_blocks=4, dropout=0.1
    ).to(device)

    for m in model.modules():
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.01, a=-0.03, b=0.03)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)


    epoches = 200
    optimizer = AdamW([{'params': model.parameters()}], betas=(0.9, 0.999), eps=1e-8)
    lr_scheduler = lr_scheduler.OneCycleLR(optimizer, max_lr=3e-3, total_steps=len(train_dataloader)*epoches,
                                           pct_start=0.05, anneal_strategy='cos')
    scaler = GradScaler()

    for epoch in range(epoches):
        model.train()

        for data in train_dataloader:
            image = data["image"].to(device)

            optimizer.zero_grad()
            with autocast():
                feature_real, feature_recon = model(image)

                loss_l1 = F.l1_loss(feature_recon, feature_real)

                loss_ssim = 1 - ssim(feature_recon, feature_real, data_range=1.0, size_average=True)

                loss = loss_l1 + loss_ssim*0.5

                scaler.scale(loss).backward()

                # grad clip
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

                scaler.step(optimizer)
                scaler.update()

                # scheduler step per batch for OneCycleLR
                lr_scheduler.step()

        print(f"Epoch {epoch + 1}/{epoches}  loss={loss.item():.4f}")



