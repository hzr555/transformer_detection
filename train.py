
import os

os.environ["HF_HOME"] = r"E:\hf_cache"
os.environ["HUGGINGFACE_HUB_CACHE"] = r"E:\hf_cache"


from transformer import *
from mvtec import MVTecDataset
from utils import *

ClassName = [
    "bottle",
    "cable",
    "capsule",
    "carpet",
    "grid",
    "hazelnut",
    "leather",
    "metal_nut",
    "pill",
    "screw",
    "tile",
    "toothbrush",
    "transistor",
    "wood",
    "zipper",
]
if __name__ == "__main__":
    class_name = "bottle"

# for class_name in ClassName:
    train_dataset = MVTecDataset("F:\mvtec_anomaly_detection", class_name, image_size=224, mode="train")
    train_dataloader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=8,          # 能多大多大
        shuffle=True,
        num_workers=4,          # Windows 推荐 2~4
        pin_memory=True
    )
    test_dataset = MVTecDataset("F:\mvtec_anomaly_detection", class_name, image_size=224, mode="test")
    test_dataloader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=1,
        shuffle=False
    )

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    device_type = "cuda" if torch.cuda.is_available() else "cpu"


    embed_dim = 1024

    encoder = Encoder('resnet101.a2_in1k', (2, 3))
    bottleneck = LinearMLP(embed_dim, embed_dim*2, embed_dim, dropout=0.1)
    decoder = Decoder(embed_dim, embed_dim*3, embed_dim)

    model = ViTill(
        encoder=encoder, decoder=decoder, bottleneck=bottleneck, input_size=28,
        embed_dim=embed_dim, num_heads=8, num_blocks=4, dropout=0.1
    ).to(device)

    for name, m in model.named_modules():
        if "encoder" in name:
            continue
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.01, a=-0.03, b=0.03)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)


    epoches = 200
    optimizer = AdamW([{'params': model.parameters()}], betas=(0.9, 0.999), eps=1e-8)
    lr_scheduler = lr_scheduler.OneCycleLR(optimizer, max_lr=3e-3, total_steps=len(train_dataloader)*epoches,
                                           pct_start=0.05, anneal_strategy='cos')
    scaler = GradScaler(device=device)

    best_auc = 0.0

    for epoch in range(epoches):
        model.train()
        running_loss = 0.0

        for data in train_dataloader:
            image = data["image"].to(device)

            optimizer.zero_grad()

            # 1. 前向传播
            with autocast(device_type='cuda'):
                feature_real, feature_recon = model(image)
                loss_l1 = F.l1_loss(feature_recon, feature_real)
                loss_cos = cosine_feature_loss(feature_recon, feature_real)
                batch_loss = loss_l1 + 0.5 * loss_cos

            # 2. 反向传播 (缩放)
            scaler.scale(batch_loss).backward()

            # 3. 梯度裁剪 (unscale 必须在 clip 之前)
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            # 4. 优化器更新 (通过 scaler)
            scaler.step(optimizer)
            scaler.update()

            # 5. 学习率更新 (必须在 optimizer.step 之后！)
            lr_scheduler.step()

            running_loss += batch_loss.item()

        # 3. 评估阶段
        model.eval()  # 确保 evaluate 函数内部也会调用 model.eval()
        pixel_auc, image_auc = evaluate(model, test_dataloader, device)

        print(f"Epoch {epoch + 1}: "
              f"AvgLoss={running_loss / len(train_dataloader):.4f} "
              f"PixelAUC={pixel_auc:.4f} "
              f"ImageAUC={image_auc:.4f}")

        if image_auc > best_auc:
            best_auc = image_auc
            # 建议在文件名中加入类别或指标，方便管理
            torch.save(model.state_dict(), f"E:/ATryingTask/transformer/models/best_{class_name}_model.pth")
            print(">>> Saved Best Model!")
