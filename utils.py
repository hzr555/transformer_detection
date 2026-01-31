import torch
import numpy as np
from sklearn.metrics import roc_auc_score
from scipy.ndimage import gaussian_filter
from torch.nn import functional as F


@torch.no_grad()
def evaluate(model, dataloader, device):
    model.eval()

    pixel_preds = []
    pixel_gts = []
    image_preds = []
    image_gts = []

    for data in dataloader:
        img = data["image"].to(device)
        mask = data["mask"]  # 假设是 [B, 1, 224, 224]

        feat_real, feat_recon = model(img)

        # 1. 计算余弦距离作为异常分数 (更鲁棒)
        # 1 - cos_sim => 范围 [0, 2]
        a_map = 1 - F.cosine_similarity(feat_real, feat_recon, dim=1)  # [B, H, W]

        # 2. 插值回原图大小
        a_map = a_map.unsqueeze(1)  # [B, 1, H, W]
        a_map = F.interpolate(a_map, size=img.shape[-2:], mode="bilinear", align_corners=False)
        a_map = a_map.squeeze(1).cpu().numpy()

        for i in range(a_map.shape[0]):
            # 3. 高斯平滑
            amap_proc = gaussian_filter(a_map[i], sigma=4)

            pixel_preds.append(amap_proc.flatten())
            pixel_gts.append(mask[i].cpu().numpy().flatten())

            image_preds.append(amap_proc.max())
            # 修正 label 提取逻辑：如果 mask 中有任何非 0 点，则为异常(1)
            label = 1 if mask[i].sum() > 0 else 0
            image_gts.append(label)

    # 合并数据
    pixel_preds = np.concatenate(pixel_preds)
    pixel_gts = np.concatenate(pixel_gts)
    # 确保 gt 是二值的
    pixel_gts = (pixel_gts > 0.5).astype(np.int32)

    pixel_auc = roc_auc_score(pixel_gts, pixel_preds)
    image_auc = roc_auc_score(image_gts, image_preds)

    return pixel_auc, image_auc



def cosine_feature_loss(recon, real, eps=1e-8):
    # f: B,C,H,W
    recon = F.normalize(recon, dim=1, eps=eps)
    real = F.normalize(real, dim=1, eps=eps)
    cos = (recon * real).sum(dim=1)  # B,H,W
    loss = 1 - cos
    return loss.mean()

