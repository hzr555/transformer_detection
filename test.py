import matplotlib.pyplot as plt
import cv2
import torch
from pyexpat import features
from torch.nn import functional as F
from mvtec import MVTecDataset
from transformer import Encoder, Decoder, SWinTransformer

def get_anomaly_map(image, encoder, decoder_1, decoder_2, device, image_size=224):
    # model.eval()
    encoder.eval()
    decoder_1.eval()
    decoder_2.eval()

    with torch.no_grad():
        image = image.to(device)

        # 1. 提取特征并重建
        # features, recon_features = model(image)
        features = encoder(image)
        f1, f2 = features[0], features[1]
        b,c,h,w = f1.shape

        features_r1 = decoder_1(f1)
        features_r2 = decoder_2(f2)

        # 2. 计算余弦相似度损失作为异常分值
        # 特征形状为 [B, 384, 14, 14]
        def compute_anomaly_map(real, recon):
            real = F.normalize(real, dim=1)
            recon = F.normalize(recon, dim=1)
            cos_sim = (real * recon).sum(dim=1)  # [B, H, W]
            return 1-cos_sim
        # 异常分 = 1 - 相似度。分值越高，表示越“不像”正常特征

        anomaly_map_1 = compute_anomaly_map(f1, features_r1)
        anomaly_map_2 = compute_anomaly_map(f2, features_r2)

        anomaly_map_2 = F.interpolate(anomaly_map_2.unsqueeze(1), size=(h,w), mode="bilinear", align_corners=False)

        def norm_map(m):
            m = m - m.min()
            m = m / (m.max() + 1e-6)
            return m
        anomaly_map_1 = norm_map(anomaly_map_1)
        anomaly_map_2 = norm_map(anomaly_map_2)

        anomaly_map = 0.5*anomaly_map_1 + 0.5*anomaly_map_2

        anomaly_map = F.interpolate(anomaly_map, size=(image_size, image_size), mode='bilinear', align_corners=False)
        # print(anomaly_map.shape)

        return anomaly_map.squeeze().cpu().numpy(), anomaly_map_1.squeeze().cpu().numpy(), anomaly_map_2.squeeze().cpu().numpy()


def visualize(image_tensor, anomaly_map):
    # 将 tensor 转回 numpy 图像格式
    img = image_tensor.squeeze().permute(1, 2, 0).cpu().numpy()
    img = (img - img.min()) / (img.max() - img.min())  # 归一化便于显示

    # 异常图平滑处理
    anomaly_map = cv2.GaussianBlur(anomaly_map, (7, 7), 0)

    plt.figure(figsize=(12, 4))

    plt.subplot(1, 3, 1)
    plt.title("Original Image")
    plt.imshow(img)

    plt.subplot(1, 3, 2)
    plt.title("Anomaly Heatmap")
    plt.imshow(anomaly_map, cmap='jet')  # 用 jet 颜色映射

    plt.subplot(1, 3, 3)
    plt.title("Overlay")
    plt.imshow(img)
    plt.imshow(anomaly_map, cmap='jet', alpha=0.5)  # 叠加显示

    plt.show()


if __name__ == "__main__":
    import os
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


    # 1. 加载测试集
    test_dataset = MVTecDataset("F:\mvtec_anomaly_detection", "bottle", image_size=224, mode="test")
    test_dataloader = torch.utils.data.DataLoader(test_dataset, batch_size=1, shuffle=True, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # model = SWinTransformer()
    # model.to(device)
    # checkpoint = torch.load("decoder_stage3.pth")
    # model.decoder.load_state_dict(checkpoint["decoder"])

    encoder = Encoder('resnet101.a2_in1k', (2, 3))
    decoder_l2 = Decoder(512)
    decoder_l3 = Decoder(1024)
    decoder_l2.load_state_dict(torch.load("resnet101_multiscale.pth")["decoder_l2"])
    decoder_l3.load_state_dict(torch.load("resnet101_multiscale.pth")["decoder_l3"])

    encoder.to(device)
    decoder_l2.to(device)
    decoder_l3.to(device)

    # 2. 推理
    for data in test_dataloader:
        image = data["image"].to(device)
        mask = data["mask"].to(device) # 如果你的数据集里有 ground truth 的话

        a_map, a_map_1, a_map_2 = get_anomaly_map(image, encoder, decoder_l2, decoder_l3, device)
        visualize(image, a_map)