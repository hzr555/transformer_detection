import os
os.environ["HF_HOME"] = r"E:\hf_cache"
os.environ["HUGGINGFACE_HUB_CACHE"] = r"E:\hf_cache"

from torch.nn import functional as F
from common import *
from transformer import Encoder, Decoder, VisionTransformer
import torch

# encoder = Encoder('resnet101.a2_in1k', (2, 3))
# x = torch.randn(2, 3, 224, 224)
# features = encoder(x)
#
# for i, f in enumerate(features):
#     print(f.shape)

    # torch.Size([2, 512, 28, 28])
# torch.Size([2, 384, 14, 14])
# decoder_l2 = Decoder(512)
# decoder_l3 = Decoder(1024)
# checkpoint = torch.load("resnet101_multiscale.pth")
# decoder_l2.load_state_dict(checkpoint["decoder_l2"])


# f_l2 = torch.randn(2, 512, 28, 28)
# f_l3 = torch.randn(2, 1024, 14, 14)
# embed_dim = 1024
#
# f_l3 = F.interpolate(f_l3, size=(f_l2.shape[-2:]), mode='bilinear', align_corners=False)
# print(f_l3_real.shape)


# preprocessing = Preprocessing([embed_dim//2, embed_dim], embed_dim)
# aggregator = Aggregator(embed_dim)
#
# f = [f_l2, f_l3]
# f = preprocessing(f)
# f = aggregator(f)
# print(f.shape)

# vit = VisionTransformer(28, 4, 8, 4, 1024, )

f_l2 = torch.randn(2, 512, 28, 28)
f = f_l2.flatten(2).transpose(1, 2)
print(f.shape)
