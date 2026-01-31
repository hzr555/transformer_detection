from torch import nn
import timm

class SWinTransformer(nn.Module):
    def __init__(self):
        super(SWinTransformer, self).__init__()
        self.encoder = timm.create_model(
            'swin_tiny_patch4_window7_224', pretrained=True,
            features_only=True, out_indices=(2, )  # Stage2/3/4
        )

        for param in self.encoder.parameters():
            param.requires_grad = False

        self.decoder = nn.Sequential(
            nn.Conv2d(384, 384, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(384, 384, kernel_size=3, padding=1),
        )

    def forward(self, x):
        x = self.encoder(x)[0]

        last_feature = x.permute(0, 3, 1, 2).contiguous()

        x = self.decoder(last_feature)

        return last_feature, x