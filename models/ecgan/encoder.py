import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.InstanceNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.InstanceNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UNetStyleEncoder(nn.Module):
    """
    U-Net STYLE ENCODER (encoder only, no decoder)
    Input:  S ∈ R^{N×H×W}  (one-hot semantic map)
    Output: multi-scale features [F1, F2, F3, F4]
    """
    def __init__(self, in_nc, base_nc=64):
        super().__init__()

        self.enc1 = ConvBlock(in_nc, base_nc)        # F1
        self.enc2 = ConvBlock(base_nc, base_nc*2)    # F2
        self.enc3 = ConvBlock(base_nc*2, base_nc*4)  # F3
        self.enc4 = ConvBlock(base_nc*4, base_nc*8)  # F4

        self.down = nn.MaxPool2d(2)

    def forward(self, x):
        F1 = self.enc1(x)           # (B, C, H, W)
        F2 = self.enc2(self.down(F1))  # (B, 2C, H/2, W/2)
        F3 = self.enc3(self.down(F2))  # (B, 4C, H/4, W/4)
        F4 = self.enc4(self.down(F3))  # (B, 8C, H/8, W/8)

        return [F1, F2, F3, F4]
