import torch
import torch.nn as nn
import torch.nn.functional as F


class EdgeGenerator(nn.Module):
    """
    Edge Generator G_e

    Input:
        feats = [F1, F2, F3, F4]
        where:
            F1: (B, C,   H,   W)
            F2: (B, 2C, H/2, W/2)
            F3: (B, 4C, H/4, W/4)
            F4: (B, 8C, H/8, W/8)

    Output:
        edge_pred: predicted edge map (B, 1, H, W)
        edge_feats: [E1, E2, E3, E4] (multi-scale edge features)
    """

    def __init__(self, base_nc=64):
        super().__init__()

        # Edge heads for each scale
        self.edge_head1 = nn.Conv2d(base_nc,     1, kernel_size=3, padding=1)
        self.edge_head2 = nn.Conv2d(base_nc * 2, 1, kernel_size=3, padding=1)
        self.edge_head3 = nn.Conv2d(base_nc * 4, 1, kernel_size=3, padding=1)
        self.edge_head4 = nn.Conv2d(base_nc * 8, 1, kernel_size=3, padding=1)

    def forward(self, feats):
        """
        feats: list of encoder features [F1, F2, F3, F4]
        """
        F1, F2, F3, F4 = feats

        # Predict edge features at each scale
        E1 = torch.sigmoid(self.edge_head1(F1))  # (B, 1, H, W)
        E2 = torch.sigmoid(self.edge_head2(F2))  # (B, 1, H/2, W/2)
        E3 = torch.sigmoid(self.edge_head3(F3))  # (B, 1, H/4, W/4)
        E4 = torch.sigmoid(self.edge_head4(F4))  # (B, 1, H/8, W/8)

        # Use the deepest edge map as final prediction
        # and upsample it to full resolution for supervision
        edge_pred = F.interpolate(
            E4,
            size=E1.shape[2:],
            mode="bilinear",
            align_corners=False
        )

        edge_feats = [E1, E2, E3, E4]

        return edge_pred, edge_feats
