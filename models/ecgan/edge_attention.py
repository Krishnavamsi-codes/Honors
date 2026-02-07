import torch
import torch.nn as nn
import torch.nn.functional as F


class EdgeAttention(nn.Module):
    """
    Attention-Guided Edge Transfer Module

    For each scale k:
        F_i^k <- F_i^k + (edge_k * F_i^k)

    Inputs:
        img_feats  : list of image features [Fi1, Fi2, Fi3, Fi4]
        edge_feats : list of edge features  [E1,  E2,  E3,  E4]

    Shapes:
        Fi_k : (B, Ck, Hk, Wk)
        E_k  : (B, 1,  Hk, Wk)

    Outputs:
        modulated image features [Fi1', Fi2', Fi3', Fi4']
    """

    def __init__(self):
        super().__init__()

    def forward(self, img_feats, edge_feats):
        assert len(img_feats) == len(edge_feats), \
            "Number of image features and edge features must match"

        modulated_feats = []

        for Fi, Ek in zip(img_feats, edge_feats):
            # Ensure edge map matches spatial size
            if Ek.shape[2:] != Fi.shape[2:]:
                Ek = F.interpolate(
                    Ek,
                    size=Fi.shape[2:],
                    mode="bilinear",
                    align_corners=False
                )

            # Broadcast edge map across channels
            if Ek.shape[1] == 1 and Fi.shape[1] > 1:
                Ek = Ek.repeat(1, Fi.shape[1], 1, 1)

            # Attention-guided modulation (× and +)
            Fi_att = Fi + Fi * Ek
            modulated_feats.append(Fi_att)

        return modulated_feats
