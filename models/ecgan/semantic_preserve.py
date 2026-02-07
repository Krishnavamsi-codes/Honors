import torch
import torch.nn as nn
import torch.nn.functional as F


class SemanticPreserveModule(nn.Module):
    """
    Semantic Preserving Module (SPM) — PAPER FAITHFUL

    Implements Fig. X in ECGAN paper:
    - Concatenation: [F, S, I, E]
    - Conv projection to F_c
    - Class-wise average pooling
    - Channel attention (gamma, gamma')
    - Residual reweighting
    """

    def __init__(self, feat_nc, sem_nc):
        super().__init__()

        # Input channels: F + S + I + E
        # F : feat_nc
        # S : sem_nc
        # I : 3
        # E : 1
        in_nc = feat_nc + sem_nc + 3 + 1

        # Conv to get F_c (as in paper)
        self.proj = nn.Conv2d(in_nc, sem_nc, kernel_size=3, padding=1)

        # Channel-wise attention (gamma, gamma')
        self.fc1 = nn.Linear(sem_nc, sem_nc)
        self.fc2 = nn.Linear(sem_nc, sem_nc)

    def forward(self, feat, semantic_map, image, edge):
        """
        feat         : (B, C, H, W)
        semantic_map : (B, N, H, W)
        image        : (B, 3, H, W)
        edge         : (B, 1, H, W)
        """

        # 1. Concatenate exactly as paper
        x = torch.cat([feat, semantic_map, image, edge], dim=1)

        # 2. Project to class-aligned feature F_c
        F_c = self.proj(x)  # (B, N, H, W)

        B, N, H, W = F_c.shape
        F_out = F_c.clone()

        # 3. Class-wise pooling + channel attention
        label_map = semantic_map.argmax(dim=1)  # (B, H, W)

        for b in range(B):
            for cls in torch.unique(label_map[b]):
                mask = (label_map[b] == cls)
                if mask.sum() == 0:
                    continue

                # Average pooling → N×1×1
                class_feat = F_c[b, :, mask].mean(dim=1)  # (N,)

                # Gamma, gamma'
                gamma = torch.sigmoid(self.fc2(F.relu(self.fc1(class_feat))))

                # Reweight + residual
                F_out[b, :, mask] = (
                    F_c[b, :, mask] +
                    gamma.view(N, 1) * F_c[b, :, mask]
                )

        return F_out
