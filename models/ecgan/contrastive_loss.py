import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------
# InfoNCE Loss (UNCHANGED)
# ---------------------------------------------------------

class InfoNCELoss(nn.Module):
    """
    Standard InfoNCE loss.
    """
    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, anchor, positive, negatives):
        """
        anchor   : (B, D)
        positive : (B, D)
        negatives: (B, K, D)
        """
        anchor = F.normalize(anchor, dim=1)
        positive = F.normalize(positive, dim=1)
        negatives = F.normalize(negatives, dim=2)

        pos_sim = torch.sum(anchor * positive, dim=1, keepdim=True)  # (B, 1)
        neg_sim = torch.bmm(negatives, anchor.unsqueeze(2)).squeeze(2)  # (B, K)

        logits = torch.cat([pos_sim, neg_sim], dim=1) / self.temperature
        labels = torch.zeros(anchor.size(0), dtype=torch.long, device=anchor.device)

        return F.cross_entropy(logits, labels)


# ---------------------------------------------------------
# Pixel-wise Contrastive Loss (UNCHANGED)
# ---------------------------------------------------------

class PixelContrastiveLoss(nn.Module):
    """
    Pixel-wise contrastive loss:
    - same semantic class → positive
    - different semantic class → negative
    """
    def __init__(self, temperature=0.07, max_samples=1024):
        super().__init__()
        self.temperature = temperature
        self.max_samples = max_samples
        self.infonce = InfoNCELoss(temperature)

    def forward(self, feat, label_map):
        """
        feat      : (B, C, H, W)
        label_map : (B, H, W)
        """
        B, C, H, W = feat.shape
        feat = feat.permute(0, 2, 3, 1).reshape(-1, C)
        labels = label_map.reshape(-1)

        if feat.size(0) > self.max_samples:
            idx = torch.randperm(feat.size(0), device=feat.device)[:self.max_samples]
            feat = feat[idx]
            labels = labels[idx]

        loss = 0.0
        count = 0

        for cls in labels.unique():
            cls_mask = labels == cls
            neg_mask = labels != cls

            if cls_mask.sum() < 2 or neg_mask.sum() < 1:
                continue

            anchor = feat[cls_mask]
            positive = anchor[torch.randperm(anchor.size(0))]
            negatives = feat[neg_mask].unsqueeze(0).repeat(anchor.size(0), 1, 1)

            loss += self.infonce(anchor, positive, negatives)
            count += 1

        return loss / max(count, 1)


# ---------------------------------------------------------
# Multi-scale Contrastive Loss (FIXED)
# ---------------------------------------------------------

class MultiScaleContrastiveLoss(nn.Module):
    """
    Apply pixel-wise contrastive loss at multiple scales.
    """
    def __init__(self, temperature=0.07, scale_weights=None):
        super().__init__()

        self.pixel_loss = PixelContrastiveLoss(temperature)
        self.scale_weights = scale_weights or [1.0, 0.7, 0.4, 0.1]

        # 🔴 ADDED: projection heads (paper-required)
        self.proj = nn.ModuleList([
            nn.Conv2d(64, 128, kernel_size=1),
            nn.Conv2d(128, 128, kernel_size=1),
            nn.Conv2d(256, 128, kernel_size=1),
            nn.Conv2d(512, 128, kernel_size=1),
        ])

    def forward(self, feats, label_map):
        """
        feats     : [F1, F2, F3, F4]
        label_map : (B, H, W)
        """
        total_loss = 0.0

        for i, (w, feat) in enumerate(zip(self.scale_weights, feats)):
            lbl = F.interpolate(
                label_map.unsqueeze(1).float(),
                size=feat.shape[2:],
                mode="nearest"
            ).squeeze(1).long()

            # 🔴 ADDED: project to shared embedding space
            proj_feat = self.proj[i](feat)

            total_loss += w * self.pixel_loss(proj_feat, lbl)

        return total_loss


# ---------------------------------------------------------
# Cross-scale Contrastive Loss (FIXED)
# ---------------------------------------------------------

class CrossScaleContrastiveLoss(nn.Module):
    """
    Enforces consistency across scales for the same semantic class.
    """
    def __init__(self, temperature=0.07):
        super().__init__()
        self.infonce = InfoNCELoss(temperature)

        # 🔴 ADDED: shared projection heads
        self.proj = nn.ModuleList([
            nn.Conv2d(64, 128, kernel_size=1),
            nn.Conv2d(128, 128, kernel_size=1),
            nn.Conv2d(256, 128, kernel_size=1),
            nn.Conv2d(512, 128, kernel_size=1),
        ])

    def forward(self, feats, label_map):
        """
        feats     : [F1, F2, F3, F4]
        label_map : (B, H, W)
        """
        loss = 0.0
        count = 0

        for i in range(len(feats) - 1):
            Fi, Fj = feats[i], feats[i + 1]

            # 🔴 ADDED: project both scales
            Fi = self.proj[i](Fi)
            Fj = self.proj[i + 1](Fj)

            lbl_i = F.interpolate(
                label_map.unsqueeze(1).float(),
                size=Fi.shape[2:],
                mode="nearest"
            ).squeeze(1).long()

            lbl_j = F.interpolate(
                label_map.unsqueeze(1).float(),
                size=Fj.shape[2:],
                mode="nearest"
            ).squeeze(1).long()

            for cls in lbl_i.unique():
                mask_i = lbl_i == cls
                mask_j = lbl_j == cls

                if mask_i.sum() < 1 or mask_j.sum() < 1:
                    continue

                zi = Fi.permute(0, 2, 3, 1)[mask_i].mean(dim=0, keepdim=True)
                zj = Fj.permute(0, 2, 3, 1)[mask_j].mean(dim=0, keepdim=True)

                # simple negatives (unchanged)
                neg = torch.randn_like(zj).unsqueeze(1)

                loss += self.infonce(zi, zj, neg)
                count += 1

        return loss / max(count, 1)
