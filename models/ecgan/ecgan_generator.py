import torch
import torch.nn as nn
import torch.nn.functional as F

from models.ecgan.encoder import UNetStyleEncoder
from models.ecgan.edge_generator import EdgeGenerator
from models.ecgan.edge_attention import EdgeAttention
from models.ecgan.semantic_preserve import SemanticPreserveModule


class ECGANGenerator(nn.Module):
    """
    ECGAN Generator — PAPER FAITHFUL

    Flow:
        S → Encoder
          → Edge Generator
          → Edge Attention
          → Semantic Preserving Module
          → Conv → Conv → Image
    """

    def __init__(self, opt):
        super().__init__()
        self.opt = opt

        # 1. Encoder E
        self.encoder = UNetStyleEncoder(
            in_nc=opt.semantic_nc,
            base_nc=opt.ngf
        )

        # 2. Edge Generator G_e
        self.edge_generator = EdgeGenerator(base_nc=opt.ngf)

        # 3. Attention-Guided Edge Transfer
        self.edge_attention = EdgeAttention()

        # 4. Semantic Preserving Module (paper-faithful)
        self.spm = SemanticPreserveModule(
            feat_nc=opt.ngf,
            sem_nc=opt.semantic_nc
        )

        # 5. Final image decoder (paper: Conv → Conv)
        self.conv1 = nn.Conv2d(opt.semantic_nc, 64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(64, 3, kernel_size=3, padding=1)

    def forward(self, semantic_map, real_image=None):
        """
        semantic_map : (B, N, H, W)
        real_image  : (B, 3, H, W)  (needed for SPM, paper-faithful)
        """

        # --- Encode semantic map ---
        enc_feats = self.encoder(semantic_map)     # [F1, F2, F3, F4]

        # --- Edge generation ---
        edge_pred, edge_feats = self.edge_generator(enc_feats)

        # --- Edge-guided attention ---
        enc_feats = self.edge_attention(enc_feats, edge_feats)

        # --- Semantic Preserving Module ---
        # Use the finest-scale feature (as paper uses F)
        F = enc_feats[0]  # (B, C, H, W)

        F_spm = self.spm(
            feat=F,
            semantic_map=semantic_map,
            image=real_image,
            edge=edge_pred
        )  # (B, N, H, W)

        # --- Final image synthesis ---
        x = torch.nn.functional.relu(self.conv1(F_spm))
        fake_image = torch.tanh(self.conv2(x))

        return fake_image, edge_pred
