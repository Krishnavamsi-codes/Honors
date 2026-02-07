import torch
import torch.nn as nn
import models.networks as networks
import util.util as util

# ===== ECGAN imports =====
from models.ecgan.ecgan_generator import ECGANGenerator
from models.ecgan.contrastive_loss import (
    MultiScaleContrastiveLoss,
    CrossScaleContrastiveLoss
)


class Pix2PixModel(torch.nn.Module):

    @staticmethod
    def modify_commandline_options(parser, is_train):
        networks.modify_commandline_options(parser, is_train)
        return parser

    def __init__(self, opt):
        super().__init__()
        self.opt = opt

        self.FloatTensor = torch.cuda.FloatTensor if self.use_gpu() else torch.FloatTensor
        self.ByteTensor = torch.cuda.ByteTensor if self.use_gpu() else torch.ByteTensor

        # ===== Initialize networks =====
        self.netG, self.netD, self.netE = self.initialize_networks(opt)

        # ===== Loss functions =====
        if opt.isTrain:
            self.criterionGAN = networks.GANLoss(
                opt.gan_mode, tensor=self.FloatTensor, opt=self.opt
            )
            self.criterionFeat = torch.nn.L1Loss()

            if not opt.no_vgg_loss:
                self.criterionVGG = networks.VGGLoss(self.opt.gpu_ids)

            # ECGAN-specific losses
            self.edge_loss_fn = torch.nn.L1Loss()
            self.ms_contrast_loss = MultiScaleContrastiveLoss()
            self.cs_contrast_loss = CrossScaleContrastiveLoss()

    # ======================================================
    # Forward dispatcher
    # ======================================================
    def forward(self, data, mode):
        input_semantics, real_image = self.preprocess_input(data)

        if mode == 'generator':
            g_loss, generated = self.compute_generator_loss(
                input_semantics, real_image, data
            )
            return g_loss, generated

        elif mode == 'discriminator':
            d_loss = self.compute_discriminator_loss(
                input_semantics, real_image
            )
            return d_loss

        elif mode == 'inference':
            with torch.no_grad():
                fake_image, edge_pred = self.netG(input_semantics, real_image)
            return fake_image,edge_pred

        else:
            raise ValueError("|mode| is invalid")

    # ======================================================
    # Optimizers
    # ======================================================
    def create_optimizers(self, opt):
        G_params = list(self.netG.parameters())
        D_params = list(self.netD.parameters())

        beta1, beta2 = opt.beta1, opt.beta2
        if opt.no_TTUR:
            G_lr, D_lr = opt.lr, opt.lr
        else:
            G_lr, D_lr = opt.lr / 2, opt.lr * 2

        optimizer_G = torch.optim.Adam(G_params, lr=G_lr, betas=(beta1, beta2))
        optimizer_D = torch.optim.Adam(D_params, lr=D_lr, betas=(beta1, beta2))

        return optimizer_G, optimizer_D

    # ======================================================
    # Network initialization
    # ======================================================
    def initialize_networks(self, opt):
        netG = ECGANGenerator(opt)
        netD = networks.define_D(opt) if opt.isTrain else None
        netE = None  # VAE not used in ECGAN

        if not opt.isTrain or opt.continue_train:
            netG = util.load_network(netG, 'G', opt.which_epoch, opt)
            if opt.isTrain:
                netD = util.load_network(netD, 'D', opt.which_epoch, opt)

        return netG, netD, netE

    # ======================================================
    # Input preprocessing
    # ======================================================
    def preprocess_input(self, data):
        data['label'] = data['label'].long()

        if self.use_gpu():
            data['label'] = data['label'].cuda()
            data['image'] = data['image'].cuda()
            data['edge'] = data['edge'].cuda()

        label_map = data['label']
        bs, _, h, w = label_map.size()

        nc = self.opt.label_nc + 1 if self.opt.contain_dontcare_label else self.opt.label_nc
        input_label = self.FloatTensor(bs, nc, h, w).zero_()
        input_semantics = input_label.scatter_(1, label_map, 1.0)

        return input_semantics, data['image']

    # ======================================================
    # Generator loss (ECGAN)
    # ======================================================
    def compute_generator_loss(self, input_semantics, real_image, data):
        G_losses = {}

        # ===== Forward ECGAN generator =====
        fake_image, edge_pred = self.netG(input_semantics, real_image)

        # ===== GAN loss =====
        pred_fake, pred_real = self.discriminate(
            input_semantics, fake_image, real_image
        )
        G_losses['GAN'] = self.criterionGAN(
            pred_fake, True, for_discriminator=False
        )

        # ===== Feature matching loss =====
        if not self.opt.no_ganFeat_loss:
            num_D = len(pred_fake)
            GAN_Feat_loss = self.FloatTensor(1).fill_(0)
            for i in range(num_D):
                num_intermediate_outputs = len(pred_fake[i]) - 1
                for j in range(num_intermediate_outputs):
                    GAN_Feat_loss += self.criterionFeat(
                        pred_fake[i][j], pred_real[i][j].detach()
                    ) * self.opt.lambda_feat / num_D
            G_losses['GAN_Feat'] = GAN_Feat_loss

        # ===== VGG loss =====
        if not self.opt.no_vgg_loss:
            G_losses['VGG'] = self.criterionVGG(
                fake_image, real_image
            ) * self.opt.lambda_vgg

        # ===== Edge loss (paper) =====
        if not self.opt.no_instance:
         gt_edge = input_semantics[:, -1:, :, :]
         G_losses['Edge'] = self.criterionFeat(edge_pred, gt_edge)


        # ===== Contrastive losses (paper) =====
        label_map = data['label'].squeeze(1)
        enc_feats = self.netG.encoder(input_semantics)

        G_losses['MS_Contrast'] = self.ms_contrast_loss(enc_feats, label_map)
        G_losses['CS_Contrast'] = self.cs_contrast_loss(enc_feats, label_map)

        return G_losses, fake_image

    # ======================================================
    # Discriminator loss (unchanged)
    # ======================================================
    def compute_discriminator_loss(self, input_semantics, real_image):
        D_losses = {}

        with torch.no_grad():
            fake_image, _ = self.netG(input_semantics, real_image)
            fake_image = fake_image.detach()
            fake_image.requires_grad_()

        pred_fake, pred_real = self.discriminate(
            input_semantics, fake_image, real_image
        )

        D_losses['D_Fake'] = self.criterionGAN(
            pred_fake, False, for_discriminator=True
        )
        D_losses['D_real'] = self.criterionGAN(
            pred_real, True, for_discriminator=True
        )

        return D_losses

    # ======================================================
    # Discriminator helper
    # ======================================================
    def discriminate(self, input_semantics, fake_image, real_image):
        fake_concat = torch.cat([input_semantics, fake_image], dim=1)
        real_concat = torch.cat([input_semantics, real_image], dim=1)

        fake_and_real = torch.cat([fake_concat, real_concat], dim=0)
        discriminator_out = self.netD(fake_and_real)

        return self.divide_pred(discriminator_out)

    def divide_pred(self, pred):
        if isinstance(pred, list):
            fake, real = [], []
            for p in pred:
                fake.append([t[:t.size(0) // 2] for t in p])
                real.append([t[t.size(0) // 2:] for t in p])
        else:
            fake = pred[:pred.size(0) // 2]
            real = pred[pred.size(0) // 2:]
        return fake, real

    def use_gpu(self):
        return len(self.opt.gpu_ids) > 0
    def save(self, epoch):
     import util.util as util
     util.save_network(self.netG, 'G', epoch, self.opt)
     if self.opt.isTrain:
        util.save_network(self.netD, 'D', epoch, self.opt)

