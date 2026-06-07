from collections import OrderedDict
import torch
from torch import nn
from .base_model import BaseModel
from . import networks
import numpy as np
import time
from configs import CfgNode as CN
from .utils import define_G, define_D, define_sg, GANLoss, get_sg_loss

class CollaborativeAttentionModel(BaseModel):
    """ This class implements the pix2pix model, for learning a mapping from input images to output images given paired data.

    The model training requires '--dataset_mode aligned' dataset.
    By default, it uses a '--netG unet256' U-Net generator,
    a '--netD basic' discriminator (PatchGAN),
    and a '--gan_mode' vanilla GAN loss (the cross-entropy objective used in the orignal GAN paper).

    pix2pix paper: https://arxiv.org/pdf/1611.07004.pdf
    """
    @staticmethod
    def modify_commandline_options(config, is_train=True):
        """Add new dataset-specific options, and rewrite default values for existing options.

        Parameters:
            parser          -- original option parser
            is_train (bool) -- whether training phase or test phase. You can use this flag to add training-specific or test-specific options.

        Returns:
            the modified parser.

        For pix2pix, we do not use image buffer
        The training objective is: GAN Loss + lambda_L1 * ||G(A)-B||_1
        By default, we use vanilla GAN loss, UNet with batchnorm, and aligned datasets.
        """
        # changing the default values to match the pix2pix paper (https://phillipi.github.io/pix2pix/)
        _C = config
        _C.model.G.input_nc = 1
        _C.model.G.output_nc = 1
        _C.model.G.n_input_modal = 3
        _C.model.G.ngf = 64
        _C.model.G.n_blocks = 6
        _C.model.G.use_dropout = True
        _C.model.G.init_type = 'normal'
        _C.model.G.init_gain = 0.02

        _C.model.D.input_nc = 16
        _C.model.D.ndf = 64
        _C.model.D.norm = 'batch'
        _C.model.D.n_layers = 3
        _C.model.D.init_type = 'normal'
        _C.model.D.init_gain = 0.02

        _C.model.sr_model = CN()
        _C.model.sr_model.netG = ''
        _C.model.sr_model.pre_trained_resnet = ''
        _C.model.sr_model.input_nc = 1
        _C.model.sr_model.output_nc = 1
        _C.model.sr_model.ngf = 64
        _C.model.sr_model.use_dropout = True
        _C.model.sr_model.init_type = 'normal'
        _C.model.sr_model.init_gain = 0.02

        return _C

    def __init__(self, opt):
        """Initialize the pix2pix class.

        Parameters:
            opt (Option class)-- stores all the experiment flags; needs to be a subclass of BaseOptions
        """
        BaseModel.__init__(self, opt)
        self.n_input_modal = opt.model.G.n_input_modal
        # specify the training losses you want to print out. The training/test scripts will call <BaseModel.get_current_losses>
        self.loss_names = ['G_GAN', 'G_L1', 'D_real', 'D_fake']
        # specify the models you want to save to the disk. The training/test scripts will call <BaseModel.save_networks> and <BaseModel.load_networks>
        if self.isTrain:
            self.model_names = ['G', 'D']
        else:  # during test time, only load G
            self.model_names = ['G']
        # define networks (both generator and discriminator)
        self.attention_type = ['multi_modal_attention', 'single_modal_attention']
        self.netG = define_G(**opt.model.G, gpu_ids=self.gpu_ids).requires_grad_(True)

        if self.isTrain:  # define a discriminator; conditional GANs need to take both input and output images; Therefore, #channels for D is input_nc + output_nc
            self.netD = define_D(**opt.model.D, gpu_ids=self.gpu_ids)

        if self.isTrain:
            # define loss functions
            self.criterionGAN = GANLoss(opt.loss.gan_mode).to(self.device)
            self.criterionL1 = torch.nn.L1Loss()
            # initialize optimizers; schedulers will be automatically created by function <BaseModel.setup>.
            self.optimizer_G = torch.optim.Adam(self.netG.parameters(), lr=opt.optimizer.lr_G, betas=(opt.optimizer.beta1, 0.999))
            self.optimizer_D = torch.optim.Adam(self.netD.parameters(), lr=opt.optimizer.lr_D, betas=(opt.optimizer.beta1, 0.999))
            self.optimizers.append(self.optimizer_G)
            self.optimizers.append(self.optimizer_D)
    
            self.criterionL2 = torch.nn.MSELoss()
            self.criterionKL = torch.nn.KLDivLoss()

        if hasattr(opt.model, 'sr_model'):
            print(opt.model.sr_model)
            sr_model = define_G(**opt.model.sr_model, gpu_ids=self.gpu_ids)
            self.add_srmodel(sr_model)

    def set_input(self, input):
        """Unpack input data from the dataloader and perform necessary pre-processing steps.

        Parameters:
            input (dict): include the data itself and its metadata information.

        The option 'direction' can be used to swap images in domain A and domain B.
        """
        real_A = input['A']
        self.real_B = input['B'].to(self.device)
        target_class = input['B_class']
        out_real_A = []
        for i in range(len(real_A)):
            each_out_real_A = []
            each_calss = target_class[i].argmax(0)
            for j in range(self.opt.model.G.n_input_modal + 1):
                if j == each_calss:
                    pass
                else:
                    each_out_real_A.append(real_A[i][j:(j+1)])
                    each_mask = torch.zeros([self.opt.model.G.n_input_modal + 1, real_A.shape[-2], real_A.shape[-1]])
                    each_mask[j] = 1
                    each_out_real_A.append(each_mask)

            each_out_real_A = torch.cat(each_out_real_A, 0)
            out_real_A.append(each_out_real_A)
        out_real_A = torch.stack(out_real_A)
        self.real_A = out_real_A.to(self.device)
        # mask = torch.zeros([self.opt.model.G.n_input_modal + 1, real_A.shape[-2], real_A.shape[-1]])
        self.real_B_no_mask = input['B'][:, :1].to(self.device)

    def set_test_input(self, input, class_idx, indices):
        # real_A has a shape of (b, (c, s), h, w), should be rearranged
        real_A = input.to(self.device)
        target_class = class_idx.to(self.device)
        out_real_A = []
        for i in range(len(real_A)):
            each_out_real_A = []
            each_calss = target_class[i].argmax(0)
            for j in range(self.opt.model.G.n_input_modal + 1):
                if j == each_calss:
                    pass
                else:
                    each_out_real_A.append(real_A[i][j:(j+1)])
                    each_mask = torch.zeros([self.opt.model.G.n_input_modal + 1, real_A.shape[-2], real_A.shape[-1]]).to(self.device)
                    each_mask[j] = 1
                    each_out_real_A.append(each_mask)

            each_out_real_A = torch.cat(each_out_real_A, 0)
            out_real_A.append(each_out_real_A)
        out_real_A = torch.stack(out_real_A)
        self.real_A = out_real_A
    
    def forward(self, train=False):
        """Run forward pass; called by both functions <optimize_parameters> and <test>."""
        if train:
            self.fake_B, self.encoder_features, self.fused_features = self.netG(self.real_A, True)
        else:
            self.fake_B = self.netG(self.real_A, train)  # G(A)

    def backward_D(self):
        """Calculate GAN loss for the discriminator"""
        # Fake; stop backprop to the generator by detaching fake_B
        fake_AB = torch.cat((self.real_A, self.fake_B), 1)  # we use conditional GANs; we need to feed both input and output to the discriminator
        pred_fake = self.netD(fake_AB.detach())
        self.loss_D_fake = self.criterionGAN(pred_fake, False)
        # Real
        real_AB = torch.cat((self.real_A, self.real_B_no_mask), 1)
        pred_real = self.netD(real_AB)
        self.loss_D_real = self.criterionGAN(pred_real, True)
        # combine loss and calculate gradients
        self.loss_D = (self.loss_D_fake + self.loss_D_real) * 0.5
        self.loss_D.backward()

    def backward_G(self):
        """Calculate GAN and L1 loss for the generator"""
        # First, G(A) should fake the discriminator
        fake_AB = torch.cat((self.real_A, self.fake_B), 1)
        pred_fake = self.netD(fake_AB) 

        self.loss_G_GAN = self.criterionGAN(pred_fake, True)
        # Second, G(A) = B
        self.loss_G_L1 = self.criterionL1(self.fake_B, self.real_B_no_mask) * self.opt.loss.lambda_L1
        # combine loss and calculate gradients
        self.loss_G = self.loss_G_GAN + self.loss_G_L1
        if hasattr(self, 'sr'):
            self.loss_SR_intra = 0
            self.loss_SR_inter = 0
            sr_encoder_features = self.get_srmodel_features(self.real_B_no_mask)

            if 'single_modal_attention' in self.attention_type:
                for i in range(len(self.encoder_features)):
                    self.loss_SR_intra += self.criterionL2(sr_encoder_features[2], self.encoder_features[i][2])
                    self.loss_G += self.loss_SR_intra * 0.1
                
            if 'multi_modal_attention' in self.attention_type:
                self.loss_SR_inter = self.criterionL2(sr_encoder_features[-1], self.fused_features)
                self.loss_G += self.loss_SR_inter * 0.1
        self.loss_G.backward()


    def optimize_parameters(self, **kwargs):
        self.forward(True)  # compute fake images: G(A)
        # update D
        self.set_requires_grad(self.netD, True)  # enable backprop for D
        self.optimizer_D.zero_grad()     # set D's gradients to zero
        self.backward_D()                # calculate gradients for D
        self.optimizer_D.step()          # update D's weights
        # update G
        self.set_requires_grad(self.netD, False)  # D requires no gradients when optimizing G
        self.optimizer_G.zero_grad()        # set G's gradients to zero
        self.backward_G()                   # calculate graidents for G
        self.optimizer_G.step()             # udpate G's weights

    def compute_visuals(self):
        """Calculate additional output images for tensorboard visualization"""
        pass

    def get_current_visuals(self):
        modal_imgs = []
        for i in range(self.n_input_modal):
            modal_imgs.append(self.real_A[:, i*(self.n_input_modal+1+1):i*(self.n_input_modal+1+1)+1, :, :])
        modal_imgs.append(self.real_B_no_mask)
        visual_ret = OrderedDict()
        for i, img in enumerate(modal_imgs):
            visual_ret[f'real_A_{i}'] = img
        visual_ret['fake_B'] = self.fake_B

        return visual_ret

    def add_srmodel(self, sr_model):
        self.sr = sr_model
        self.sr.requires_grad_(False)
        self.sr.eval()
        if 'single_modal_attention' in self.attention_type:
            self.loss_names.append('SR_inter')
        if 'multi_modal_attention' in self.attention_type:
            self.loss_names.append('SR_intra')

    def get_encoder_features(self):
        encoder_features, attention_features = self.netG.module.get_features(self.real_A)
        if attention_features is not None:
            attention_features = torch.chunk(attention_features, self.opt.n_input_modal, dim=1)
        if hasattr(self, 'sr'):
            sr_encoder_features = self.sr.get_features(self.real_B)
        else:
            sr_encoder_features = None
        return encoder_features, attention_features, sr_encoder_features
    
    def get_srmodel_features(self, x=None):
        return self.sr.module.get_features(x)
 