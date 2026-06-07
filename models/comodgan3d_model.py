import copy
import torch
from collections import OrderedDict
from .comodgan_model import CoModGANModel
from configs import CfgNode as CN
from .networks.CoModGAN.torch_utils import misc
from .networks.CoModGAN.torch_utils.ops import conv2d_gradfix
from .networks.CoModGAN.torch_utils.ops import grid_sample_gradfix
import numpy as np

from einops import rearrange, repeat

def separate_weight_decayable_params(model, freeze_others=False):
    decay_params = []
    other_params = []
    for pname, p in model.named_parameters():
        if 'adaptor' in pname or 'convolution_for_' in pname:
            print(pname)
            decay_params += [p]
        else:
            other_params += [p]
            if freeze_others:
                p.requires_grad = False
    
    if freeze_others:
        return decay_params
    else:
        params = [
            {'params': decay_params, 'lr': 0.0001},
            {'params': other_params, 'weight_decay': 0},
        ]
        return params

class CoModGAN3DModel(CoModGANModel):
    def __init__(self, opt):
        super().__init__(opt)
        if self.isTrain:
            self.optimizer_G = torch.optim.AdamW(separate_weight_decayable_params(self.netG, opt.optimizer.freeze_others),
                                                lr=opt.optimizer.lr_G, weight_decay=0.01, betas=(0, 0.99), eps=1e-8)
            self.optimizer_D = torch.optim.AdamW(separate_weight_decayable_params(self.netD),
                                                lr=opt.optimizer.lr_D, weight_decay=0.01, betas=(0, 0.99), eps=1e-8)       
        self.uncertainty_learning = sum(opt.model.G.synthesis_kwargs.return_attn_map) > 0
        self.update_G_tag = True
        self.loss_G_L1 = self.loss_G_GAN = self.loss_SAM = torch.Tensor([0])

    @staticmethod
    def modify_commandline_options(config, is_train=True):
        _C = config
        _C.loaders.slice_num = 3
        _C.loaders.sr_guided = False

        _C.loss.lambda_uncertainty = 1.0

        _C.model.sr_as_gt = False
        _C.model.G.z_dim = 512
        _C.model.G.w_dim = 512
        _C.model.G.c_dim = 0
        _C.model.G.slice_num = 4
        _C.model.G.img_resolution = 256
        _C.model.G.img_channels_in = 1
        _C.model.G.img_channels_out = 1
        _C.model.G.pre_trained_resnet = None
        _C.model.G.pre_trained_trans = None

        _C.model.G.synthesis_kwargs = CN()
        _C.model.G.synthesis_kwargs.name = 'SynthesisNetwork'
        _C.model.G.synthesis_kwargs.channel_base = int(0.5 * 32768)
        _C.model.G.synthesis_kwargs.channel_max = 512
        _C.model.G.synthesis_kwargs.skip_resolution = 128
        _C.model.G.synthesis_kwargs.cond_mod = True
        _C.model.G.synthesis_kwargs.num_fp16_res = 0
        _C.model.G.synthesis_kwargs.conv_clamp = None
        _C.model.G.synthesis_kwargs.channel_attention = False
        _C.model.G.synthesis_kwargs.adaptor_resolutions = None
        _C.model.G.synthesis_kwargs.adaptor_name = None
        _C.model.G.synthesis_kwargs.channel_selection_attention = False
        _C.model.G.synthesis_kwargs.return_attn_map = []

        _C.model.G.mapping_kwargs = CN()
        _C.model.G.mapping_kwargs.name = 'MappingNetwork'
        _C.model.G.mapping_kwargs.num_layers = 8
        _C.model.G.mapping_kwargs.img_resolution = 256
        _C.model.G.mapping_kwargs.img_channels = 1
        _C.model.G.mapping_kwargs.channel_base = int(0.5 * 32768)
        _C.model.G.mapping_kwargs.channel_max = 512

        _C.model.D.channel_base = int(0.5 * 32768)
        _C.model.D.num_fp16_res = 0
        _C.model.D.conv_clamp = None
        _C.model.D.channel_max = 512
        _C.model.D.c_dim = 0
        _C.model.D.img_resolution = 256
        _C.model.D.img_channels = 2
        _C.model.D.self_attn_resolutions = None

        _C.model.D.mapping_kwargs = CN()
        _C.model.D.epilogue_kwargs = CN()
        _C.model.D.epilogue_kwargs.mbstd_group_size = None

        _C.loss.lambda_sam = 0.0
        _C.scheduler.dis_only_iter = 0
        return _C
    
    def run_G(self, cond_img, noise_mode='random', **kwargs):
        ref_img = self.real_B
        ws = self.G_mapping(z=self.gen_z, c=self.gen_c, img_in=ref_img)
        if self.style_mixing_prob > 0:
            cutoff = torch.empty([], dtype=torch.int64, device=ws.device).random_(1, ws.shape[1])
            cutoff = torch.where(torch.rand([], device=ws.device) < self.style_mixing_prob, cutoff,
                                 torch.full_like(cutoff, ws.shape[1]))
            ws[:, cutoff:] = self.G_mapping(z=torch.randn_like(self.gen_z), c=self.gen_c, img_in=ref_img, skip_w_avg_update=True)[:, cutoff:]
        if self.uncertainty_learning:
            img, uncertainty = self.G_synthesis(ws, cond_img, noise_mode=noise_mode, **kwargs)
            return img, uncertainty
        else:
            img = self.G_synthesis(ws, cond_img, noise_mode=noise_mode, **kwargs)
            return img
    
    def run_D(self, img, **kwargs):
        return self.netD(img, **kwargs)

    def set_input(self, input):
        super(CoModGANModel, self).set_input(input)
        z_dim = self.opt.model.G.get('z_dim', 512)
        self.gen_z = torch.randn([self.real_A.shape[0], z_dim], device=self.device)
        
        if self.opt.model.G.c_dim > 0:
            # self.gen_c = input['slice_idx'].to(self.device)
            self.gen_c = input['B_class'].to(self.device)
        else:
            self.gen_c = torch.zeros([self.real_A.shape[0], 1]).pin_memory().to(self.device)

        # real_A has a shape of (b, (c, s), h, w), should be rearranged
        self.real_A = rearrange(self.real_A, 'b (c s) h w -> b c s h w', s=self.opt.loaders.slice_num)
        # merge the slices into batch
        self.real_A = rearrange(self.real_A, 'b c s h w -> (b s) c h w')
        self.real_B = rearrange(self.real_B, 'b (c s) h w -> b c s h w', s=self.opt.loaders.slice_num)
        self.real_B = rearrange(self.real_B, 'b c s h w -> (b s) c h w')
        if 'B_sr' in input:
            self.real_B_sr = input['B_sr'].to(self.device)
            self.real_B_sr = rearrange(self.real_B_sr, 'b (c s) h w -> b c s h w', s=self.opt.loaders.slice_num)
            self.real_B_sr = rearrange(self.real_B_sr, 'b c s h w -> (b s) c h w')
            if self.opt.model.sr_as_gt:
                self.real_B = self.real_B_sr
            
        self.gen_c = repeat(self.gen_c, 'b c -> (b s) c', s=self.opt.loaders.slice_num)
        z_dim = self.opt.model.G.get('z_dim', 512)
        self.gen_z = torch.randn([self.real_A.shape[0], z_dim], device=self.device)

    def set_test_input(self, input, class_idx, indices):
        super(CoModGANModel, self).set_test_input(input, class_idx, indices)
        z_dim = self.opt.model.G.get('z_dim', 512)
        self.gen_z = torch.randn([self.real_A.shape[0], z_dim], device=self.device)
        if self.opt.model.G.c_dim > 0:
            self.gen_c = class_idx
        else:
            self.gen_c = torch.zeros([self.real_A.shape[0], 1]).pin_memory().to(self.device)
        # real_A has a shape of (b, (c, s), h, w), should be rearranged
        self.real_A = rearrange(self.real_A, 'b (c s) h w -> b c s h w', s=self.opt.loaders.slice_num)
        # merge the slices into batch
        self.real_A = rearrange(self.real_A, 'b c s h w -> (b s) c h w')
        if self.real_B is not None:
            self.real_B = rearrange(self.real_B, 'b (c s) h w -> b c s h w', s=self.opt.loaders.slice_num)
            self.real_B = rearrange(self.real_B, 'b c s h w -> (b s) c h w')
        self.gen_c = repeat(self.gen_c, 'b c -> (b s) c', s=self.opt.loaders.slice_num)
        z_dim = self.opt.model.G.get('z_dim', 512)
        self.gen_z = torch.randn([self.real_A.shape[0], z_dim], device=self.device)

    def backward_D(self):
        """Calculate GAN loss for the discriminator"""
        # Fake; stop backprop to the generator by detaching fake_B
        real_A = rearrange(self.real_A, '(b s) c h w -> b c s h w', s=self.opt.loaders.slice_num)
        real_A = rearrange(real_A, 'b c s h w -> b (c s) h w')
        fake_B = rearrange(self.fake_B, '(b s) c h w -> b c s h w', s=self.opt.loaders.slice_num)
        fake_B = rearrange(fake_B, 'b c s h w -> b (c s) h w')
        fake_AB = torch.cat((real_A, fake_B), 1) if self.combine_ab else fake_B
        # we use conditional GANs; we need to feed both input and output to the discriminator

        gen_logits = self.run_D(fake_AB.detach(), c=self.gen_c[::self.opt.loaders.slice_num])
        self.loss_D_fake = (torch.nn.functional.softplus(gen_logits)).mean()
        self.loss_D_fake.backward()

        # if self.opt.loaders.sr_guided:
        #     real_B = rearrange(self.real_B_sr, '(b s) c h w -> b c s h w', s=self.opt.loaders.slice_num)
        # else:
        #     real_B = rearrange(self.real_B, '(b s) c h w -> b c s h w', s=self.opt.loaders.slice_num)
        real_B = rearrange(self.real_B, '(b s) c h w -> b c s h w', s=self.opt.loaders.slice_num)
        real_B = rearrange(real_B, 'b c s h w -> b (c s) h w')
        real_AB = torch.cat((real_A, real_B), 1) if self.combine_ab else real_B
        real_img_tmp = real_AB.detach().requires_grad_(True)
        real_logits = self.run_D(real_img_tmp, c=self.gen_c[::self.opt.loaders.slice_num])
        self.loss_D_real = (torch.nn.functional.softplus(-real_logits)).mean()
        self.loss_D = self.loss_D_real
        if self.opt.loss.lambda_r1 > 0:
            r1_grads = torch.autograd.grad(outputs=[real_logits.sum()], inputs=[real_img_tmp],
                                           create_graph=True, only_inputs=True)[0]
            self.loss_Dr1 = (r1_grads.square().sum([1, 2, 3])).mean() * 0.5
            self.loss_D += self.loss_Dr1 * self.opt.loss.lambda_r1

        self.loss_D.backward()

    def backward_G(self):
        """Calculate GAN and L1 loss for the generator"""
        # First, G(A) should fake the discriminator
        real_A = rearrange(self.real_A, '(b s) c h w -> b c s h w', s=self.opt.loaders.slice_num)
        real_A = rearrange(real_A, 'b c s h w -> b (c s) h w')
        fake_B = rearrange(self.fake_B, '(b s) c h w -> b c s h w', s=self.opt.loaders.slice_num)
        fake_B = rearrange(fake_B, 'b c s h w -> b (c s) h w')
        fake_AB = torch.cat((real_A, fake_B), 1) if self.combine_ab else fake_B
        gen_logits = self.run_D(fake_AB, c=self.gen_c[::self.opt.loaders.slice_num])
        self.loss_G_GAN = (torch.nn.functional.softplus(-gen_logits)).mean()
        # Second, G(A) = B
        if self.uncertainty_learning:
            # self.loss_G_L1 = self.criterionL1(self.fake_B, self.real_B) * self.opt.loss.lambda_L1 + torch.mean(torch.div(torch.abs(self.fake_B-self.real_B), self.uncertainty) + torch.log(self.uncertainty)) * self.opt.loss.lambda_L1
            self.loss_G_L1 = torch.mean(torch.div(torch.abs(self.fake_B-self.real_B), self.uncertainty) + torch.log(self.uncertainty)) * self.opt.loss.lambda_L1
            if self.opt.loaders.sr_guided:
                uncertainty = self.uncertainty.detach()
                self.loss_G_L1 += torch.mean(torch.div(torch.abs(self.fake_B-self.real_B_sr), (1 - uncertainty))) * self.opt.loss.lambda_L1 * self.opt.loss.lambda_uncertainty
        else:
            self.loss_G_L1 = self.criterionL1(self.fake_B, self.real_B) * self.opt.loss.lambda_L1
        # combine loss and calculate gradients
        if self.opt.loss.lambda_sam > 0:
            B,C,H,W = self.real_B.shape
            sam_in_real = (self.real_B.expand([B,3,H,W]) + 1) / 2 * 255
            sam_in_real = rearrange(sam_in_real, '(b_s0 b_s1) c h w -> 1 c (h b_s0) (w b_s1)', b_s0=int(np.sqrt(B)), b_s1=int(np.sqrt(B)))
            sam_in_fake = (self.fake_B.expand([B,3,H,W]) + 1) / 2 * 255
            sam_in_fake = rearrange(sam_in_fake, '(b_s0 b_s1) c h w -> 1 c (h b_s0) (w b_s1)', b_s0=int(np.sqrt(B)), b_s1=int(np.sqrt(B)))
            SAM_real = self.sam.image_encoder(self.sam.preprocess(sam_in_real))
            SAM_fake = self.sam.image_encoder(self.sam.preprocess(sam_in_fake))
            self.loss_SAM = self.criterionL1(SAM_fake, SAM_real) * self.opt.loss.lambda_sam
            self.loss_G_L1 += self.loss_SAM
        self.loss_G = self.loss_G_GAN + self.loss_G_L1
        '''
        if self.sg:
            self.loss_seg = self.criterionSeg(self.pred_mask, self.label)
            self.loss_G += self.loss_seg * self.opt.loss.lambda_SG
            self.pred_mask = torch.sigmoid(self.pred_mask)
        '''
        self.loss_G.backward()
    
    def forward(self):
        """Run forward pass; called by both functions <optimize_parameters> and <test>."""
        if self.uncertainty_learning:
            self.fake_B, self.uncertainty = self.run_G(self.real_A, return_original=not self.update_G_tag)  # G(A)
        else:
            self.fake_B = self.run_G(self.real_A, return_original=not self.update_G_tag)  # G(A)
    
    def optimize_parameters(self, cur_nimg, **kwargs):
        # update D
        self.optimizer_D.zero_grad(set_to_none=True)
        self.netD.requires_grad_(True)
        self.forward()  # compute fake images: G(A)
        self.backward_D()                # calculate gradients for D
        self.netD.requires_grad_(False)
        for param in self.netD.parameters():
            if param.grad is not None:
                misc.nan_to_num(param.grad, nan=0, posinf=1e5, neginf=-1e5, out=param.grad)
        self.optimizer_D.step()          # update D's weights
        if cur_nimg > self.opt.scheduler.dis_only_iter:
        # update G
            self.update_G_tag = True
            self.optimizer_G.zero_grad(set_to_none=True)
            self.netG.requires_grad_(True)
            self.forward()  # compute fake images: G(A)
            self.backward_G()                   # calculate graidents for G
            self.netG.requires_grad_(False)
            for param in self.netG.parameters():
                if param.grad is not None:
                    misc.nan_to_num(param.grad, nan=0, posinf=1e5, neginf=-1e5, out=param.grad)
            self.optimizer_G.step()             # udpate G's weights
    
    def test(self):
        """Forward function used in test time.

        This function wraps <forward> function in no_grad() so we don't save intermediate steps for backprop
        It also calls <compute_visuals> to produce additional visualization results
        """
        with torch.no_grad():
            self.forward_ema()
            self.compute_visuals()

        self.fake_B = rearrange(self.fake_B, '(b s) c h w -> b c s h w', s=self.opt.loaders.slice_num)
        self.fake_B = self.fake_B[:,:,(self.opt.loaders.slice_num+1)//2-1,:,:]
        if self.real_B is not None:
            self.real_B = rearrange(self.real_B, '(b s) c h w -> b c s h w', s=self.opt.loaders.slice_num)
            self.real_B = self.real_B[:,:,(self.opt.loaders.slice_num+1)//2-1,:,:]
    
    def get_current_visuals(self):
        """Return visualization images. train.py will display these images with visdom, and save the images to a HTML"""
        visual_ret = OrderedDict()
        for name in self.visual_names:
            if isinstance(name, str):
                img = getattr(self, name)
                img = img[:, 0:1, :, :]
                visual_ret[name] = img
        return visual_ret
