# Copyright (c) 2021, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.
import importlib
import numpy as np
import torch
from .torch_utils import misc
from .torch_utils import persistence
from .layers import SynthesisBlock, MappingNetwork, DiscriminatorBlock, DiscriminatorBlock3D, DiscriminatorEpilogue, DiscriminatorEpilogue3D, FullyConnectedLayer, Conv2dLayer, E_block, E_fromrgb, get_mapper
from einops import rearrange

#----------------------------------------------------------------------------


def get_synthesizer(name, **kwargs):
    m = importlib.import_module('models.networks.CoModGAN3D.generator')
    clazz = getattr(m, name)
    return clazz(**kwargs)


#----------------------------------------------------------------------------

@persistence.persistent_class
class SynthesisNetwork(torch.nn.Module):
    def __init__(self,
        w_dim,                      # Intermediate latent (W) dimensionality.
        img_resolution,             # Output image resolution.
        img_channels_in,               # Number of color channels.
        img_channels_out,
        slice_num,
        channel_base    = 32768,    # Overall multiplier for the number of channels.
        channel_max     = 512,      # Maximum number of channels in any layer.
        num_fp16_res    = 0,        # Use FP16 for the N highest resolutions.
        activation = 'lrelu',
        resample_filter=[1,3,3,1],
        dropout_rate=0.5,
        skip_resolution=256,
        channel_attention=False,
        adaptor_resolutions=None,
        adaptor_name='sepiis',
        channel_selection_attention=False,
        return_attn_map=[],
        **block_kwargs,             # Arguments for SynthesisBlock.
    ):
        assert img_resolution >= 4 and img_resolution & (img_resolution - 1) == 0
        super().__init__()
        self.w_dim = w_dim
        self.img_resolution = img_resolution
        self.img_resolution_log2 = int(np.log2(img_resolution))
        self.img_channels_in = img_channels_in
        self.img_channels_out = img_channels_out
        self.slice_num = slice_num
        self.channel_selection_attention = channel_selection_attention
        self.block_resolutions = [2 ** i for i in range(2, self.img_resolution_log2 + 1)]
        self.channels_dict = {res: min(channel_base // res, channel_max) for res in self.block_resolutions}
        self.return_attn_map = return_attn_map
        fp16_resolution = max(2 ** (self.img_resolution_log2 + 1 - num_fp16_res), 8)

        self.num_ws = 0
        num_attn=0
        for res in range(self.img_resolution_log2, 2, -1):
            if res == self.img_resolution_log2:
                self.e_fromrgb = E_fromrgb(in_channels=self.img_channels_in, out_channels=self.channels_dict[2**res], kernel_size=1, activation='lrelu', conv_clamp=None)
                if channel_selection_attention:
                    self.convolution_for_channel_attention = torch.nn.Conv2d(self.channels_dict[2**res], self.channels_dict[2**res], kernel_size=1, stride=1, padding=0, bias=torch.nn.InstanceNorm2d)
            adaptor = adaptor_name if adaptor_resolutions is not None and 2**res in adaptor_resolutions else None
            if len(return_attn_map) > 0 and adaptor:
                return_atten = return_attn_map[-1-num_attn]
                num_attn += 1
            else:
                return_atten = 0
            e_block = E_block(res=res, tmp_channels=self.channels_dict[2**res], out_channels=self.channels_dict[2**res//2], slice_num=self.slice_num, kernel_size=3, activation='lrelu', conv_clamp=None, adaptor_name=adaptor, return_atten=return_atten, resample_filter=resample_filter)
            setattr(self, f'e_b{res}', e_block)
        
        self.e_4x4 = Conv2dLayer(self.channels_dict[4], self.channels_dict[4], kernel_size=3, activation=activation, conv_clamp=None)
        self.fc_in = FullyConnectedLayer(self.channels_dict[4] * (4 ** 2), self.channels_dict[4]*2, activation=activation)
        self.dropout = torch.nn.Dropout(p=dropout_rate)
        self.fc_out = FullyConnectedLayer(self.channels_dict[4]*2, self.channels_dict[4] * (4 ** 2), activation=activation)
        self.block_early = SynthesisBlock(0, self.channels_dict[4], slice_num=self.slice_num, w_dim=w_dim, global_w_dim=self.channels_dict[4]*2, resolution=4,
                img_channels=img_channels_out, is_last=False, use_fp16=False, channel_attention=channel_attention, **block_kwargs)
        self.num_ws += self.block_early.num_conv
        
        num_attn=0
        for res in self.block_resolutions[1:]:
            in_channels = self.channels_dict[res // 2] if res > 4 else 0
            out_channels = self.channels_dict[res]
            use_fp16 = (res >= fp16_resolution)
            is_last = (res == self.img_resolution)
            adaptor = adaptor_name if adaptor_resolutions is not None and res in adaptor_resolutions else None
            if len(return_attn_map) > 0 and adaptor:
                return_atten = return_attn_map[num_attn]
                num_attn += 1
            else:
                return_atten = 0
            # self_atten = False
            block = SynthesisBlock(in_channels, out_channels, slice_num=self.slice_num, w_dim=w_dim, global_w_dim=self.channels_dict[4]*2, resolution=res,
                img_channels=img_channels_out, is_last=is_last, use_fp16=use_fp16, channel_attention=channel_attention, adaptor_name=adaptor, return_atten=return_atten, **block_kwargs)
            self.num_ws += block.num_conv
            if is_last:
                self.num_ws += block.num_torgb
            setattr(self, f'b{res}', block)
            
        if sum(return_attn_map) > 0:
            self.convolution_for_attention = torch.nn.Conv2d(112, 1, 1, stride=1, padding=0)
        if skip_resolution >= 4:
            final_skip = int(np.log2(skip_resolution))
            self.skip_connects = [True for i in range(2, final_skip + 1)] + [False for i in range(final_skip + 1, self.img_resolution_log2 + 1)]
        else:
            self.skip_connects = [False for i in range(self.img_resolution_log2)]

    def forward(self, ws, img_in, **block_kwargs):
        block_ws = []
        E_features = {}
        all_attn_view = {}
        with torch.autograd.profiler.record_function('split_ws'):
            misc.assert_shape(ws, [None, self.num_ws, self.w_dim])
            ws = ws.to(torch.float32)
            w_idx = 0
            block_ws.append(ws.narrow(1, w_idx, self.block_early.num_conv + self.block_early.num_torgb))
            w_idx += self.block_early.num_conv
            for res in self.block_resolutions[1:]:
                block = getattr(self, f'b{res}')
                block_ws.append(ws.narrow(1, w_idx, block.num_conv + block.num_torgb))
                w_idx += block.num_conv

        x = None
        for res in range(self.img_resolution_log2, 2, -1):
            if res == self.img_resolution_log2:
                img_in = self.e_fromrgb(x, img_in)
                if self.channel_selection_attention:
                    attention = self.convolution_for_channel_attention(img_in)
                    softmax_ = torch.nn.Softmax(dim=1)
                    attention = softmax_(attention)
                    img_in = img_in * attention
            block = getattr(self, f'e_b{res}')
            if block.return_atten>0:
                img_in, attn_view = block(img_in, E_features, **block_kwargs)
                all_attn_view[2**res] = attn_view
            else:
                img_in = block(img_in, E_features, **block_kwargs)
    
        img_in = self.e_4x4(img_in)
        E_features[2**2] = img_in
        img_in = self.fc_in(img_in.flatten(1))
        img_in = self.dropout(img_in)
        img_global = img_in
        img_in = self.fc_out(img_in)
        img_in = torch.reshape(img_in, (-1, self.channels_dict[4], 4, 4))
        img_in = img_in + E_features[2**2] if self.skip_connects[0] else img_in
        
        x, img = self.block_early(img_in, None, block_ws[0], img_global, **block_kwargs)
        
        for res, cur_ws, skip in zip(self.block_resolutions[1:], block_ws[1:], self.skip_connects[1:]):
            block = getattr(self, f'b{res}')
            if block.return_atten>0:
                x, img, attn_view = block(x, img, cur_ws, img_global, E_features, skip,  **block_kwargs)
                for i in range(block.return_atten):
                    all_attn_view[res][i] += attn_view[i]
            else:
                x, img = block(x, img, cur_ws, img_global, E_features, skip,  **block_kwargs)
        
        new_all_attn_view = []
        for each_view in all_attn_view.values():
            new_all_attn_view.extend(each_view)
        all_attn_view = new_all_attn_view
        if len(all_attn_view)>0:
            resampled_attn_view = []
            for each_attn_view in all_attn_view:
                resampled_attn_view_each = torch.nn.functional.interpolate(each_attn_view, size=(self.img_resolution, self.img_resolution), mode='bilinear', align_corners=True)
                resampled_attn_view_each = rearrange(resampled_attn_view_each, 'b c h w -> b h w c')
                B, H, W, C = resampled_attn_view_each.shape
                resampled_attn_view_each = resampled_attn_view_each.view(B, H, W, C//self.slice_num, self.slice_num) # B, H, W, nH, slice_num
                resampled_attn_view.append(resampled_attn_view_each)
            
            # generate the uncertainty map
            all_attn_view = torch.cat(resampled_attn_view, dim=3)
            all_attn_view = torch.mean(all_attn_view, dim=3)
            # uncertainty, _ = torch.max(all_attn_view, dim=-1)
            all_attn_view = torch.softmax(all_attn_view, dim=-1)
            uncertainty = torch.prod(all_attn_view, dim=-1) * (self.slice_num**self.slice_num)
            uncertainty = uncertainty.unsqueeze(1)

            # all_attn_view = torch.cat(resampled_attn_view, dim=1)
            # uncertainty = self.convolution_for_attention(all_attn_view)
            #　uncertainty = torch.nn.Sigmoid()(uncertainty)
            return img, uncertainty
        else:
            return img

#----------------------------------------------------------------------------

@persistence.persistent_class
class CoModGenerator3D(torch.nn.Module):
    def __init__(self,
        z_dim,                      # Input latent (Z) dimensionality.
        c_dim,                      # Conditioning label (C) dimensionality.
        w_dim,                      # Intermediate latent (W) dimensionality.
        img_resolution,             # Output resolution.
        img_channels_in,               # Number of output color channels.
        img_channels_out,
        slice_num           = 4,
        mapping_kwargs      = {},   # Arguments for MappingNetwork.
        synthesis_kwargs    = {},   # Arguments for SynthesisNetwork.
    ):
        super().__init__()
        self.z_dim = z_dim
        self.c_dim = c_dim
        self.w_dim = w_dim
        self.img_resolution = img_resolution
        self.img_channels_in = img_channels_in
        self.img_channels_out = img_channels_out

        self.synthesis = get_synthesizer(w_dim=w_dim, img_resolution=img_resolution, img_channels_in=img_channels_in, img_channels_out=img_channels_out, slice_num=slice_num, **synthesis_kwargs)
        
        self.num_ws = self.synthesis.num_ws
        self.mapping = get_mapper(z_dim=z_dim, c_dim=c_dim, w_dim=w_dim, num_ws=self.num_ws, **mapping_kwargs)

    def load_from(self, weights):
        layer_128_keys = [key for key in weights['model'].keys() if 'layers.0' in key]
        state_dict_128 = {key.replace('layers.0.', '').replace('.attn.', '.depth_attn.'): value for key, value in weights['model'].items() if key in layer_128_keys}
        self.synthesis.b128.adaptor.adaptor.upper.load_state_dict(state_dict_128, strict=False)
        self.synthesis.e_b7.adaptor.adaptor.upper.load_state_dict(state_dict_128, strict=False)
        layer_64_keys = [key for key in weights['model'].keys() if 'layers.1' in key]
        state_dict_64 = {key.replace('layers.1.', '').replace('.attn.', '.depth_attn.'): value for key, value in weights['model'].items() if key in layer_64_keys}
        self.synthesis.b64.adaptor.adaptor.upper.load_state_dict(state_dict_64, strict=False)
        self.synthesis.e_b6.adaptor.adaptor.upper.load_state_dict(state_dict_64, strict=False)
        '''
        layer_32_keys = [key for key in weights['model'].keys() if 'layers.2' in key]
        state_dict_32 = {key.replace('layers.2.', '').replace('.attn.', '.depth_attn.'): value for key, value in weights['model'].items() if key in layer_32_keys}
        self.synthesis.b32.adaptor.adaptor.upper.load_state_dict(state_dict_32, strict=False)
        self.synthesis.e_b5.adaptor.adaptor.upper.load_state_dict(state_dict_32, strict=False)
        '''

    def forward(self, z, c, cond_img, ref_img=None, truncation_psi=1, truncation_cutoff=None, **synthesis_kwargs):
        ws = self.mapping(z=z, c=c, truncation_psi=truncation_psi, img_in=ref_img, truncation_cutoff=truncation_cutoff)
        img = self.synthesis(ws, cond_img, **synthesis_kwargs)
        if not self.training:
            if isinstance(img, tuple):
                return img[0] # filter out images
                # return img[1] # filter out uncertainty map
            else:
                return img
        else:
            return img

#----------------------------------------------------------------------------

@persistence.persistent_class
class CoModDiscriminator(torch.nn.Module):
    def __init__(self,
        c_dim,                          # Conditioning label (C) dimensionality.
        img_resolution,                 # Input resolution.
        img_channels,                   # Number of input color channels.
        architecture        = 'resnet', # Architecture: 'orig', 'skip', 'resnet'.
        channel_base        = 32768,    # Overall multiplier for the number of channels.
        channel_max         = 512,      # Maximum number of channels in any layer.
        num_fp16_res        = 0,        # Use FP16 for the N highest resolutions.
        conv_clamp          = None,     # Clamp the output of convolution layers to +-X, None = disable clamping.
        cmap_dim            = None,     # Dimensionality of mapped conditioning label, None = default.
        block_kwargs        = {},       # Arguments for DiscriminatorBlock.
        mapping_kwargs      = {},       # Arguments for MappingNetwork.
        epilogue_kwargs     = {},       # Arguments for DiscriminatorEpilogue.
        self_attn_resolutions=None,
        **kwargs
    ):
        super().__init__()
        self.c_dim = c_dim
        self.img_resolution = img_resolution
        self.img_resolution_log2 = int(np.log2(img_resolution))
        self.img_channels = img_channels
        self.block_resolutions = [2 ** i for i in range(self.img_resolution_log2, 2, -1)]
        channels_dict = {res: min(channel_base // res, channel_max) for res in self.block_resolutions + [4]}
        fp16_resolution = max(2 ** (self.img_resolution_log2 + 1 - num_fp16_res), 8)

        if cmap_dim is None:
            cmap_dim = channels_dict[4]
        if c_dim == 0:
            cmap_dim = 0

        common_kwargs = dict(img_channels=img_channels, architecture=architecture, conv_clamp=conv_clamp)
        cur_layer_idx = 0
        for res in self.block_resolutions:
            in_channels = channels_dict[res] if res < img_resolution else 0
            tmp_channels = channels_dict[res]
            out_channels = channels_dict[res // 2]
            use_fp16 = (res >= fp16_resolution)
            self_atten = True if self_attn_resolutions is not None and res in self_attn_resolutions else False
            block = DiscriminatorBlock(in_channels, tmp_channels, out_channels, resolution=res,
                first_layer_idx=cur_layer_idx, use_fp16=use_fp16, self_atten=self_atten, **block_kwargs, **common_kwargs)
            setattr(self, f'b{res}', block)
            cur_layer_idx += block.num_layers
        if c_dim > 0:
            self.mapping = MappingNetwork(z_dim=0, c_dim=c_dim, w_dim=cmap_dim, num_ws=None, w_avg_beta=None, **mapping_kwargs)
        self.b4 = DiscriminatorEpilogue(channels_dict[4], cmap_dim=cmap_dim, resolution=4, **epilogue_kwargs, **common_kwargs)

    def forward(self, img, c, **block_kwargs):
        x = None
        for res in self.block_resolutions:
            block = getattr(self, f'b{res}')
            x, img = block(x, img, **block_kwargs)

        cmap = None
        if self.c_dim > 0:
            cmap = self.mapping(None, c)
        x = self.b4(x, img, cmap)
        return x

# useless
@persistence.persistent_class
class CoModDiscriminator3D(torch.nn.Module):
    def __init__(self,
        c_dim,                          # Conditioning label (C) dimensionality.
        img_resolution,                 # Input resolution.
        img_channels,                   # Number of input color channels.
        architecture        = 'resnet', # Architecture: 'orig', 'skip', 'resnet'.
        channel_base        = 32768,    # Overall multiplier for the number of channels.
        channel_max         = 512,      # Maximum number of channels in any layer.
        num_fp16_res        = 0,        # Use FP16 for the N highest resolutions.
        conv_clamp          = None,     # Clamp the output of convolution layers to +-X, None = disable clamping.
        cmap_dim            = None,     # Dimensionality of mapped conditioning label, None = default.
        block_kwargs        = {},       # Arguments for DiscriminatorBlock.
        mapping_kwargs      = {},       # Arguments for MappingNetwork.
        epilogue_kwargs     = {},       # Arguments for DiscriminatorEpilogue.
        self_attn_resolutions=None,
        **kwargs
    ):
        super().__init__()
        self.c_dim = c_dim
        self.img_resolution = img_resolution
        self.img_resolution_log2 = int(np.log2(img_resolution))
        self.img_channels = img_channels
        self.block_resolutions = [2 ** i for i in range(self.img_resolution_log2, 2, -1)]
        channels_dict = {res: min(channel_base // res, channel_max) for res in self.block_resolutions + [4]}
        fp16_resolution = max(2 ** (self.img_resolution_log2 + 1 - num_fp16_res), 8)

        if cmap_dim is None:
            cmap_dim = channels_dict[4]
        if c_dim == 0:
            cmap_dim = 0

        common_kwargs = dict(img_channels=img_channels, architecture=architecture, conv_clamp=conv_clamp)
        cur_layer_idx = 0
        for res in self.block_resolutions:
            in_channels = channels_dict[res] if res < img_resolution else 0
            tmp_channels = channels_dict[res]
            out_channels = channels_dict[res // 2]
            use_fp16 = (res >= fp16_resolution)
            self_atten = True if self_attn_resolutions is not None and res in self_attn_resolutions else False
            block = DiscriminatorBlock3D(in_channels, tmp_channels, out_channels, resolution=res,
                first_layer_idx=cur_layer_idx, use_fp16=use_fp16, self_atten=self_atten, **block_kwargs, **common_kwargs)
            setattr(self, f'b{res}', block)
            cur_layer_idx += block.num_layers
        if c_dim > 0:
            self.mapping = MappingNetwork(z_dim=0, c_dim=c_dim, w_dim=cmap_dim, num_ws=None, w_avg_beta=None, **mapping_kwargs)
        self.b4 = DiscriminatorEpilogue3D(channels_dict[4], cmap_dim=cmap_dim, resolution=4, **epilogue_kwargs, **common_kwargs)

    def forward(self, img, c, **block_kwargs):
        x = None
        for res in self.block_resolutions:
            block = getattr(self, f'b{res}')
            x, img = block(x, img, **block_kwargs)

        cmap = None
        if self.c_dim > 0:
            cmap = self.mapping(None, c)
        x = self.b4(x, img, cmap)
        return x
