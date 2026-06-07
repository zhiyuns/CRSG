import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from timm.models.layers import DropPath, trunc_normal_

from packaging import version
from inspect import isfunction
from typing import Iterable, Optional, Any
from functools import reduce, lru_cache
from operator import mul
from einops import rearrange, repeat
from einops.layers.torch import Rearrange
try:
    import xformers.ops
    USE_XFORMERS = True
except ImportError:
    USE_XFORMERS = False
    print("xformers not found, using default attention")

'''
class ResBlock(nn.Module):
    def __init__(self, channel, kernel_size):
        super(ResBlock, self).__init__()
        self.conv1 = nn.Conv3d(channel, channel, kernel_size=kernel_size, stride=1, padding=(kernel_size-1)//2)
        self.conv2 = nn.Conv3d(channel, channel, kernel_size=kernel_size, stride=1, padding=(kernel_size-1)//2)
        self.norm = nn.InstanceNorm3d(channel)

        self.relu = nn.ReLU()

    def forward(self, x):
        res = x
        x = self.relu(self.conv1(x))
        x = self.conv2(x)
        x = self.norm(x)

        x += res
        return self.relu(x)
'''

class SepSTSLayer(nn.Module):
    def __init__(self, plane, depth, num_frames, num_heads, window_size, depth_attn=None, point_attn=None, mlp=None, return_attn_depth=0):
        super(SepSTSLayer, self).__init__()
        self.upper = SepSTSBasicLayer(plane, depth=depth, num_heads=num_heads,
                                 depth_window_size=window_size, point_window_size=(num_frames, 1, 1),
                                 depth_attn=depth_attn, point_attn=point_attn, mlp=mlp, return_attn_depth=return_attn_depth)
        self.upper._init_respostnorm()
        
    def forward(self, x):
        out, attn_view = self.upper(x)
        if len(attn_view) > 0:
            return out, attn_view
        else:
            return out

class Mlp(nn.Module):
    """ Multilayer perceptron."""

    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.fc2(x)
        return x


def window_partition(x, window_size):
    """
    Args:
        x: (B, D, H, W, C)
        window_size (tuple[int]): window size
    Returns:
        windows: (B*num_windows, window_size*window_size, C)
    """
    B, D, H, W, C = x.shape
    x = x.view(B, D // window_size[0], window_size[0], H // window_size[1], window_size[1], W // window_size[2],
               window_size[2], C)
    windows = x.permute(0, 1, 3, 5, 2, 4, 6, 7).contiguous().view(-1, reduce(mul, window_size), C)
    return windows


def window_reverse(windows, window_size, B, D, H, W):
    """
    Args:
        windows: (B*num_windows, window_size, window_size, C)
        window_size (tuple[int]): Window size
        H (int): Height of image
        W (int): Width of image
    Returns:
        x: (B, D, H, W, C)
    """
    x = windows.view(B, D // window_size[0], H // window_size[1], W // window_size[2], window_size[0], window_size[1],
                     window_size[2], -1)
    x = x.permute(0, 1, 4, 2, 5, 3, 6, 7).contiguous().view(B, D, H, W, -1)
    return x


def get_window_size(x_size, window_size, shift_size=None):
    use_window_size = list(window_size)
    if shift_size is not None:
        use_shift_size = list(shift_size)
    for i in range(len(x_size)):
        if x_size[i] <= window_size[i]:
            use_window_size[i] = x_size[i]
            if shift_size is not None:
                use_shift_size[i] = 0

    if shift_size is None:
        return tuple(use_window_size)
    else:
        return tuple(use_window_size), tuple(use_shift_size)


class WindowAttention3D(nn.Module):
    """ Window based multi-head self attention (W-MSA) module with relative position bias.
    It supports both of shifted and non-shifted window.
    Args:
        dim (int): Number of input channels.
        window_size (tuple[int]): The temporal length, height and width of the window.
        num_heads (int): Number of attention heads.
        qkv_bias (bool, optional):  If True, add a learnable bias to query, key, value. Default: True
        qk_scale (float | None, optional): Override default qk scale of head_dim ** -0.5 if set
    """

    def __init__(self, dim, window_size, num_heads, qkv_bias=False, attn_drop=0., proj_drop=0., pretrained_window_size=[0,0,0]):

        super().__init__()
        self.dim = dim
        self.window_size = window_size  # Wd, Wh, Ww
        self.pretrained_window_size = pretrained_window_size
        self.num_heads = num_heads

        self.logit_scale = nn.Parameter(torch.log(10 * torch.ones((num_heads, 1, 1))), requires_grad=True)

        # mlp to generate continuous relative position bias
        self.cpb_mlp = nn.Sequential(nn.Linear(sum(np.array(window_size)>1), 512, bias=True),
                                     nn.ReLU(inplace=True),
                                     nn.Linear(512, num_heads, bias=False))

        # get relative_coords_table
        relative_coords = []
        for each_size in self.window_size:
            if each_size > 1:
                relative_coords.append(torch.arange(-(each_size - 1), each_size, dtype=torch.float32))

        if len(relative_coords) == 1:
            relative_coords_table = torch.stack(
                torch.meshgrid(relative_coords)).permute(1, 0).contiguous().unsqueeze(0)  # 1, 2*Wd-1, 2
        else:
            relative_coords_table = torch.stack(
                torch.meshgrid(relative_coords)).permute(1, 2, 0).contiguous().unsqueeze(0)  # 1, 2*Wh-1, 2*Ww-1, 2
        
        idx = 0
        for i, each_size in enumerate(self.window_size):
            if each_size > 1:
                if pretrained_window_size[0] > 0:
                    relative_coords_table[..., idx] /= (pretrained_window_size[i] - 1)
                else:
                    relative_coords_table[..., idx] /= (each_size - 1)
                idx += 1

        relative_coords_table *= 8  # normalize to -8, 8
        relative_coords_table = torch.sign(relative_coords_table) * torch.log2(
            torch.abs(relative_coords_table) + 1.0) / np.log2(8)

        self.register_buffer("relative_coords_table", relative_coords_table)

        # get pair-wise relative position index for each token inside the window
        coords_d = torch.arange(self.window_size[0])
        coords_h = torch.arange(self.window_size[1])
        coords_w = torch.arange(self.window_size[2])
        coords = torch.stack(torch.meshgrid(coords_d, coords_h, coords_w))  # 3, Wd, Wh, Ww
        coords_flatten = torch.flatten(coords, 1)  # 3, Wd*Wh*Ww
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]  # 3, Wd*Wh*Ww, Wd*Wh*Ww
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()  # Wd*Wh*Ww, Wd*Wh*Ww, 3
        relative_coords[:, :, 0] += self.window_size[0] - 1  # shift to start from 0
        relative_coords[:, :, 1] += self.window_size[1] - 1
        relative_coords[:, :, 2] += self.window_size[2] - 1

        relative_coords[:, :, 0] *= (2 * self.window_size[1] - 1) * (2 * self.window_size[2] - 1)
        relative_coords[:, :, 1] *= (2 * self.window_size[2] - 1)
        relative_position_index = relative_coords.sum(-1)  # Wd*Wh*Ww, Wd*Wh*Ww
        self.register_buffer("relative_position_index", relative_position_index)

        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        if qkv_bias:
            self.q_bias = nn.Parameter(torch.zeros(dim))
            self.v_bias = nn.Parameter(torch.zeros(dim))
        else:
            self.q_bias = None
            self.v_bias = None
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x, mask=None, return_attention=False):
        """ Forward function.
        Args:
            x: input features with shape of (num_windows*B, N, C)
            mask: (0/-inf) mask with shape of (num_windows, N, N) or None
        """
        B_, N, C = x.shape
        qkv_bias = None
        if self.q_bias is not None:
            qkv_bias = torch.cat((self.q_bias, torch.zeros_like(self.v_bias, requires_grad=False), self.v_bias))
        qkv = F.linear(input=x, weight=self.qkv.weight, bias=qkv_bias)
        qkv = qkv.reshape(B_, N, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # B_, nH, N, C

        # cosine attention
        attn = (F.normalize(q, dim=-1) @ F.normalize(k, dim=-1).transpose(-2, -1))
        logit_scale = torch.clamp(self.logit_scale, max=torch.log(torch.tensor(1. / 0.01, device=x.device))).exp()
        attn = attn * logit_scale

        relative_position_bias_table = self.cpb_mlp(self.relative_coords_table).view(-1, self.num_heads)
        relative_position_bias = relative_position_bias_table[self.relative_position_index.view(-1)].view(
            self.window_size[0] * self.window_size[1] * self.window_size[2], self.window_size[0] * self.window_size[1] * self.window_size[2], -1)  # Wd*Wh*Ww, Wd*Wh*Ww,nH
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()  # nH, Wd*Wh*Ww, Wd*Wh*Ww
        relative_position_bias = 16 * torch.sigmoid(relative_position_bias)
        attn = attn + relative_position_bias.unsqueeze(0)  # B_, nH, N, N

        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)
            attn = self.softmax(attn)
        else:
            attn = self.softmax(attn)

        if return_attention:
            attn_view = attn.transpose(1, 2).reshape(B_, N, N*self.num_heads)

        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        x = self.proj(x)
        if return_attention:
            return x, attn_view.view(-1, *(self.window_size + (N*self.num_heads,)))
        else:
            return x

class SepSTSBlock(nn.Module):
    """ A basic Sep-STS Block.
    Args:
        dim (int): Number of input channels.
        num_heads (int): Number of attention heads.
        depth_window_size (tuple[int]): Inner-sice attention window size.
        shift_size (tuple[int]): Shift size for spatial attention.
        point_window_size (tuple[int]): Inter-slice attention window size.
        mlp_ratio (float): Ratio of mlp hidden dim to embedding dim.
        qkv_bias (bool, optional): If True, add a learnable bias to query, key, value. Default: True
        qk_scale (float | None, optional): Override default qk scale of head_dim ** -0.5 if set.
        act_layer (nn.Module, optional): Activation layer. Default: nn.GELU
        norm_layer (nn.Module, optional): Normalization layer.  Default: nn.LayerNorm
    """
    def __init__(self, dim, num_heads, depth_window_size=(1, 8, 8), shift_size=(0, 0, 0),
                 point_window_size=(4, 1, 1), mlp_ratio=4., qkv_bias=True, qk_scale=None,
                 act_layer=nn.GELU, norm_layer=nn.LayerNorm, depth_attn=None, point_attn=None, mlp=None):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.depth_window_size = depth_window_size
        self.point_window_size = point_window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio

        assert 0 <= self.shift_size[0] < self.depth_window_size[0], "shift_size must in 0-window_size"
        assert 0 <= self.shift_size[1] < self.depth_window_size[1], "shift_size must in 0-window_size"
        assert 0 <= self.shift_size[2] < self.depth_window_size[2], "shift_size must in 0-window_size"

        self.norm1 = norm_layer(dim)
        self.depth_attn = depth_attn if depth_attn is not None else WindowAttention3D(
            dim, window_size=self.depth_window_size, num_heads=num_heads, qkv_bias=qkv_bias)

        self.point_attn = point_attn if point_attn is not None else WindowAttention3D(
            dim, window_size=point_window_size, num_heads=num_heads, qkv_bias=qkv_bias)

        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = mlp if mlp is not None else Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer)

    def forward_part1(self, x, mask_matrix, return_attention=False):
        B, D, H, W, C = x.shape
        window_size, shift_size = get_window_size((D, H, W), self.depth_window_size, self.shift_size)

        # pad feature maps to multiples of window size
        pad_l = pad_t = pad_d0 = 0
        pad_d1 = (window_size[0] - D % window_size[0]) % window_size[0]
        pad_b = (window_size[1] - H % window_size[1]) % window_size[1]
        pad_r = (window_size[2] - W % window_size[2]) % window_size[2]
        x = F.pad(x, (0, 0, pad_l, pad_r, pad_t, pad_b, pad_d0, pad_d1))
        _, Dp, Hp, Wp, _ = x.shape
        # cyclic shift
        if any(i > 0 for i in shift_size):
            shifted_x = torch.roll(x, shifts=(-shift_size[0], -shift_size[1], -shift_size[2]), dims=(1, 2, 3))
            attn_mask = mask_matrix
        else:
            shifted_x = x
            attn_mask = None
        # partition windows
        x_windows = window_partition(shifted_x, window_size)  # B*nW, Wd*Wh*Ww, C
        # W-MSA/SW-MSA
        attn_windows = self.depth_attn(x_windows, mask=attn_mask)  # B*nW, Wd*Wh*Ww, C
        # merge windows
        attn_windows = attn_windows.view(-1, *(window_size + (C,)))
        shifted_x = window_reverse(attn_windows, window_size, B, Dp, Hp, Wp)  # B D' H' W' C
        # reverse cyclic shift
        if any(i > 0 for i in shift_size):
            x = torch.roll(shifted_x, shifts=(shift_size[0], shift_size[1], shift_size[2]), dims=(1, 2, 3))
        else:
            x = shifted_x

        if pad_d1 > 0 or pad_r > 0 or pad_b > 0:
            x = x[:, :D, :H, :W, :].contiguous()
        ######################point attn###########################
        window_size = get_window_size((D, H, W), self.point_window_size)
        x_windows = window_partition(x, window_size)
        if return_attention:
            attn_windows, attn_view = self.point_attn(x_windows, mask=None, return_attention=return_attention)
            attn_view = window_reverse(attn_view, window_size, B, D, H, W)
            attn_windows = attn_windows.view(-1, *(window_size + (C,))) # B, D, H, W, D*D*heads
            x = window_reverse(attn_windows, window_size, B, D, H, W)
            x = self.norm1(x)
            return x, attn_view
        else:
            attn_windows = self.point_attn(x_windows, mask=None)
            attn_windows = attn_windows.view(-1, *(window_size + (C,)))
            x = window_reverse(attn_windows, window_size, B, D, H, W)
            return x

    def forward_part2(self, x):
        return self.norm2(self.mlp(x))

    def forward(self, x, mask_matrix, return_attention=False):
        """ Forward function.
        Args:
            x: Input feature, tensor size (B, D, H, W, C).
            mask_matrix: Attention mask for cyclic shift.
        """

        shortcut = x
        if return_attention:
            x, attn_view = self.forward_part1(x, mask_matrix, return_attention=return_attention)
            x = shortcut + x
            x = x + self.forward_part2(x)
            return x, attn_view
        else:
            x = self.forward_part1(x, mask_matrix)
            x = shortcut + x
            x = x + self.forward_part2(x)
            return x

# cache each stage results
@lru_cache()
def compute_mask(D, H, W, window_size, shift_size, device):
    img_mask = torch.zeros((1, D, H, W, 1), device=device)  # 1 Dp Hp Wp 1
    cnt = 0
    for d in slice(-window_size[0]), slice(-window_size[0], -shift_size[0]), slice(-shift_size[0], None):
        for h in slice(-window_size[1]), slice(-window_size[1], -shift_size[1]), slice(-shift_size[1], None):
            for w in slice(-window_size[2]), slice(-window_size[2], -shift_size[2]), slice(-shift_size[2], None):
                img_mask[:, d, h, w, :] = cnt
                cnt += 1
    mask_windows = window_partition(img_mask, window_size)  # nW, ws[0]*ws[1]*ws[2], 1
    mask_windows = mask_windows.squeeze(-1)  # nW, ws[0]*ws[1]*ws[2]
    attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
    attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, float(0.0))
    return attn_mask

class SepSTSBasicLayer(nn.Module):
    """ A Sep-STS layer for one stage.
    Args:
        dim (int): Number of feature channels
        depth (int): Depths of this stage.
        num_heads (int): Number of attention head.
        depth_window_size (tuple[int]): spatial attention window size. Default: (1,8,8).
        temporal_window_size (tuple[int]): temporal attention window size. Default: (4,1,1).
        mlp_ratio (float): Ratio of mlp hidden dim to embedding dim. Default: 4.
        qkv_bias (bool, optional): If True, add a learnable bias to query, key, value. Default: True
        qk_scale (float | None, optional): Override default qk scale of head_dim ** -0.5 if set.
        norm_layer (nn.Module, optional): Normalization layer. Default: nn.LayerNorm
    """
    def __init__(self,
                 dim,
                 depth,
                 num_heads,
                 depth_window_size=(1, 8, 8),
                 point_window_size=(4, 1, 1),
                 mlp_ratio=4.,
                 qkv_bias=True,
                 qk_scale=None,
                 norm_layer=nn.LayerNorm,
                 depth_attn=None, 
                 point_attn=None, 
                 mlp=None,
                 return_attn_depth=0):
        super().__init__()
        self.depth_window_size = depth_window_size
        self.shift_size = tuple(i // 2 for i in depth_window_size)
        self.depth = depth
        self.return_attn_depth = return_attn_depth

        # build blocks
        self.blocks = nn.ModuleList([
            SepSTSBlock(
                dim=dim,
                num_heads=num_heads,
                depth_window_size=depth_window_size,
                shift_size=(0, 0, 0) if (i % 2 == 0) else self.shift_size,
                point_window_size=point_window_size,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                norm_layer=norm_layer,
                depth_attn=depth_attn,
                point_attn=point_attn,
                mlp=mlp,
            )
            for i in range(depth)])

    def _init_respostnorm(self):
        for blk in self.blocks:
            nn.init.constant_(blk.norm1.bias, 0)
            nn.init.constant_(blk.norm1.weight, 0)
            nn.init.constant_(blk.norm2.bias, 0)
            nn.init.constant_(blk.norm2.weight, 0)
    
    def forward(self, x):
        """ Forward function.
        Args:
            x: Input feature, tensor size (B, C, D, H, W).
        """
        # calculate attention mask for SW-MSA
        B, C, D, H, W = x.shape
        window_size, shift_size = get_window_size((D, H, W), self.depth_window_size, self.shift_size)
        x = rearrange(x, 'b c d h w -> b d h w c')
        Dp = int(np.ceil(D / window_size[0])) * window_size[0]
        Hp = int(np.ceil(H / window_size[1])) * window_size[1]
        Wp = int(np.ceil(W / window_size[2])) * window_size[2]
        attn_mask = compute_mask(Dp, Hp, Wp, window_size, shift_size, x.device)
        all_attn_view = []
        for i, blk in enumerate(self.blocks):
            if i+1 <= self.return_attn_depth:
                x, attn_view = blk(x, attn_mask, return_attention=True)
                attn_view = attn_view.view(B, D, H, W, -1)
                attn_view = rearrange(attn_view, 'b d h w c -> b c d h w')
                attn_view = rearrange(attn_view, 'b c d h w -> (b d) c h w')
                all_attn_view.append(attn_view)
            else:
                x = blk(x, attn_mask)
        x = x.view(B, D, H, W, -1)
        x = rearrange(x, 'b d h w c -> b c d h w')
        
        return x, all_attn_view

class AlphaBlender(nn.Module):
    strategies = ["learned", "fixed", "learned_with_images"]

    def __init__(
        self,
        alpha: float,
        merge_strategy: str = "learned_with_images",
        rearrange_pattern: str = "b t -> (b t) 1 1",
    ):
        super().__init__()
        self.merge_strategy = merge_strategy
        self.rearrange_pattern = rearrange_pattern

        assert (
            merge_strategy in self.strategies
        ), f"merge_strategy needs to be in {self.strategies}"

        if self.merge_strategy == "fixed":
            self.register_buffer("mix_factor", torch.Tensor([alpha]))
        elif (
            self.merge_strategy == "learned"
            or self.merge_strategy == "learned_with_images"
        ):
            self.register_parameter(
                "mix_factor", torch.nn.Parameter(torch.Tensor([alpha]))
            )
        else:
            raise ValueError(f"unknown merge strategy {self.merge_strategy}")

    def get_alpha(self, image_only_indicator: torch.Tensor) -> torch.Tensor:
        if self.merge_strategy == "fixed":
            alpha = self.mix_factor
        elif self.merge_strategy == "learned":
            alpha = torch.sigmoid(self.mix_factor)
        elif self.merge_strategy == "learned_with_images":
            assert image_only_indicator is not None, "need image_only_indicator ..."
            alpha = torch.where(
                image_only_indicator.bool(),
                torch.ones(1, 1, device=image_only_indicator.device),
                rearrange(torch.sigmoid(self.mix_factor), "... -> ... 1"),
            )
            alpha = rearrange(alpha, self.rearrange_pattern)
        else:
            raise NotImplementedError
        return alpha

    def forward(
        self,
        x_spatial: torch.Tensor,
        x_temporal: torch.Tensor,
        image_only_indicator: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        alpha = self.get_alpha(image_only_indicator)
        x = (
            alpha.to(x_spatial.dtype) * x_spatial
            + (1.0 - alpha).to(x_spatial.dtype) * x_temporal
        )
        return x

class GroupNorm32(nn.GroupNorm):
    def forward(self, x):
        return super().forward(x.float()).type(x.dtype)

def normalization(channels):
    """
    Make a standard normalization layer.
    :param channels: number of input channels.
    :return: an nn.Module for normalization.
    """
    return GroupNorm32(32, channels)

class ResBlock(nn.Module):
    """
    A residual block that can optionally change the number of channels.
    :param channels: the number of input channels.
    :param emb_channels: the number of timestep embedding channels.
    :param dropout: the rate of dropout.
    :param out_channels: if specified, the number of out channels.
    :param use_conv: if True and out_channels is specified, use a spatial
        convolution instead of a smaller 1x1 convolution to change the
        channels in the skip connection.
    :param dims: determines if the signal is 1D, 2D, or 3D.
    """

    def __init__(
        self,
        channels: int,
        emb_channels: int,
        dropout: float,
        out_channels: int = None,
        use_conv: bool = False,
        dims: int = 2,
        kernel_size: int = 3,
    ):
        super().__init__()
        self.channels = channels
        self.emb_channels = emb_channels
        self.dropout = dropout
        self.out_channels = out_channels or channels
        self.use_conv = use_conv

        if isinstance(kernel_size, Iterable):
            padding = [k // 2 for k in kernel_size]
        else:
            padding = kernel_size // 2
        
        def conv_nd(dims, *args, **kwargs):
            """
            Create a 1D, 2D, or 3D convolution module.
            """
            if dims == 1:
                return nn.Conv1d(*args, **kwargs)
            elif dims == 2:
                return nn.Conv2d(*args, **kwargs)
            elif dims == 3:
                return nn.Conv3d(*args, **kwargs)
            raise ValueError(f"unsupported dimensions: {dims}")
        
        def zero_module(module):
            """
            Zero out the parameters of a module and return it.
            """
            for p in module.parameters():
                p.detach().zero_()
            return module
        
        self.in_layers = nn.Sequential(
            normalization(channels),
            nn.SiLU(),
            conv_nd(dims, channels, self.out_channels, kernel_size, padding=padding),
        )

        self.emb_out_channels = self.out_channels

        self.out_layers = nn.Sequential(
            normalization(self.out_channels),
            nn.SiLU(),
            nn.Dropout(p=dropout),
            zero_module(
                conv_nd(
                    dims,
                    self.out_channels,
                    self.out_channels,
                    kernel_size,
                    padding=padding,
                )
            ),
        )

        if self.out_channels == channels:
            self.skip_connection = nn.Identity()
        elif use_conv:
            self.skip_connection = conv_nd(
                dims, channels, self.out_channels, kernel_size, padding=padding
            )
        else:
            self.skip_connection = conv_nd(dims, channels, self.out_channels, 1)

    def forward(self, x):
        h = self.in_layers(x)
        h = self.out_layers(h)
        return self.skip_connection(x) + h


def default(val, d):
    if val is not None:
        return val
    return d() if isfunction(d) else d

def scaled_dot_product_attention(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None) -> torch.Tensor:
    # Efficient implementation equivalent to the following:
    L, S = query.size(-2), key.size(-2)
    scale_factor = 1 / math.sqrt(query.size(-1)) if scale is None else scale
    attn_bias = torch.zeros(L, S, dtype=query.dtype)
    if is_causal:
        assert attn_mask is None
        temp_mask = torch.ones(L, S, dtype=torch.bool).tril(diagonal=0)
        attn_bias.masked_fill_(temp_mask.logical_not(), float("-inf"))
        attn_bias.to(query.dtype)

    if attn_mask is not None:
        if attn_mask.dtype == torch.bool:
            attn_mask.masked_fill_(attn_mask.logical_not(), float("-inf"))
        else:
            attn_bias += attn_mask
    attn_weight = query @ key.transpose(-2, -1) * scale_factor
    attn_weight += attn_bias.to(query.device)
    attn_weight = torch.softmax(attn_weight, dim=-1)
    attn_weight = torch.dropout(attn_weight, dropout_p, train=True)
    return attn_weight @ value

class CrossAttention(nn.Module):
    def __init__(
        self,
        query_dim,
        context_dim=None,
        heads=8,
        dim_head=64,
        dropout=0.0,
        backend=None,
    ):
        super().__init__()
        inner_dim = dim_head * heads
        context_dim = default(context_dim, query_dim)

        self.scale = dim_head**-0.5
        self.heads = heads

        self.to_q = nn.Linear(query_dim, inner_dim, bias=False)
        self.to_k = nn.Linear(context_dim, inner_dim, bias=False)
        self.to_v = nn.Linear(context_dim, inner_dim, bias=False)

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, query_dim), nn.Dropout(dropout)
        )
        self.backend = backend

    def forward(
        self,
        x,
        context=None,
        mask=None,
        additional_tokens=None,
        n_times_crossframe_attn_in_self=0,
    ):
        h = self.heads

        if additional_tokens is not None:
            # get the number of masked tokens at the beginning of the output sequence
            n_tokens_to_mask = additional_tokens.shape[1]
            # add additional token
            x = torch.cat([additional_tokens, x], dim=1)

        q = self.to_q(x)
        context = default(context, x)
        k = self.to_k(context)
        v = self.to_v(context)

        if n_times_crossframe_attn_in_self:
            # reprogramming cross-frame attention as in https://arxiv.org/abs/2303.13439
            assert x.shape[0] % n_times_crossframe_attn_in_self == 0
            n_cp = x.shape[0] // n_times_crossframe_attn_in_self
            k = repeat(
                k[::n_times_crossframe_attn_in_self], "b ... -> (b n) ...", n=n_cp
            )
            v = repeat(
                v[::n_times_crossframe_attn_in_self], "b ... -> (b n) ...", n=n_cp
            )

        q, k, v = map(lambda t: rearrange(t, "b n (h d) -> b h n d", h=h), (q, k, v))

        ## old
        """
        sim = einsum('b i d, b j d -> b i j', q, k) * self.scale
        del q, k

        if exists(mask):
            mask = rearrange(mask, 'b ... -> b (...)')
            max_neg_value = -torch.finfo(sim.dtype).max
            mask = repeat(mask, 'b j -> (b h) () j', h=h)
            sim.masked_fill_(~mask, max_neg_value)

        # attention, what we cannot get enough of
        sim = sim.softmax(dim=-1)

        out = einsum('b i j, b j d -> b i d', sim, v)
        """
        ## new
        # print("dispatching into backend", self.backend, "q/k/v shape: ", q.shape, k.shape, v.shape)
        out = scaled_dot_product_attention(
            q, k, v, attn_mask=mask
        )  # scale is dim_head ** -0.5 per default

        del q, k, v
        out = rearrange(out, "b h n d -> b n (h d)", h=h)

        if additional_tokens is not None:
            # remove additional token
            out = out[:, n_tokens_to_mask:]
        return self.to_out(out)

class MemoryEfficientCrossAttention(nn.Module):
    # https://github.com/MatthieuTPHR/diffusers/blob/d80b531ff8060ec1ea982b65a1b8df70f73aa67c/src/diffusers/models/attention.py#L223
    def __init__(
        self, query_dim, context_dim=None, heads=8, dim_head=64, dropout=0.0, **kwargs
    ):
        super().__init__()
        
        inner_dim = dim_head * heads
        context_dim = default(context_dim, query_dim)

        self.heads = heads
        self.dim_head = dim_head

        self.to_q = nn.Linear(query_dim, inner_dim, bias=False)
        self.to_k = nn.Linear(context_dim, inner_dim, bias=False)
        self.to_v = nn.Linear(context_dim, inner_dim, bias=False)

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, query_dim), nn.Dropout(dropout)
        )
        self.attention_op: Optional[Any] = None

    def forward(
        self,
        x,
        context=None,
        mask=None,
        additional_tokens=None,
        n_times_crossframe_attn_in_self=0,
    ):
        if additional_tokens is not None:
            # get the number of masked tokens at the beginning of the output sequence
            n_tokens_to_mask = additional_tokens.shape[1]
            # add additional token
            x = torch.cat([additional_tokens, x], dim=1)
        q = self.to_q(x)
        context = default(context, x)
        k = self.to_k(context)
        v = self.to_v(context)

        if n_times_crossframe_attn_in_self:
            # reprogramming cross-frame attention as in https://arxiv.org/abs/2303.13439
            assert x.shape[0] % n_times_crossframe_attn_in_self == 0
            # n_cp = x.shape[0]//n_times_crossframe_attn_in_self
            k = repeat(
                k[::n_times_crossframe_attn_in_self],
                "b ... -> (b n) ...",
                n=n_times_crossframe_attn_in_self,
            )
            v = repeat(
                v[::n_times_crossframe_attn_in_self],
                "b ... -> (b n) ...",
                n=n_times_crossframe_attn_in_self,
            )

        b, _, _ = q.shape
        q, k, v = map(
            lambda t: t.unsqueeze(3)
            .reshape(b, t.shape[1], self.heads, self.dim_head)
            .permute(0, 2, 1, 3)
            .reshape(b * self.heads, t.shape[1], self.dim_head)
            .contiguous(),
            (q, k, v),
        )

        # actually compute the attention, what we cannot get enough of
        # NOTE: workaround for
        # https://github.com/facebookresearch/xformers/issues/845
        max_bs = 32768
        N = q.shape[0]
        n_batches = math.ceil(N / max_bs)
        out = list()
        for i_batch in range(n_batches):
            batch = slice(i_batch * max_bs, (i_batch + 1) * max_bs)
            out.append(
                xformers.ops.memory_efficient_attention(
                    q[batch],
                    k[batch],
                    v[batch],
                    attn_bias=None,
                    op=self.attention_op,
                )
            )
        out = torch.cat(out, 0)

        # TODO: Use this directly in the attention operation, as a bias
        if mask is not None:
            raise NotImplementedError
        out = (
            out.unsqueeze(0)
            .reshape(b, self.heads, out.shape[1], self.dim_head)
            .permute(0, 2, 1, 3)
            .reshape(b, out.shape[1], self.heads * self.dim_head)
        )
        if additional_tokens is not None:
            # remove additional token
            out = out[:, n_tokens_to_mask:]
        return self.to_out(out)
    
# feedforward
class GEGLU(nn.Module):
    def __init__(self, dim_in, dim_out):
        super().__init__()
        self.proj = nn.Linear(dim_in, dim_out * 2)

    def forward(self, x):
        x, gate = self.proj(x).chunk(2, dim=-1)
        return x * F.gelu(gate)

class FeedForward(nn.Module):
    def __init__(self, dim, dim_out=None, mult=4, glu=False, dropout=0.0):
        super().__init__()
        inner_dim = int(dim * mult)
        dim_out = default(dim_out, dim)
        project_in = (
            nn.Sequential(nn.Linear(dim, inner_dim), nn.GELU())
            if not glu
            else GEGLU(dim, inner_dim)
        )

        self.net = nn.Sequential(
            project_in, nn.Dropout(dropout), nn.Linear(inner_dim, dim_out)
        )

    def forward(self, x):
        return self.net(x)

class VideoTransformerBlock(nn.Module):
    def __init__(
        self,
        dim,
        n_heads,
        d_head,
        dropout=0.0,
        context_dim=None,
        gated_ff=True,
        timesteps=None,
        ff_in=False,
        inner_dim=None,
        disable_self_attn=False,
        disable_temporal_crossattention=False,
        switch_temporal_ca_to_sa=False,
    ):
        super().__init__()
        attn_cls = MemoryEfficientCrossAttention if USE_XFORMERS else CrossAttention

        self.ff_in = ff_in or inner_dim is not None
        if inner_dim is None:
            inner_dim = dim
        assert int(n_heads * d_head) == inner_dim

        self.is_res = inner_dim == dim

        if self.ff_in:
            self.norm_in = nn.LayerNorm(dim)
            self.ff_in = FeedForward(
                dim, dim_out=inner_dim, dropout=dropout, glu=gated_ff
            )

        self.timesteps = timesteps
        self.disable_self_attn = disable_self_attn
        if self.disable_self_attn:
            self.attn1 = attn_cls(
                query_dim=inner_dim,
                heads=n_heads,
                dim_head=d_head,
                context_dim=context_dim,
                dropout=dropout,
            )  # is a cross-attention
        else:
            self.attn1 = attn_cls(
                query_dim=inner_dim, heads=n_heads, dim_head=d_head, dropout=dropout
            )  # is a self-attention

        self.ff = FeedForward(inner_dim, dim_out=dim, dropout=dropout, glu=gated_ff)

        if disable_temporal_crossattention:
            if switch_temporal_ca_to_sa:
                raise ValueError
            else:
                self.attn2 = None
        else:
            self.norm2 = nn.LayerNorm(inner_dim)
            if switch_temporal_ca_to_sa:
                self.attn2 = attn_cls(
                    query_dim=inner_dim, heads=n_heads, dim_head=d_head, dropout=dropout
                )  # is a self-attention
            else:
                self.attn2 = attn_cls(
                    query_dim=inner_dim,
                    context_dim=context_dim,
                    heads=n_heads,
                    dim_head=d_head,
                    dropout=dropout,
                )  # is self-attn if context is none

        self.norm1 = nn.LayerNorm(inner_dim)
        self.norm3 = nn.LayerNorm(inner_dim)
        self.switch_temporal_ca_to_sa = switch_temporal_ca_to_sa

    def forward(self, x, context=None, timesteps=None):
        assert self.timesteps or timesteps
        assert not (self.timesteps and timesteps) or self.timesteps == timesteps
        timesteps = self.timesteps or timesteps

        B, S, C = x.shape
        x = rearrange(x, "(b t) s c -> (b s) t c", t=timesteps)

        if self.ff_in:
            x_skip = x
            x = self.ff_in(self.norm_in(x))
            if self.is_res:
                x += x_skip

        if self.disable_self_attn:
            x = self.attn1(self.norm1(x), context=context) + x
        else:
            x = self.attn1(self.norm1(x)) + x

        if self.attn2 is not None:
            if self.switch_temporal_ca_to_sa:
                x = self.attn2(self.norm2(x)) + x
            else:
                x = self.attn2(self.norm2(x), context=context) + x
        x_skip = x
        x = self.ff(self.norm3(x))
        if self.is_res:
            x += x_skip

        x = rearrange(
            x, "(b s) t c -> (b t) s c", s=S, b=B // timesteps, c=C, t=timesteps
        )
        return x

    def get_last_layer(self):
        return self.ff.net[-1].weight


class ConvAttenAdaptor(nn.Module):
  def __init__(self, channel, slice_num, num_head_channels=64, use_linear=True, dropout=0.0, kernel_size=[3, 1, 1], merge_alpha=0.5, merge_strategy='learned', use_attn=True):
    super(ConvAttenAdaptor, self).__init__()
    self.slice_stack_conv = ResBlock(
            channel,
            channel*4,
            dropout=dropout,
            dims=3,
            out_channels=channel,
            use_conv=False,
            kernel_size=kernel_size,
        )
    self.slice_mixer_conv = AlphaBlender(
        alpha=merge_alpha,
        merge_strategy=merge_strategy,
        rearrange_pattern="b t -> b 1 t 1 1",
    )
    self.use_attn = use_attn
    if use_attn:
        def Normalize(in_channels):
            return torch.nn.GroupNorm(
                num_groups=32, num_channels=in_channels, eps=1e-6, affine=True
            )
        self.norm = Normalize(channel)
        self.use_linear = use_linear
        if not use_linear:
            self.proj_in = nn.Conv2d(
                channel, channel, kernel_size=1, stride=1, padding=0
            )
            self.proj_out = nn.Conv2d(
                channel, channel, kernel_size=1, stride=1, padding=0
            )
        else:
            self.proj_in = nn.Linear(channel, channel)
            self.proj_out = nn.Linear(channel, channel)

        self.slice_stack_attn = VideoTransformerBlock(
                        channel,
                        channel // num_head_channels,
                        num_head_channels,
                        dropout=dropout,
                        context_dim=None,
                        timesteps=slice_num,
                        ff_in=False,
                        inner_dim=None,
                        disable_self_attn=False,
                        disable_temporal_crossattention=False,
                        switch_temporal_ca_to_sa=True,
                    )
        self.slice_mixer_attn = AlphaBlender(
            alpha=merge_alpha,
            merge_strategy=merge_strategy,
        )
    self.slice_num = slice_num
  
  def forward(self, x):
    x_mix = x

    x = self.slice_stack_conv(x)
    x = self.slice_mixer_conv(x_spatial=x_mix, x_temporal=x)
    x = rearrange(x, "b c s h w -> (b s) c h w")

    if self.use_attn:
        _, _, h, w = x.shape
        x_in = x
        x = self.norm(x)
        if not self.use_linear:
            x = self.proj_in(x)
        x = rearrange(x, "b c h w -> b (h w) c")
        if self.use_linear:
            x = self.proj_in(x)
        x_mix = x
        x = self.slice_stack_attn(x)
        x = self.slice_mixer_attn(x_spatial=x, x_temporal=x_mix)
        if self.use_linear:
            x = self.proj_out(x)
        x = rearrange(x, "b (h w) c -> b c h w", h=h, w=w)
        if not self.use_linear:
            x = self.proj_out(x)
        x = x + x_in
    x = rearrange(x, "(b s) c h w -> b c s h w", s=self.slice_num)
    return x


class GenOneAdaptor(nn.Module):
    def __init__(self, channel, slice_num, num_head_channels=64, dropout=0.0):
        super(GenOneAdaptor, self).__init__()
        self.conv_part = torch.nn.Conv1d(channel, channel, kernel_size=(3,), stride=1, padding=1)
        self.attn_part = VideoTransformerBlock(
                        channel,
                        channel // num_head_channels,
                        num_head_channels,
                        dropout=dropout,
                        context_dim=None,
                        timesteps=slice_num,
                        ff_in=False,
                        inner_dim=None,
                        disable_self_attn=False,
                        disable_temporal_crossattention=False,
                        switch_temporal_ca_to_sa=True,
                    )
        def Normalize(in_channels):
            return torch.nn.GroupNorm(
                num_groups=32, num_channels=in_channels, eps=1e-6, affine=True
            )
        self.norm = Normalize(channel)
        self.proj_in = nn.Linear(channel, channel)
        self.proj_out = nn.Linear(channel, channel)
        self.slice_num = slice_num

    def forward(self, x):
        B, C, S, H, W = x.shape
        x = rearrange(x, 'b c s h w -> (b h w) c s')
        x = self.conv_part(x)
        x = rearrange(x, "(b h w) c s -> (b s) c h w", b=B, h=H, w=W)
        x = self.norm(x)
        x = rearrange(x, "b c h w -> b (h w) c")
        x = self.proj_in(x)
        x = self.attn_part(x)
        x = self.proj_out(x)
        x = rearrange(x, "b (h w) c -> b c h w", h=W, w=W)
        x = rearrange(x, "(b s) c h w -> b c s h w", s=self.slice_num)
        return x


class AdaptorWrapper(nn.Module):
    def __init__(self, channel, res, adaptor_name, slice_num, return_attn_depth=False):
        super(AdaptorWrapper, self).__init__()
        if adaptor_name == 'sepiis':
            # nh = [2, 2, 4, 4]
            depth = [2, 2, 2, 2]
            self.adaptor = SepSTSLayer(channel, depth=2, num_frames=slice_num, num_heads=channel//32, window_size=(1, 8, 8), depth_attn=None, point_attn=None, return_attn_depth=return_attn_depth)
        elif adaptor_name == 'pseudo3d':
            # self.adaptor = torch.nn.Conv1d(channel, channel, kernel_size=(3,), stride=1, padding=1)
            self.adaptor = ConvAttenAdaptor(channel, slice_num, use_attn=False)
        elif adaptor_name == '3dconv_atten':
            self.adaptor = ConvAttenAdaptor(channel, slice_num)
        elif adaptor_name == 'gen1':
            self.adaptor = GenOneAdaptor(channel, slice_num)
        self.slice_num = slice_num
        self.adaptor_name = adaptor_name
        self.return_attn_depth = return_attn_depth

    def forward(self, x, return_original=False, **kwargs):
        x = rearrange(x, '(b s) c h w -> b c s h w', s=self.slice_num)
        res = x
        if self.return_attn_depth:
            attn, attn_view = self.adaptor(x)
        else:
            attn = self.adaptor(x)
        if return_original:
            x = res
        else:
            x = attn + res
        x = rearrange(x, 'b c s h w -> (b s) c h w')
        if self.return_attn_depth:
          return x, attn_view
        else:
          return x