import torch
import torch.nn as nn
import functools

class ResnetBlock(nn.Module):
    """Define a Resnet block"""
    
    def __init__(self, dim, padding_type, norm_layer, use_dropout, use_bias):
        """Initialize the Resnet block

        A resnet block is a conv block with skip connections
        We construct a conv block with build_conv_block function,
        and implement skip connections in <forward> function.
        Original Resnet paper: https://arxiv.org/pdf/1512.03385.pdf
        """
        super(ResnetBlock, self).__init__()
        self.conv_block = self.build_conv_block(dim, padding_type, norm_layer, use_dropout, use_bias)

    def build_conv_block(self, dim, padding_type, norm_layer, use_dropout, use_bias):
        """Construct a convolutional block.

        Parameters:
            dim (int)           -- the number of channels in the conv layer.
            padding_type (str)  -- the name of padding layer: reflect | replicate | zero
            norm_layer          -- normalization layer
            use_dropout (bool)  -- if use dropout layers.
            use_bias (bool)     -- if the conv layer uses bias or not

        Returns a conv block (with a conv layer, a normalization layer, and a non-linearity layer (ReLU))
        """
        conv_block = []
        p = 0
        if padding_type == 'reflect':
            conv_block += [nn.ReflectionPad2d(1)]
        elif padding_type == 'replicate':
            conv_block += [nn.ReplicationPad2d(1)]
        elif padding_type == 'zero':
            p = 1
        else:
            raise NotImplementedError('padding [%s] is not implemented' % padding_type)

        conv_block += [nn.Conv2d(dim, dim, kernel_size=3, padding=p, bias=use_bias), norm_layer(dim), nn.ReLU(True)]
        if use_dropout:
            conv_block += [nn.Dropout(0.5)]

        p = 0
        if padding_type == 'reflect':
            conv_block += [nn.ReflectionPad2d(1)]
        elif padding_type == 'replicate':
            conv_block += [nn.ReplicationPad2d(1)]
        elif padding_type == 'zero':
            p = 1
        else:
            raise NotImplementedError('padding [%s] is not implemented' % padding_type)
        conv_block += [nn.Conv2d(dim, dim, kernel_size=3, padding=p, bias=use_bias), norm_layer(dim)]

        return nn.Sequential(*conv_block)

    def forward(self, x):
        """Forward function (with skip connections)"""
        out = x + self.conv_block(x)  # add skip connections
        return out


class SrResnetGenerator(nn.Module):
    """
    Resnet-based AutoEncoder
    """

    def __init__(self, input_nc, output_nc, ngf=64, norm_layer=nn.BatchNorm2d, use_dropout=False, n_blocks=6,
                 padding_type='reflect'):
        """Construct a Resnet-based generator

        Parameters:
            input_modal(int)    -- the number of channels in input modal
            input_nc (int)      -- the number of channels in input images
            output_nc (int)     -- the number of channels in output images
            ngf (int)           -- the number of filters in the last conv layer
            norm_layer          -- normalization layer
            use_dropout (bool)  -- if use dropout layers
            n_blocks (int)      -- the number of ResNet blocks
            padding_type (str)  -- the name of padding layer in conv layers: reflect | replicate | zero
        """
        assert (n_blocks >= 0)
        super(SrResnetGenerator, self).__init__()
        if type(norm_layer) == functools.partial:
            use_bias = norm_layer.func == nn.InstanceNorm2d
        else:
            use_bias = norm_layer == nn.InstanceNorm2d

        n_downsampling = 2
        self.n_downsampling = n_downsampling

        model = [nn.ReflectionPad2d(3),
                 nn.Conv2d(input_nc, ngf, kernel_size=7, padding=0, bias=use_bias),
                 norm_layer(ngf),
                 nn.ReLU(True)]
        self.add_module('encoder_0', nn.Sequential(*model))
        for i in range(n_downsampling):  # add downsampling layers
            mult = 2 ** i
            model = [nn.Conv2d(ngf * mult, ngf * mult * 2, kernel_size=3, stride=2, padding=1, bias=use_bias),
                     norm_layer(ngf * mult * 2),
                     nn.ReLU(True)]
            self.add_module('encoder_{}'.format(i + 1), nn.Sequential(*model))

        decoder = []
        mult = 2 ** n_downsampling
        for i in range(n_blocks):  # add ResNet blocks
            decoder += [
                ResnetBlock(ngf * mult, padding_type=padding_type, norm_layer=norm_layer, use_dropout=use_dropout,
                            use_bias=use_bias)]

        for i in range(n_downsampling):  # add upsampling layers
            mult = 2 ** (n_downsampling - i)
            decoder += [nn.ConvTranspose2d(ngf * mult, int(ngf * mult / 2),
                                           kernel_size=3, stride=2,
                                           padding=1, output_padding=1,
                                           bias=use_bias),
                        norm_layer(int(ngf * mult / 2)),
                        nn.ReLU(True)]
        decoder += [nn.ReflectionPad2d(3)]
        decoder += [nn.Conv2d(ngf, output_nc, kernel_size=7, padding=0)]
        decoder += [nn.Tanh()]
        self.decoder = nn.Sequential(*decoder)

    def forward(self, x):
        """Standard forward"""
        for i in range(self.n_downsampling + 1):
            x = self.__getattr__('encoder_{}'.format(i))(x)
        out = self.decoder(x)
        return out

    def get_features(self, x):
        """Standard forward"""
        feature_list = []
        for i in range(self.n_downsampling + 1):
            x = self.__getattr__('encoder_{}'.format(i))(x)
            feature_list.append(x)
        return tuple(feature_list)
    
class SingleModalAttetionLayer(nn.Module):
    def __init__(self, channel, reduction=16):
        super(SingleModalAttetionLayer, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x + x * y.expand_as(x)

class MultiModalAttetionLayer(nn.Module):
    def __init__(self, modal_num=3, input_size=64, reduction=16):
        super(MultiModalAttetionLayer, self).__init__()
        self.modal_num = modal_num
        input_channel = input_size**2 * modal_num

        self.fc = nn.Sequential(
            nn.Linear(input_channel, input_channel//reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(input_channel//reduction, modal_num, bias=False),
            nn.Sigmoid()
        )
        self.sm = nn.Softmax(dim=2)
        self.l1 = nn.Linear(256 * 3, 256)

    def forward(self, feature_list):
        b, c, h, w = feature_list[0].size()     
        px = [x.view(b, c, -1) for x in feature_list]
        px = torch.cat(px, dim=-1)
        attention = self.fc(px)
        attention = self.sm(attention)
        attention = torch.transpose(attention, 1, 2)

        x = torch.stack(feature_list, dim=1)
        out = x * attention[:, :, :, None, None]
        out = torch.sum(out, dim=1)

        for i in range(len(feature_list)):
            feature_list[i] = feature_list[i] * 0.9 + out * 0.1

        return torch.cat(feature_list, dim=1)

class MultiHeadResnetGenerator(nn.Module):
    """Resnet-based Multi-Head Generator"""

    def __init__(self, n_input_modal, input_nc, output_nc, ngf=64, norm_layer=nn.BatchNorm2d, attention_type=['multi_modal_attention', 'single_modal_attention'], 
                 use_dropout=False, n_blocks=6, padding_type='reflect'):
        """Construct a Resnet-based generator

        Parameters:
            n_input_modal(int)  -- the number of input modal
            input_nc (int)      -- the number of channels in input images
            output_nc (int)     -- the number of channels in output images
            ngf (int)           -- the number of filters in the last conv layer
            norm_layer          -- normalization layer
            use_dropout (bool)  -- if use dropout layers
            n_blocks (int)      -- the number of ResNet blocks
            padding_type (str)  -- the name of padding layer in conv layers: reflect | replicate | zero
        """
        assert (n_blocks >= 0)
        self.attention_type = attention_type  # ['multi_modal_attention', 'single_modal_attention']
        if 'single_modal_attention' in self.attention_type:
            print('using single modal attention')
        if 'multi_modal_attention' in self.attention_type:
            print('using multi modal attention')
        super(MultiHeadResnetGenerator, self).__init__()
        if type(norm_layer) == functools.partial:
            use_bias = norm_layer.func == nn.InstanceNorm2d
        else:
            use_bias = norm_layer == nn.InstanceNorm2d

        self.n_input_modal = n_input_modal
        n_downsampling = 2
        self.n_downsampling = n_downsampling

        for encoder_idx in range(n_input_modal):
            model = [nn.ReflectionPad2d(3),
                     nn.Conv2d(input_nc, ngf, kernel_size=7, padding=0, bias=use_bias),
                     norm_layer(ngf),
                     nn.ReLU(True)]
            self.add_module('encoder_{}_0'.format(encoder_idx), nn.Sequential(*model))

            for i in range(n_downsampling):  # add downsampling layers
                mult = 2 ** i
                model = [nn.Conv2d(ngf * mult, ngf * mult * 2, kernel_size=3, stride=2, padding=1, bias=use_bias),
                         norm_layer(ngf * mult * 2),
                         nn.ReLU(True)]

                if 'single_modal_attention' in self.attention_type:
                    model.append(SingleModalAttetionLayer(ngf * mult * 2))
                self.add_module('encoder_{}_{}'.format(encoder_idx, i + 1), nn.Sequential(*model))

        if 'multi_modal_attention' in self.attention_type:
            self.multi_modal_attention = MultiModalAttetionLayer(n_input_modal)
        self.dim_reduce_conv = nn.Conv2d(ngf * 4 * n_input_modal, ngf * 4, kernel_size=1)
        self.relu = nn.ReLU(True)

        decoder = []
        mult = 2 ** n_downsampling
        for i in range(n_blocks):  # add ResNet blocks
            decoder += [
                ResnetBlock(ngf * mult, padding_type=padding_type, norm_layer=norm_layer, use_dropout=use_dropout,
                            use_bias=use_bias)]

        for i in range(n_downsampling):  # add upsampling layers
            mult = 2 ** (n_downsampling - i)
            decoder += [nn.ConvTranspose2d(ngf * mult, int(ngf * mult / 2),
                                           kernel_size=3, stride=2,
                                           padding=1, output_padding=1,
                                           bias=use_bias),
                        norm_layer(int(ngf * mult / 2)),
                        nn.ReLU(True)]
        decoder += [nn.ReflectionPad2d(3)]
        decoder += [nn.Conv2d(ngf, output_nc, kernel_size=7, padding=0)]
        decoder += [nn.Tanh()]
        self.decoder = nn.Sequential(*decoder)


    def forward(self, input, train=False):
        """Standard forward"""
        inputs = torch.chunk(input, self.n_input_modal, dim=1)
        encoder_features = []

        for i in range(self.n_input_modal):
            encoder_features.append([])
            x = inputs[i]
            for j in range(self.n_downsampling + 1):
                x = self.__getattr__('encoder_{}_{}'.format(i, j))(x)
                encoder_features[-1].append(x)
        modal_features = [f[-1] for f in encoder_features]

        if 'multi_modal_attention' in self.attention_type:
            features = self.multi_modal_attention(modal_features)
        else:
            features = torch.cat(modal_features, dim=1)

        fused_features = self.dim_reduce_conv(features)
        fused_features = self.relu(fused_features)

        out = self.decoder(fused_features)

        if train:
            return out, encoder_features, fused_features
        else:
            return out

    def get_features(self, input):
        inputs = torch.chunk(input, self.n_input_modal, dim=1)
        encoder_features = []
        for i in range(self.n_input_modal):
            encoder_features.append([])
            x = inputs[i]
            for j in range(self.n_downsampling + 1):
                x = self.__getattr__('encoder_{}_{}'.format(i, j))(x)
                encoder_features[-1].append(x)
        modal_features = [f[-1] for f in encoder_features]
        if 'multi_modal_attention' in self.attention_type:
            features = self.multi_modal_attention(modal_features)
        else:
            features = None
        return modal_features, features