import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.layers import trunc_normal_, DropPath

import pandas as plt
import numpy as pd

class ResidualBlock(nn.Module):
    """Residual Block

    if the number of input channels is not equal to the number of output channels,
    then the input is zero padded in the skip connection
    
    Args:
    -----
        in_channels (int): number of input channels
        out_channels (int): number of output channels   
    
    """

    def __init__(self, in_channels: int, out_channels: int):
        super(ResidualBlock, self).__init__()

        self.out_channels = out_channels
        self.in_channels = in_channels

        self.conv1 = nn.Conv2d(in_channels=self.in_channels,
                            out_channels=self.out_channels,
                            kernel_size=3,
                            stride=1,
                            padding=1)
        
        self.conv2 = nn.Conv2d(in_channels=self.out_channels,
                            out_channels=self.out_channels,
                            kernel_size=3,
                            stride=1,
                            padding=1)

        self.conv3 = nn.Conv2d(in_channels=self.out_channels,
                            out_channels=self.out_channels,
                            kernel_size=3,
                            stride=1,
                            padding=1)

        self.bn1 = nn.BatchNorm2d(self.out_channels)
        self.bn2 = nn.BatchNorm2d(self.out_channels)
        self.bn3 = nn.BatchNorm2d(self.out_channels)

        self.maxpool = nn.MaxPool2d(kernel_size=2,
                                stride=2,
                                padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        x_hat = F.elu(self.bn1(self.conv1(x)))
        x_hat = F.elu(self.bn2(self.conv2(x_hat)))
        x_hat = self.bn3(self.conv3(x_hat))

        if self.in_channels != self.out_channels:
            # TODO: search literature for padding strategy
            x = F.pad(x, (0, 0, 0, 0, 0, self.out_channels - self.in_channels))

        x = torch.add(x, x_hat)

        x = F.elu(x)
        x = self.maxpool(x)

        return x

class sonicom_cnn3_zhou2021(nn.Module):
    """Sonicom convolutional neural network 3.
    Adaption of the CNN-Reg model used in 
    Y. Zhou, H. Jiang and V. K. Ithapu, "On the Predictability of HRTFs From Ear Shapes Using Deep Networks," 
    ICASSP 2021 - 2021 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP), 2021, 
    pp. 441-445, doi: 10.1109/ICASSP39728.2021.9414042., cf. Figure 1a (w/ images instead of voxelised ear meshes)
    """

    def __init__(self,cnn3_args, head_init_scale=1.):
        super(sonicom_cnn3_zhou2021, self).__init__()

        csv_file = f'resources/{cnn3_args["estimate_params"]}.csv'
        num_ppm_params = len(plt.read_csv(csv_file, header=None).values)
        params_labels = pd.squeeze(plt.read_csv(csv_file, header=None).values)

        # D = img_size
        # num_chan x D/2 x D/2
        self.block1 = ResidualBlock(in_channels=cnn3_args['num_in_chan'], out_channels=cnn3_args['num_chan'])
        # num_chan*2 x D/4 x D/4
        self.block2 = ResidualBlock(in_channels=cnn3_args['num_chan'], out_channels=cnn3_args['num_chan']*2)
        # num_chan*4 x D/8 x D/8
        self.block3 = ResidualBlock(in_channels=cnn3_args['num_chan']*2, out_channels=cnn3_args['num_chan']*4)
        # num_chan*16 x D/16 x D/16
        self.block4 = ResidualBlock(in_channels=cnn3_args['num_chan']*4, out_channels=cnn3_args['num_chan']*16)

        # num_chan*16 x 1 x 1
        self.avg = nn.AdaptiveAvgPool2d(1)

        # num_ppm_params
        self.fc = nn.Linear(in_features=cnn3_args['num_chan']*16, out_features=num_ppm_params)
        
        if cnn3_args['init_weights']:
            self.apply(self._init_weights)
            self.fc.weight.data.mul_(head_init_scale)
            self.fc.bias.data.mul_(head_init_scale)
    
    
    def _init_weights(self, m):
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            trunc_normal_(m.weight, std=.02)
            nn.init.constant_(m.bias, 0)  


    def forward(self, x):

        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)

        x = self.avg(x)

        x = torch.flatten(x, start_dim=1, end_dim=-1)
        x = self.fc(x)

        return x

class sonicom_cnn3_zhou2021_ext(nn.Module):
    """Sonicom convolutional neural network 4.
    Adaption of the CNN-Reg model used in 
    Y. Zhou, H. Jiang and V. K. Ithapu, "On the Predictability of HRTFs From Ear Shapes Using Deep Networks," 
    ICASSP 2021 - 2021 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP), 2021, 
    pp. 441-445, doi: 10.1109/ICASSP39728.2021.9414042., cf. Figure 1a (w/ images instead of voxelised ear meshes)
    """

    def __init__(self,cnn3_args):
        super(sonicom_cnn3_zhou2021_ext, self).__init__()

        # D = img_size
        # num_chan x D/2 x D/2
        self.block1 = ResidualBlock(in_channels=cnn3_args['num_in_chan'], out_channels=cnn3_args['num_chan'])
        # num_chan*2 x D/4 x D/4
        self.block2 = ResidualBlock(in_channels=cnn3_args['num_chan'], out_channels=cnn3_args['num_chan']*2)
        # num_chan*4 x D/8 x D/8
        self.block3 = ResidualBlock(in_channels=cnn3_args['num_chan']*2, out_channels=cnn3_args['num_chan']*4)
        # num_chan*8 x D/16 x D/16
        self.block4 = ResidualBlock(in_channels=cnn3_args['num_chan']*4, out_channels=cnn3_args['num_chan']*8)
        # num_chan*16 x D/32 x D/32
        self.block5 = ResidualBlock(in_channels=cnn3_args['num_chan']*8, out_channels=cnn3_args['num_chan']*16)
        # num_chan*64 x D/64 x D/64
        self.block6 = ResidualBlock(in_channels=cnn3_args['num_chan']*16, out_channels=cnn3_args['num_chan']*64)

        # num_chan*64 x 1 x 1
        self.avg = nn.AdaptiveAvgPool2d(1)

        # num_ppm_params
        self.fc = nn.Linear(in_features=cnn3_args['num_chan']*64, out_features=cnn3_args['num_ppm_params'])
   
    def forward(self, x):

        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.block5(x)
        x = self.block6(x)

        x = self.avg(x)

        x = torch.flatten(x, start_dim=1, end_dim=-1)
        x = self.fc(x)

        return x

class LayerNorm(nn.Module):
    r""" LayerNorm that supports two data formats: channels_last (default) or channels_first. 
    The ordering of the dimensions in the inputs. channels_last corresponds to inputs with 
    shape (batch_size, height, width, channels) while channels_first corresponds to inputs 
    with shape (batch_size, channels, height, width).
    """
    def __init__(self, normalized_shape, eps=1e-6, data_format="channels_last"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        self.data_format = data_format
        if self.data_format not in ["channels_last", "channels_first"]:
            raise NotImplementedError 
        self.normalized_shape = (normalized_shape, )
    
    def forward(self, x):
        if self.data_format == "channels_last":
            return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        elif self.data_format == "channels_first":
            u = x.mean(1, keepdim=True)
            s = (x - u).pow(2).mean(1, keepdim=True)
            x = (x - u) / torch.sqrt(s + self.eps)
            x = self.weight[:, None, None] * x + self.bias[:, None, None]
            return x


class Block(nn.Module):
    r""" ConvNeXt Block. There are two equivalent implementations:
    (1) DwConv -> LayerNorm (channels_first) -> 1x1 Conv -> GELU -> 1x1 Conv; all in (N, C, H, W)
    (2) DwConv -> Permute to (N, H, W, C); LayerNorm (channels_last) -> Linear -> GELU -> Linear; Permute back
    We use (2) as we find it slightly faster in PyTorch
    
    Args:
        dim (int): Number of input channels.
        drop_path (float): Stochastic depth rate. Default: 0.0
        layer_scale_init_value (float): Init value for Layer Scale. Default: 1e-6.
    """
    def __init__(self, dim, drop_path=0., layer_scale_init_value=1e-6):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim) # depthwise conv
        self.norm = LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, 4 * dim) # pointwise/1x1 convs, implemented with linear layers
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.gamma = nn.Parameter(layer_scale_init_value * torch.ones((dim)), 
                                    requires_grad=True) if layer_scale_init_value > 0 else None
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x):
        input = x
        x = self.dwconv(x)
        x = x.permute(0, 2, 3, 1) # (N, C, H, W) -> (N, H, W, C)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        if self.gamma is not None:
            x = self.gamma * x
        x = x.permute(0, 3, 1, 2) # (N, H, W, C) -> (N, C, H, W)

        x = input + self.drop_path(x)
        return x



class ConvNeXt(nn.Module):
    r""" ConvNeXt
        A PyTorch impl of : `A ConvNet for the 2020s`  -
          https://arxiv.org/pdf/2201.03545.pdf  -- adapted to estimate PPM parameters
    Args:
    
    """
    def __init__(self, in_chans=25, num_ppm_params=144, 
                 depths=[3, 3, 9, 3], dims=[96, 192, 384, 768], drop_path_rate=0., 
                 layer_scale_init_value=1e-6, head_init_scale=1.,
                 ):
        super().__init__()

        self.downsample_layers = nn.ModuleList() # stem and 3 intermediate downsampling conv layers
        stem = nn.Sequential(
            nn.Conv2d(in_chans, dims[0], kernel_size=4, stride=4),
            LayerNorm(dims[0], eps=1e-6, data_format="channels_first")
        )
        self.downsample_layers.append(stem)
        for i in range(3):
            downsample_layer = nn.Sequential(
                    LayerNorm(dims[i], eps=1e-6, data_format="channels_first"),
                    nn.Conv2d(dims[i], dims[i+1], kernel_size=2, stride=2),
            )
            self.downsample_layers.append(downsample_layer)

        self.stages = nn.ModuleList() # 4 feature resolution stages, each consisting of multiple residual blocks
        dp_rates=[x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))] 
        cur = 0
        for i in range(4):
            stage = nn.Sequential(
                *[Block(dim=dims[i], drop_path=dp_rates[cur + j], 
                layer_scale_init_value=layer_scale_init_value) for j in range(depths[i])]
            )
            self.stages.append(stage)
            cur += depths[i]

        self.norm = nn.LayerNorm(dims[-1], eps=1e-6) # final norm layer
        self.head = nn.Linear(dims[-1], num_ppm_params)

        self.apply(self._init_weights)
        self.head.weight.data.mul_(head_init_scale)
        self.head.bias.data.mul_(head_init_scale)

    def _init_weights(self, m):
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            trunc_normal_(m.weight, std=.02)
            nn.init.constant_(m.bias, 0)

    def forward_features(self, x):
        for i in range(4):
            x = self.downsample_layers[i](x)
            x = self.stages[i](x)
        return self.norm(x.mean([-2, -1])) # global average pooling, (N, C, H, W) -> (N, C)

    def forward(self, x):
        x = self.forward_features(x)
        x = self.head(x)
        return x