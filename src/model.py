import torch
import torch.nn as nn
import torch.nn.functional as F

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

    def __init__(self,cnn3_args):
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
