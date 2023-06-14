import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.layers import trunc_normal_

class ResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size=3):
        super().__init__()

        self.out_channels = out_channels
        self.in_channels = in_channels

        padding = (kernel_size - 1)//2

        self.conv1 = nn.Conv2d(in_channels=self.in_channels,
                            out_channels=self.out_channels,
                            kernel_size=kernel_size,
                            stride=1,
                            padding=padding)

        self.conv2 = nn.Conv2d(in_channels=self.out_channels,
                            out_channels=self.out_channels,
                            kernel_size=kernel_size,
                            stride=1,
                            padding=padding)

        self.conv3 = nn.Conv2d(in_channels=self.out_channels,
                            out_channels=self.out_channels,
                            kernel_size=kernel_size,
                            stride=1,
                            padding=padding)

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
            x = F.pad(x, (0, 0, 0, 0, 0, self.out_channels - self.in_channels))

        x = torch.add(x, x_hat)

        x = F.elu(x)
        x = self.maxpool(x)

        return x

class ResNet(nn.Module):
    """Sonicom convolutional neural network 3.
    Adaption of the CNN-Reg model used in 
    Y. Zhou, H. Jiang and V. K. Ithapu,
    "On the Predictability of HRTFs From Ear Shapes Using Deep Networks," 
    ICASSP 2021 - 2021 IEEE International Conference on Acoustics,
    Speech and Signal Processing (ICASSP), 2021, 
    pp. 441-445, doi: 10.1109/ICASSP39728.2021.9414042., cf. Figure 1a
    (w/ images instead of voxelised ear meshes)
    """

    def __init__(self, num_classes, in_channels, out_channels, kernel_size=3, head_init_scale=1., init_weights=True):
        super().__init__()
        
        self.blocks = nn.ModuleList(
            [
                ResidualBlock(
                            in_channels=in_channels,
                            out_channels=out_channels,
                            kernel_size=kernel_size
                        ),
                ResidualBlock(
                            in_channels=out_channels,
                            out_channels=out_channels*2,
                            kernel_size=kernel_size
                        ),
                ResidualBlock(
                            in_channels=out_channels*2,
                            out_channels=out_channels*4,
                            kernel_size=kernel_size
                        ),
                ResidualBlock(
                            in_channels=out_channels*4,
                            out_channels=out_channels*16,
                            kernel_size=kernel_size
                        )
            ]
        )

        # num_chan*16 x 1 x 1
        self.avg = nn.AdaptiveAvgPool2d(1)
            
        self.fc = nn.Linear(in_features=out_channels*16, out_features=num_classes)

        if init_weights:
            self.apply(self._init_weights)
            self.fc.weight.data.mul_(head_init_scale)
            self.fc.bias.data.mul_(head_init_scale)

    def _init_weights(self, m):
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            trunc_normal_(m.weight, std=.02)
            nn.init.constant_(m.bias, 0)

    def forward(self, x):
        for block in self.blocks:
            x = block(x)

        x = self.avg(x)
        x = torch.flatten(x, start_dim=1, end_dim=-1)
        x = self.fc(x)
        return x
    