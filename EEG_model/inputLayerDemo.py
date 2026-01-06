import torch
import torch.nn as nn

class InputLayer(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super(InputLayer, self).__init__()
        self.conv2d = nn.Conv2d(in_channels=in_channels, out_channels=out_channels,
                                kernel_size=kernel_size, stride=stride, padding=padding)
        self.bn = nn.BatchNorm2d(out_channels)
        self.elu = nn.ELU(inplace=False)

    def forward(self, x):
        x = self.conv2d(x)  # 2D卷积
        x = self.bn(x)  # 批量归一化
        x = self.elu(x)  # 激活函数
        x = x.permute(0,2,1,3)
        return x

