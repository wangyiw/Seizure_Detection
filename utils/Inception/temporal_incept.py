
import os
import sys

from torchinfo import summary

from utils.Inception.WTConv import WTConv2d

current_path = os.path.abspath(os.path.dirname(__file__))
rootPath = os.path.split(current_path)[0]
sys.path.append(current_path)
sys.path.append(rootPath)

import torch
from torch import nn
from utils.util import Conv2dWithConstraint



#%%
class WT_TemporalInception(nn.Module):
    def __init__(self, in_chan=1, kerSize_1=(1,3), kerSize_2=(1,5), kerSize_3=(1,7),
                 kerStr=1, out_chan=4, pool_ker=(1,3), pool_str=1, bias=False, max_norm=1., point_fusion=True):
        '''
        DS Inception模块的实现代码,eegDS 的最后一个模块组成
        conv1 conv2 conv3 使用不同的卷积核大小：多尺度时间特征
        max pooling + conv4: 下采样特征，通过一个1*1卷积层来减少通道数
        point conv 四个路径的特征并行连接，通过1*1卷积层进行融合

        '''
        super(WT_TemporalInception, self).__init__()
        self.point_fusion = point_fusion
        self.WTConv = WTConv2d(
            in_channels=in_chan,
            out_channels=in_chan
        )

        self.conv1 = Conv2dWithConstraint(
            in_channels=in_chan,
            out_channels=out_chan,
            kernel_size=kerSize_1,
            stride=kerStr,
            padding='same',
            groups=out_chan,
            bias=bias,
            max_norm=max_norm
        )

        self.conv2 = Conv2dWithConstraint(
            in_channels=in_chan,
            out_channels=out_chan,
            kernel_size=kerSize_2,
            stride=kerStr,
            padding='same',
            groups=out_chan,
            bias=bias,
            max_norm=max_norm
        )

        self.conv3 = Conv2dWithConstraint(
            in_channels=in_chan,
            out_channels=out_chan,
            kernel_size=kerSize_3,
            stride=kerStr,
            padding='same',
            groups=out_chan,
            bias=bias,
            max_norm=max_norm
        )

        self.pool4 = nn.MaxPool2d(
            kernel_size=pool_ker,
            stride=pool_str,
            padding=(round(pool_ker[0]/2+0.1)-1,round(pool_ker[1]/2+0.1)-1)
        )
        self.conv4 = Conv2dWithConstraint(
            in_channels=in_chan,
            out_channels=out_chan,
            kernel_size=1,
            stride=1,
            bias=bias,
            max_norm=max_norm
        )

        if point_fusion:
            self.point_conv = Conv2dWithConstraint(
                in_channels =in_chan,
                out_channels=in_chan,
                kernel_size =1,
                stride      =1,
                bias        =False
            )

    def forward(self, x):
        p1 = self.conv1(x)
        p2 = self.conv2(x)
        p3 = self.conv3(x)
        p4 = self.conv4(self.pool4(x))
        out = torch.cat((p1,p2,p3,p4), dim=1)
        if self.point_fusion:
            out = self.point_conv(out)
        return out

if __name__ == "__main__":
    batch_size = 32
    in_channels = 32
    eeg_channels = 1  # 你提到的输入格式为 (b, 32, 1, 128)
    seq_length = 128


    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 模型实例化
    model = WT_TemporalInception(in_chan=in_channels, out_chan=32).to(device)

    # 打印模型信息
    summary(model, (in_channels, eeg_channels, seq_length))

    # 创建一个随机输入
    input_tensor = torch.randn(batch_size, in_channels, eeg_channels, seq_length).to(device)

    # 前向传播
    output = model(input_tensor)

    print('Output shape:', output.shape)
