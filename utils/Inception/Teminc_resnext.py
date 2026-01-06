import torch
from torch import nn
import os
import sys

from torchsummary import summary

current_path = os.path.abspath(os.path.dirname(__file__))
rootPath = os.path.split(current_path)[0]
sys.path.append(current_path)
sys.path.append(rootPath)

from utils.util import Conv2dWithConstraint



# %%
class TemporalResNeXt(nn.Module):
    def __init__(self, in_chan=32, kerSizes=[3, 5, 7], groups=4, bottleneck_width=4, out_chan=32, bias=False,
                 max_norm=1.):
        '''
        多尺度 ResNeXt 模块设计:
        - 1x1卷积降维
        - 不同卷积核的分组卷积
        - 1x1卷积恢复通道数
        '''
        super(TemporalResNeXt, self).__init__()

        # 1x1卷积进行降维
        self.bottleneck = Conv2dWithConstraint(
            in_channels=in_chan,
            out_channels=groups * bottleneck_width,  # 降维
            kernel_size=1,
            stride=1,
            bias=bias,
            max_norm=max_norm
        )

        # 使用不同的卷积核进行分组卷积，多尺度
        self.group_convs = nn.ModuleList([
            Conv2dWithConstraint(
                in_channels=groups * bottleneck_width,  # 降维后的通道数
                out_channels=groups * bottleneck_width,
                kernel_size=(1, kerSize),
                stride=1,
                padding='same',  # 保证输出尺寸不变
                groups=groups,  # 分组卷积
                bias=bias,
                max_norm=max_norm
            ) for kerSize in kerSizes
        ])

        # 1x1卷积恢复通道数
        self.conv1x1_expand = Conv2dWithConstraint(
            in_channels=groups * bottleneck_width * len(kerSizes),  # 拼接后的通道数
            out_channels=out_chan,
            kernel_size=1,
            stride=1,
            bias=bias,
            max_norm=max_norm
        )

        if in_chan != out_chan:
            self.shortcut = Conv2dWithConstraint(
                in_channels=in_chan,
                out_channels=out_chan,
                kernel_size=1,
                stride=1,
                bias=bias,
                max_norm=max_norm
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        residual = x
        # 降维
        x = self.bottleneck(x)

        # 多尺度分组卷积
        out_groups = [conv(x) for conv in self.group_convs]

        # 拼接不同卷积核的输出
        out = torch.cat(out_groups, dim=1)

        # 恢复通道数
        out = self.conv1x1_expand(out)
        residual = self.shortcut(residual)
        out+=residual

        return out


# 测试
if __name__ == "__main__":
    batch_size = 32
    in_channels = 32
    eeg_channels = 1  # 你提到的输入格式为 (b, 32, 1, 128)
    seq_length = 128


    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 模型实例化
    model = TemporalResNeXt(in_chan=in_channels, out_chan=32, groups=4).to(device)

    # 打印模型信息
    summary(model, (in_channels, eeg_channels, seq_length))

    # 创建一个随机输入
    input_tensor = torch.randn(batch_size, in_channels, eeg_channels, seq_length).to(device)

    # 前向传播
    output = model(input_tensor)

    print('Output shape:', output.shape)

