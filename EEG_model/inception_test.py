import os
import sys
import torch
from torch import nn
from conv_util import Conv2dWithConstraint

current_path = os.path.abspath(os.path.dirname(__file__))
rootPath = os.path.split(current_path)[0]
sys.path.append(current_path)
sys.path.append(rootPath)


class TemporalInception(nn.Module):
    def __init__(self, in_chan=32, kerSize_1=(1, 3), kerSize_2=(1, 5), kerSize_3=(1, 7),
                 kerStr=1, out_chan=16, pool_ker=(1, 3), pool_str=1, bias=False, max_norm=1., point_fusion=True):
        '''
        DS Inception模块的实现代码,eegDS 的最后一个模块组成
        conv1 conv2 conv3 使用不同的卷积核大小：多尺度时间特征
        max pooling + conv4: 下采样特征，通过一个1*1卷积层来减少通道数
        point conv 四个路径的特征并行连接，通过1*1卷积层进行融合
        '''
        super(TemporalInception, self).__init__()
        self.point_fusion = point_fusion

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
            padding=(round(pool_ker[0] / 2 + 0.1) - 1, round(pool_ker[1] / 2 + 0.1) - 1)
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
                in_channels=4*out_chan,
                out_channels=4*out_chan,
                kernel_size=1,
                stride=1,
                bias=False
            )

    def forward(self, x):
        print(f"Input: {x.shape}")
        p1 = self.conv1(x)
        print(f"After conv1: {p1.shape}")
        p2 = self.conv2(x)
        print(f"After conv2: {p2.shape}")
        p3 = self.conv3(x)
        print(f"After conv3: {p3.shape}")
        p4 = self.conv4(self.pool4(x))
        print(f"After pool4 and conv4: {p4.shape}")
        out = torch.cat((p1, p2, p3, p4), dim=1)
        print(f"After concatenation: {out.shape}")
        if self.point_fusion:
            out = self.point_conv(out)
            print(f"After point_conv: {out.shape}")
        return out


# Test function
def test_temporal_inception():
    model = TemporalInception(in_chan=32, out_chan=16)
    input_data = torch.randn(32, 32, 18, 128)  # Input with shape [32, 32, 18, 128]
    output = model(input_data)
    print(f"Output: {output.shape}")


if __name__ == "__main__":
    test_temporal_inception()
