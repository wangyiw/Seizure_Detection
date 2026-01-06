
import os
import sys

current_path = os.path.abspath(os.path.dirname(__file__))
rootPath = os.path.split(current_path)[0]
sys.path.append(current_path)
sys.path.append(rootPath)

import torch
from torch import nn
from util import Conv2dWithConstraint



#%%
# class TemporalInception(nn.Module):
#     def __init__(self, in_chan=1, kerSize_1=(1,5), kerSize_2=(1,7), kerSize_3=(1,9),
#                  kerStr=1, out_chan=4, pool_ker=(1,3), pool_str=1, bias=False, max_norm=1., point_fusion=True):
#         '''
#         DS Inception模块的实现代码,eegDS 的最后一个模块组成
#         conv1 conv2 conv3 使用不同的卷积核大小：多尺度时间特征
#         max pooling + conv4: 下采样特征，通过一个1*1卷积层来减少通道数
#         point conv 四个路径的特征并行连接，通过1*1卷积层进行融合
#
#         '''
#         super(TemporalInception, self).__init__()
#         self.point_fusion = point_fusion
#
#         self.conv1 = Conv2dWithConstraint(
#             in_channels=in_chan,
#             out_channels=out_chan,
#             kernel_size=kerSize_1,
#             stride=kerStr,
#             padding='same',
#             groups=out_chan,
#             bias=bias,
#             max_norm=max_norm
#         )
#
#         self.conv2 = Conv2dWithConstraint(
#             in_channels=in_chan,
#             out_channels=out_chan,
#             kernel_size=kerSize_2,
#             stride=kerStr,
#             padding='same',
#             groups=out_chan,
#             bias=bias,
#             max_norm=max_norm
#         )
#
#         self.conv3 = Conv2dWithConstraint(
#             in_channels=in_chan,
#             out_channels=out_chan,
#             kernel_size=kerSize_3,
#             stride=kerStr,
#             padding='same',
#             groups=out_chan,
#             bias=bias,
#             max_norm=max_norm
#         )
#
#         self.pool4 = nn.MaxPool2d(
#             kernel_size=pool_ker,
#             stride=pool_str,
#             padding=(round(pool_ker[0]/2+0.1)-1,round(pool_ker[1]/2+0.1)-1)
#         )
#         self.conv4 = Conv2dWithConstraint(
#             in_channels=in_chan,
#             out_channels=out_chan,
#             kernel_size=1,
#             stride=1,
#             bias=bias,
#             max_norm=max_norm
#         )
#
#         if point_fusion:
#             self.point_conv = Conv2dWithConstraint(
#                 in_channels =in_chan,
#                 out_channels=in_chan,
#                 kernel_size =1,
#                 stride      =1,
#                 bias        =False
#             )
#
#     def forward(self, x):
#         p1 = self.conv1(x)
#         p2 = self.conv2(x)
#         p3 = self.conv3(x)
#         p4 = self.conv4(self.pool4(x))
#         out = torch.cat((p1,p2,p3,p4), dim=1)
#         if self.point_fusion:
#             out = self.point_conv(out)
#         return out



class TemporalInception(nn.Module):
    def __init__(self, in_chan=1, kerSize_1=(1, 5), kerSize_2=(1, 7), kerSize_3=(1, 9),
                 kerStr=1, out_chan=4, pool_ker=(1, 3), pool_str=1, bias=False, max_norm=1., point_fusion=True, bottleneck_out_chan=None):
        """
        DS Inception模块的实现代码,eegDS 的最后一个模块组成
        conv1 conv2 conv3 使用不同的卷积核大小：多尺度时间特征
        max pooling + conv4: 下采样特征，通过一个1*1卷积层来减少通道数
        point conv 四个路径的特征并行连接，通过1*1卷积层进行融合
        """
        super(TemporalInception, self).__init__()
        self.point_fusion = point_fusion
        self.bottleneck_out_chan = bottleneck_out_chan

        # 瓶颈层：用于减少通道数
        if bottleneck_out_chan:
            self.bottleneck = Conv2dWithConstraint(
                in_channels=in_chan,
                out_channels=bottleneck_out_chan,  # 压缩后的通道数
                kernel_size=1,
                stride=1,
                padding='same',
                bias=bias,
                max_norm=max_norm
            )
            self.bottleneck_out_chan = bottleneck_out_chan
        else:
            self.bottleneck = None
            self.bottleneck_out_chan = in_chan

        # 多尺度卷积分支
        self.conv1 = Conv2dWithConstraint(
            in_channels=self.bottleneck_out_chan,
            out_channels=out_chan,
            kernel_size=kerSize_1,
            stride=kerStr,
            padding='same',
            groups=out_chan,
            bias=bias,
            max_norm=max_norm
        )

        self.conv2 = Conv2dWithConstraint(
            in_channels=self.bottleneck_out_chan,
            out_channels=out_chan,
            kernel_size=kerSize_2,
            stride=kerStr,
            padding='same',
            groups=out_chan,
            bias=bias,
            max_norm=max_norm
        )

        self.conv3 = Conv2dWithConstraint(
            in_channels=self.bottleneck_out_chan,
            out_channels=out_chan,
            kernel_size=kerSize_3,
            stride=kerStr,
            padding='same',
            groups=out_chan,
            bias=bias,
            max_norm=max_norm
        )

        # 池化分支
        self.pool4 = nn.MaxPool2d(
            kernel_size=pool_ker,
            stride=pool_str,
            padding=(round(pool_ker[0] / 2 + 0.1) - 1, round(pool_ker[1] / 2 + 0.1) - 1)
        )
        self.conv4 = Conv2dWithConstraint(
            in_channels=self.bottleneck_out_chan,
            out_channels=out_chan,
            kernel_size=1,
            stride=1,
            bias=bias,
            max_norm=max_norm
        )

        # Pointwise convolution for fusion
        if point_fusion:
            self.point_conv = Conv2dWithConstraint(
                in_channels=4 * out_chan,
                out_channels=in_chan,
                kernel_size=1,
                stride=1,
                bias=False
            )

    def forward(self, x):

        res = x # Apply bottleneck if defined
        if self.bottleneck:
            x = self.bottleneck(x)

        # Multi-scale convolutions
        p1 = self.conv1(x)
        p2 = self.conv2(x)
        p3 = self.conv3(x)
        p4 = self.conv4(self.pool4(x))

        # Concatenate all branches
        out = torch.cat((p1, p2, p3, p4), dim=1)  # Concatenates along the channel dimension

        # Apply pointwise fusion if enabled
        if self.point_fusion:
            out = self.point_conv(out)

        return out + res

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

if __name__ == "__main__":
    batch_size = 8
    in_channels = 32
    input_tensor = torch.randn(batch_size, in_channels, 1, 16)

    model = TemporalInception(
        in_chan=32,
        kerSize_1=(1, 5),
        kerSize_2=(1, 7),
        kerSize_3=(1, 9),
        out_chan=8,
        bottleneck_out_chan=16,  # 设置瓶颈层通道数
        point_fusion=True
    )

    output = model(input_tensor)
    print(f"Total trainable parameters: {count_parameters(model):,}")
    print(f"Input shape: {input_tensor.shape}")
    print(f"Output shape: {output.shape}")
