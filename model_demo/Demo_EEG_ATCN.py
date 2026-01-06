import os
import sys
import torch
import torch.nn as nn
import numpy as np
from torch.utils.tensorboard import SummaryWriter
from torchinfo import summary
from torchstat import stat

from utils.Attention.DepthAttention import EEGDepthAttention
from utils.Attention.sk_attention1d import SKAttention1D
from utils.Inception.Teminc_resnext import TemporalResNeXt
from utils.Inception.temporal_incept import WT_TemporalInception

current_path = os.path.abspath(os.path.dirname(__file__))
rootPath = os.path.split(current_path)[0]
sys.path.append(current_path)
sys.path.append(rootPath)
sys.path.append(os.path.join(current_path, 'utils'))

from utils.TemInc_util import TemporalInception
from utils.CNNMHAS_util import CNNAttention
from utils.util import Conv2dWithConstraint, LinearWithConstraint, VarPoold
from utils.BandFilterConv.data_utils import filterBank
from utils.TCN_util_SD import TemporalConvNet

"""

"""


# %%
class EEG_Atcn(nn.Module):
    def __init__(self, eeg_chans=22, samples=1024,
                 kerSize=32, kerSize_Tem=4, F1=16, D=2, poolSize1=8, poolSize2=8,
                 heads_num=8, head_dim=8, num_bands=5,
                 tcn_filters=32, tcn_kernelSize=4,
                 dropout_dep=0.1, dropout_temp=0.3, dropout_atten=0.3, dropout_tcn=0.3,
                 n_classes=4, device='cpu', depth=9):
        super(EEG_Atcn, self).__init__()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device
        self.F2 = F1 * D

        # ============================= EEGINC exp_model =============================

        self.temp_conv = Conv2dWithConstraint(  # Conv2dWithConstraint( # sincConv
                in_channels=1,
                out_channels=F1,
                kernel_size=(1, kerSize),
                stride=1,
                padding='same',
                bias=False,
                max_norm=.5
        )
        # self.temp_conv = Conv2dWithConstraint(  # Conv2dWithConstraint( # sincConv
        #         in_channels=depth,
        #         out_channels=F1,
        #         kernel_size=(1, kerSize),
        #         stride=1,
        #         padding='same',
        #         bias=False,
        #         max_norm=.5
        # )

        # 在时间维度上卷积提取特征（B,F1,C,T)
        self.bn = nn.BatchNorm2d(num_features=F1)  # bn_sinc

        self.conv_depth = Conv2dWithConstraint(
            in_channels=F1,
            out_channels=self.F2,
            kernel_size=(eeg_chans, 1),
            stride=1,
            groups=F1,
            padding='valid',
            bias=False,
            max_norm=.5
        )
        # 通过将groups=F1,使每个通道有独立的卷积核，卷积核大小为（channels,1)宽度覆盖了所有的 EEG 通道。每个卷积核会处理所有 EEG 通道的数据。
        # 深度卷积 out:(batch_size, F1 * D, 1, samples),EEG通道特征独立整合，后续在时间维度处理特征，不需要关注EEG通道维度

        self.bn_depth = nn.BatchNorm2d(num_features=self.F2)
        self.act_depth = nn.ELU()  # inplace=True
        self.avgpool_depth = nn.AvgPool2d(
            kernel_size=(1, poolSize1),
            stride=(1, poolSize1)
        )
        # 在这里的池化层就将采样率降低为32hz，通过（1，8）的卷积核，步长为（1，8）
        # 在时间维度上使用poolsize1与步长poolsize1 进行池化，空间维度不变，后面的池化层同理，两次降采样保留重要的时间特征
        self.drop_depth = nn.Dropout(p=dropout_dep)

        # self.incept_temp = WT_TemporalInception(
        #     in_chan=self.F2,
        #     kerSize_1=(1, kerSize_Tem * 4),
        #     kerSize_2=(1, kerSize_Tem * 2),
        #     kerSize_3=(1, kerSize_Tem),
        #     kerStr=1,
        #     out_chan=self.F2 // 4,
        #     pool_ker=(1, 3),
        #     pool_str=1,
        #     bias=False,
        #     max_norm=.5
        # )

        self.bn_temp = nn.BatchNorm2d(num_features=self.F2)
        self.act_temp = nn.ELU()
        self.avgpool_temp = nn.AvgPool2d(
            kernel_size=(1, poolSize2),
            # 在时间维度上使用8个时间步长进行池化
            stride=(1, poolSize2)
            # 每次移动8个时间步长，时间步减少为原来的1/8，采样率降低为4hz
        )
        self.drop_temp = nn.Dropout(p=dropout_temp)

        self.pointConv = Conv2dWithConstraint(
            in_channels=self.F2,
            out_channels=self.F2,
            kernel_size=1,
            stride=1,
            padding='same',
            bias=False,
            max_norm=.5
        )

        # ============================= Decision Fusion exp_model =============================
        self.flatten_eeg = nn.Flatten()
        self.liner_eeg = LinearWithConstraint(
            in_features=self.F2 * (samples // poolSize1 // poolSize2),
            out_features=n_classes,
            max_norm=.5,
            bias=True
        )

        # ============================= MSA exp_model =============================
        self.layerNorm = nn.LayerNorm(
            normalized_shape=(samples // poolSize1 // poolSize2),
            eps=1e-6
        )
        # self.cnnMSA = CNNAttention(
        #     dim=self.F2,
        #     heads=heads_num,
        #     dim_head=head_dim,
        #     keral_size=3,
        #     patch_height=1,
        #     patch_width=(samples // poolSize1 // poolSize2),
        #     dropout=dropout_atten,
        #     max_norm1=.5,
        #     max_norm2=.5,
        #     device=device,
        #     groups=True
        # )

        # ============================= SK spatial Attention =============================
        self.sk_attention = SKAttention1D(
            channel=self.F2,
            kernels=[1, 3, 5, 7],
            reduction=8,
            group=self.F2,
            L=self.F2
        )

        # # ============================= EEGdepthAttention =============================
        # self.depthAttention = EEGDepthAttention(
        #     C=self.F2,
        #     W=(samples // poolSize1 // poolSize2),
        #     k=7
        # )

        # ============================= TCN exp_model =============================
        self.tcn_block = TemporalConvNet(
            num_inputs=self.F2 * 2,
            num_channels=[tcn_filters * 2, tcn_filters * 2],
            kernel_size=tcn_kernelSize,
            dropout=dropout_tcn,
            bias=False,
            WeightNorm=True,
            group=True,
            max_norm=.5
        )

        # ============================= Decision Fusion exp_model =============================
        self.flatten_tcn = nn.Flatten()
        self.liner_tcn = LinearWithConstraint(
            in_features=tcn_filters * 2,
            out_features=n_classes,
            max_norm=.5,
            bias=True
        )

        # ============================= Faeture Fusion exp_model EEG TCN =============================
        # self.flatten_fusion = nn.Flatten()
        # self.liner_fusion = LinearWithConstraint(
        #     in_features  = self.F2*((samples//poolSize1//poolSize2)*1+1),
        #     out_features = n_classes,
        #     max_norm     = .5,
        #     bias         = True
        # )

        # ============================= Decision Fusion exp_model =============================
        self.beta = nn.Parameter(torch.randn(1, requires_grad=True))
        # beta 是一个可学习的参数，训练自动调整，优化最佳融合比例
        self.beta_sigmoid = nn.Sigmoid()
        self.softmax = nn.Softmax(dim=-1)
        self.writer = SummaryWriter('runs/DTNet_Stablenet')

    # def forward(self, x):
    #     if len(x.shape) != 4:
    #         x = torch.unsqueeze(x, 1)
    #     x = x.to(self.device)
    #
    #     # ============================= EEGINC exp_model =============================
    #     x = torch.einsum('bdcw, hdc->bhcw', x, self.channel_weight)  # 通道加权
    #     # print(x.shape)
    #     x = self.temp_conv(x)
    #     x = self.bn(x)
    #     x = self.conv_depth(x)
    #     x = self.drop_depth(self.avgpool_depth(self.act_depth(self.bn_depth(x))))
    #     x = self.incept_temp(x)
    #     x = self.drop_temp(self.avgpool_temp(self.act_temp(self.bn_temp(x))))  # (batch, F1*D, 1, 15)
    #
    #     eegFeatures = x
    #
    #     # ============================= Decision Fusion exp_model =============================
    #     # eeg_out = self.liner_eeg(self.flatten_eeg(x))
    #
    #     # ============================= MSA exp_model =============================
    #
    #     # x = self.layerNorm(x)
    #     # x = self.cnnMSA(x)
    #     # msaFatures = x
    #     # x = self.depthAttention(x)
    #
    #     x = self.sk_attention(torch.squeeze(x, dim=2))
    #     x = torch.unsqueeze(x, dim=2)
    #     attFeature = x
    #
    #     # ============================= Feature Fusion exp_model =============================
    #     fusionFeature = torch.cat((eegFeatures, attFeature), dim=1)
    #     # 特征融合，eeg inception和cosCNNMSA的输出拼接，两个（B,32，1，T)拼接
    #
    #     # ============================= TCN exp_model =============================
    #     x = torch.squeeze(fusionFeature, dim=2)  # (batch, F1*D, 15)
    #     x = self.tcn_block(x)
    #     x = x[:, :, -1]  # 提取最后一个时间步的所有通道特征
    #     tcnFeature = x  # (batch, F1*D)
    #     # 考虑在tcn输出后添加BN归一化，减轻过拟合
    #     # tcnFeature = self.bn_tcn(tcnFeature)  # Apply BN, shape: (B, 64)
    #     # ============================= Decision Fusion exp_model =============================
    #     tcn_out = self.liner_tcn(self.flatten_tcn(tcnFeature))
    #     output = tcn_out
    #     # ============================= Decision Fusion exp_model =============================
    #     # fusionDecision = self.beta_sigmoid(self.beta) * eeg_out + (1 - self.beta_sigmoid(self.beta)) * tcn_out
    #     # return output, tcnFeature
    #     return output

    def forward(self, x):
        if len(x.shape) != 4:
            x = torch.unsqueeze(x, 1)
        x = x.to(self.device)

        # # EEGINC exp_model
        # x = torch.einsum('bdcw, hdc->bhcw', x, self.channel_weight)  # 通道加权
        x = self.temp_conv(x)
        x = self.bn(x)
        x = self.conv_depth(x)
        x = self.drop_depth(self.avgpool_depth(self.act_depth(self.bn_depth(x))))
        # x = self.resNext_temp(x)
        x = self.pointConv(x)
        x = self.drop_temp(self.avgpool_temp(self.act_temp(self.bn_temp(x))))  # (batch, F1*D, 1, 15)

        eegFeatures = x
        # pointfusion = self.pointConv(self.average_pooling(x))
        # pointfusion = pointfusion.view(pointfusion.size(0), -1)

        # Feature Fusion
        x = self.sk_attention(torch.squeeze(x, dim=2))
        x = torch.unsqueeze(x, dim=2)
        attFeature = x
        fusionFeature = torch.cat((eegFeatures, attFeature), dim=1)

        # TCN exp_model
        x = torch.squeeze(fusionFeature, dim=2)  # (batch, F1*D, 15)
        x = self.tcn_block(x)  # 目标层，可以在此处获取 Grad-CAM
        tcnfeature = x
        x = x[:, :, -1]  # 提取最后一个时间步的所有通道特征
        tcnFeature = x  # (batch, F1*D)

        # Decision Fusion exp_model
        tcn_out = self.liner_tcn(self.flatten_tcn(tcnFeature))
        # fusionDecision = self.beta_sigmoid(self.beta) * pointfusion + (1 - self.beta_sigmoid(self.beta)) * tcnFeature
        output = tcn_out

        # return output, tcnfeature  # 返回输出和特征图（中间层激活图）
        return output


# %%
# ###============================ Initialization parameters ============================###
# channels = 18
# samples = 1024
# batch_size = 32
#

###============================ main function ============================###
# def main():
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     input = torch.randn(batch_size, channels, samples).to(device)
#     exp_model = DTNet_bandConv(eeg_chans=18, n_classes=2).to(device)
#     out = exp_model(input)
#     print('===============================================================')
#     print('out', out.shape)
#     # print('attention_scores', attention_scores.shape)
#     print('exp_model', exp_model)
#     # summary(exp_model=exp_model, input_size=(1,1,channels,samples), device="cpu")
#     # stat(exp_model, (1, channels, samples))
#
#
# if __name__ == "__main__":
#     main()
if __name__ == "__main__":
    batch_size = 64
    net = EEG_Atcn(eeg_chans=22, n_classes=2).cuda()
    summary(net, (batch_size, 22, 1024))
