import os
import sys
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
from torchinfo import summary

from utils.Attention.sk_attention1d import SKAttention1D
from utils.TemInc_util import TemporalInception

current_path = os.path.abspath(os.path.dirname(__file__))
rootPath = os.path.split(current_path)[0]
sys.path.append(current_path)
sys.path.append(rootPath)
sys.path.append(os.path.join(current_path, 'utils'))

from utils.util import Conv2dWithConstraint, LinearWithConstraint
from utils.TCN_util_SD import TemporalConvNet

"""
不进行决策融合的消融
"""


# %%
class DTNet_Stablenet_dw(nn.Module):
    def __init__(self, eeg_chans=22, samples=1024,
                 kerSize=32, kerSize_Tem=4, F1=16, D=2, poolSize1=8, poolSize2=8,
                 tcn_filters=32, tcn_kernelSize=4,
                 dropout_dep=0.1, dropout_temp=0.3, dropout_atten=0.3, dropout_tcn=0.3,
                 n_classes=4, device='cpu', depth=9):
        super(DTNet_Stablenet_dw, self).__init__()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device
        self.F2 = F1 * D

        # ============================= EEGINC exp_model =============================
        self.channel_weight = nn.Parameter(torch.randn(depth, 1, eeg_chans), requires_grad=True)
        nn.init.xavier_uniform_(self.channel_weight.data)

        self.temp_conv = nn.Sequential(
            Conv2dWithConstraint(  # Conv2dWithConstraint( # sincConv
                in_channels=depth,
                out_channels=depth,
                kernel_size=(1, kerSize),
                stride=1,
                padding='same',
                bias=False,
                max_norm=.5
            ),
            Conv2dWithConstraint(
                in_channels=depth,
                out_channels=F1,
                kernel_size=1,
                stride=1,
                padding='same',
                bias=False,
                max_norm=.5
            )
        )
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
        self.bn_depth = nn.BatchNorm2d(num_features=self.F2)
        self.act_depth = nn.ELU()  # inplace=True
        self.avgpool_depth = nn.AvgPool2d(
            kernel_size=(1, poolSize1),
            stride=(1, poolSize1)
        )
        self.drop_depth = nn.Dropout(p=dropout_dep)

        self.incept_temp = TemporalInception(
            in_chan=self.F2,
            kerSize_1=(1, kerSize_Tem * 4),
            kerSize_2=(1, kerSize_Tem * 2),
            kerSize_3=(1, kerSize_Tem),
            kerStr=1,
            out_chan=self.F2 // 4,
            pool_ker=(1, 3),
            pool_str=1,
            bias=False,
            max_norm=.5
        )

        self.bn_temp = nn.BatchNorm2d(num_features=self.F2)
        self.act_temp = nn.ELU()
        self.avgpool_temp = nn.AvgPool2d(
            kernel_size=(1, poolSize2),
            # 在时间维度上使用8个时间步长进行池化
            stride=(1, poolSize2)
            # 每次移动8个时间步长，时间步减少为原来的1/8，采样率降低为4hz
        )
        self.drop_temp = nn.Dropout(p=dropout_temp)

        # ============================= Decision Fusion exp_model =============================
        self.flatten_eeg = nn.Flatten()
        self.liner_eeg = LinearWithConstraint(
            in_features=self.F2 * (samples // poolSize1 // poolSize2),
            out_features=n_classes,
            max_norm=.5,
            bias=True
        )

        # ============================= SK-1D spatial Attention =============================
        self.sk_attention = SKAttention1D(
            channel=self.F2,
            kernels=[1, 3, 5, 7],
            reduction=8,
            group=self.F2,
            L=self.F2
        )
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
        # ============================= Decision Fusion exp_model =============================
        self.beta = nn.Parameter(torch.randn(1, requires_grad=True))
        # beta 是一个可学习的参数，训练自动调整，优化最佳融合比例
        self.beta_sigmoid = nn.Sigmoid()
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        if len(x.shape) != 4:
            x = torch.unsqueeze(x, 1)
        x = x.to(self.device)

        # EEGINC exp_model
        x = torch.einsum('bdcw, hdc->bhcw', x, self.channel_weight)  # 通道加权
        x = self.temp_conv(x)
        x = self.bn(x)
        x = self.conv_depth(x)
        x = self.drop_depth(self.avgpool_depth(self.act_depth(self.bn_depth(x))))
        x = self.incept_temp(x)
        x = self.drop_temp(self.avgpool_temp(self.act_temp(self.bn_temp(x))))  # (batch, F1*D, 1, 15)
        eegFeatures = x

        # Feature Fusion
        x = self.sk_attention(torch.squeeze(x, dim=2))
        x = torch.unsqueeze(x, dim=2)
        attFeature = x
        fusionFeature = torch.cat((eegFeatures, attFeature), dim=1)

        # TCN exp_model
        x = torch.squeeze(fusionFeature, dim=2)  # (batch, F1*D, 15)
        x = self.tcn_block(x)  # 目标层，可以在此处获取 Grad-CAM
        x = x[:, :, -1]  # 提取最后一个时间步的所有通道特征
        tcnFeature = x  # (batch, F1*D)

        # Decision Fusion exp_model
        tcn_out = self.liner_tcn(self.flatten_tcn(tcnFeature))
        # fusionDecision = self.beta_sigmoid(self.beta) * pointfusion + (1 - self.beta_sigmoid(self.beta)) * tcnFeature
        fusionDecision = tcn_out

        return fusionDecision, tcnFeature


# %%

###============================ main function ============================###
if __name__ == "__main__":
    batch_size = 64
    net = DTNet_Stablenet_dw(eeg_chans=22, n_classes=2).cuda()
    summary(net, (batch_size, 22, 1024))
