import os
import sys
import torch
import torch.nn as nn
from torchinfo import summary
from utils.Attention.sk_attention1d import SKAttention1D

current_path = os.path.abspath(os.path.dirname(__file__))
rootPath = os.path.split(current_path)[0]
sys.path.append(current_path)
sys.path.append(rootPath)
sys.path.append(os.path.join(current_path, 'utils'))

from utils.TemInc_util import TemporalInception
from utils.util import Conv2dWithConstraint, LinearWithConstraint
from utils.TCN_util import TemporalConvNet




# %%
class EEGNET(nn.Module):
    def __init__(self, eeg_chans=22, samples=1024,
                 kerSize1=64, kerSize=16, F1=16, D=2, poolSize1=4, poolSize2=8,
                 dropout_dep=0.25, dropout_temp=0.25, dropout_atten=0.3, dropout_tcn=0.3,
                 n_classes=2, device='cpu', depth=9):
        super(EEGNET, self).__init__()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device
        self.F2 = F1 * D

        # ============================= EEGINC exp_model =============================
        self.temp_conv = Conv2dWithConstraint(
            in_channels=1,
            out_channels=F1,
            kernel_size=(1, kerSize1),
            stride=1,
            padding='same',
            bias=False,
            max_norm=.5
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
        self.pointConv = nn.Sequential(
            Conv2dWithConstraint(
                in_channels=self.F2,
                out_channels=self.F2,
                kernel_size=(1,kerSize),
                stride=1,
                groups=self.F2,
                bias=False,
                padding='same',
                max_norm=.5
            ),
            Conv2dWithConstraint(
                in_channels=self.F2,
                out_channels=self.F2,
                kernel_size=(1,1),
                bias=False,
                padding='same'
            )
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

        # ============================= Decision Fusion exp_model =============================
        self.beta = nn.Parameter(torch.randn(1, requires_grad=True))
        # beta 是一个可学习的参数，训练自动调整，优化最佳融合比例
        self.beta_sigmoid = nn.Sigmoid()

        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        if len(x.shape) != 4:
            x = torch.unsqueeze(x, 1)
        x = x.to(self.device)
        # ============================= EEGINC exp_model =============================
        x = self.temp_conv(x)
        x = self.bn(x)
        x = self.conv_depth(x)
        x = self.drop_depth(self.avgpool_depth(self.act_depth(self.bn_depth(x))))
        x = self.pointConv(x)
        x = self.drop_temp(self.avgpool_temp(self.act_temp(self.bn_temp(x))))  # (batch, F1*D, 1, 15)
        eegFeatures = x
        # ============================= Decision Fusion exp_model =============================
        eeg_out = self.liner_eeg(self.flatten_eeg(x))
        # ============================= MSA exp_model =============================
        return eeg_out,eegFeatures


# %%
# ###============================ Initialization parameters ============================###
# channels = 18
# samples = 1024
# batch_size = 32


###============================ main function ============================###

if __name__ == "__main__":
    batch_size = 64
    net = EEGNET(eeg_chans=6, n_classes=2).cuda()
    summary(net, (batch_size, 6, 1024))
