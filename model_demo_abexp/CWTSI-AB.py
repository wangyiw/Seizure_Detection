import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchinfo import summary

current_path = os.path.abspath(os.path.dirname(__file__))
rootPath = os.path.split(current_path)[0]
sys.path.append(current_path)
sys.path.append(rootPath)
sys.path.append(os.path.join(current_path, 'utils'))
from utils.Attention.sk_attention1d import SKAttention1D
from utils.TemInc_util import TemporalInception
from utils.CNNMHAS_util import CNNAttention
from utils.util import Conv2dWithConstraint, LinearWithConstraint
from utils.TCN_util import TemporalConvNet

class DTnet_mtask(nn.Module):
    def __init__(self, eeg_chans=22, samples=1024,
                 heads_num=8, head_dim=8, tcn_filters=32, tcn_kernelSize=4,
                 dropout_atten=0.3, dropout_tcn=0.3,
                 n_classes=4, device='cpu', depth=9, isProj=False):
        super(DTnet_mtask, self).__init__()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device

        # ============================= MSA model ============================= (去除)
        # self.layerNorm = nn.LayerNorm(normalized_shape=(samples // poolSize1 // poolSize2), eps=1e-6)
        # self.cnnMSA = CNNAttention( ... )   # 已去除

        # ============================= SK spatial Attention ============================= (保留)
        self.sk_attention = SKAttention1D(
            channel=eeg_chans,  # 输入通道数（通常是EEG通道数）
            kernels=[1, 3, 5, 7],
            reduction=8,
            group=eeg_chans,
            L=eeg_chans
        )

        # ============================= TCN model ============================= (保留)
        self.tcn_block = TemporalConvNet(
            num_inputs=eeg_chans * 2,
            num_channels=[tcn_filters * 2, tcn_filters * 2],
            kernel_size=tcn_kernelSize,
            dropout=dropout_tcn,
            bias=False,
            WeightNorm=True,
            group=True
        )

        # ============================= Decision Fusion model ============================= (保留)
        self.beta = nn.Parameter(torch.randn(1, requires_grad=True))
        self.beta_sigmoid = nn.Sigmoid()
        self.softmax = nn.Softmax(dim=-1)
        if isProj:
            self.projection = nn.Sequential(
                nn.Linear(in_features=tcn_filters * 2, out_features=32),
                nn.BatchNorm1d(32),
                nn.ReLU(inplace=True)
            )
        else:
            self.projection = nn.Identity()

    def forward(self, x):
        if len(x.shape) != 4:
            x = torch.unsqueeze(x, 1)
        x = x.to(self.device)

        # ============================= SK Attention ============================= (保留)
        x = self.sk_attention(torch.squeeze(x, dim=2))  # (batch, eeg_chans, time_steps)
        x = torch.unsqueeze(x, dim=2)  # 恢复通道维度

        # ============================= TCN model ============================= (保留)
        x = torch.squeeze(x, dim=2)  # (batch, eeg_chans, time_steps)
        x = self.tcn_block(x)
        x = x[:, :, -1]  # 提取最后一个时间步的所有通道特征

        # ============================= Decision Fusion model ============================= (保留)
        tcnFeature = x
        tcn_out = self.liner_tcn(tcnFeature)

        # ============================= Decision Fusion model ============================= (保留)
        fusionDecision = self.beta_sigmoid(self.beta) * tcn_out  # 只使用TCN输出作为决策
        proj = self.projection(tcnFeature)  # 对比学习样本对构造

        return fusionDecision, tcnFeature, F.normalize(proj, dim=1)
if __name__ == "__main__":
    batch_size = 64
    net = DTnet_mtask(eeg_chans=22, n_classes=2,isProj=False).cuda()
    summary(net, (batch_size, 22, 1024))