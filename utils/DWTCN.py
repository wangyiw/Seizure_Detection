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
from utils.TCN_util import TemporalConvNet


class DWTCN(nn.Module):
    def __init__(self, eeg_chans=22, samples=1024,
                 tcn_filters=32, tcn_kernelSize=4,
                 dropout_tcn=0.3,
                 n_classes=4, device='cpu', isProj=False):
        super(DWTCN, self).__init__()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device

        # ============================= TCN model =============================
        self.tcn_block = TemporalConvNet(
            num_inputs=eeg_chans,
            num_channels=[tcn_filters * 2, tcn_filters * 2],
            kernel_size=tcn_kernelSize,
            dropout=dropout_tcn,
            bias=False,
            WeightNorm=True,
            group=False,
            max_norm=.5
        )

        # ============================= Decision Fusion model =============================
        self.flatten_tcn = nn.Flatten()
        self.liner_tcn = nn.Linear(
            in_features=tcn_filters * 2,
            out_features=n_classes,
            bias=True
        )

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
        if len(x.shape) != 3:
            raise ValueError("Input shape must be (batch_size, eeg_chans, samples)")
        x = x.to(self.device)

        # ============================= TCN model =============================
        x = self.tcn_block(x)
        x = x[:, :, -1]  # 提取最后一个时间步的所有通道特征
        tcnFeature = x  # (batch, tcn_filters * 2)

        tcn_out = self.liner_tcn(self.flatten_tcn(tcnFeature))

        proj = self.projection(tcnFeature)  # 对比学习样本对构造

        # return tcn_out, tcnFeature, F.normalize(proj, dim=1)
        return tcn_out,tcnFeature


if __name__ == "__main__":
    batch_size = 64
    net = DWTCN(eeg_chans=6, n_classes=2, isProj=True).cuda()
    summary(net, (batch_size, 6, 1024))
