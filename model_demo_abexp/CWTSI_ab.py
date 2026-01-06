import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import weight_norm
from utils.util import Conv1dWithConstraint
from utils.Attention.sk_attention1d import SKAttention1D

# Chomp1d 类保持不变
class Chomp1d(nn.Module):
    def __init__(self, chomp_size):
        super(Chomp1d, self).__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        return x[:, :, :-self.chomp_size].contiguous()


# TemporalBlock 类保持不变
class TemporalBlock(nn.Module):

    def __init__(self, eeg_chans, n_outputs, kernel_size, stride, dilation, padding, dropout=0.2, bias=False,
                 WeightNorm=False, group=True, max_norm=1.):
        super(TemporalBlock, self).__init__()
        if group:
            if eeg_chans >= n_outputs:
                self.conv1 = Conv1dWithConstraint(eeg_chans, n_outputs, kernel_size, stride=stride, padding=padding,
                                                  dilation=dilation, bias=bias, doWeightNorm=WeightNorm,
                                                  max_norm=max_norm, groups=n_outputs)
            else:
                self.conv1 = Conv1dWithConstraint(eeg_chans, n_outputs, kernel_size, stride=stride, padding=padding,
                                                  dilation=dilation, bias=bias, doWeightNorm=WeightNorm,
                                                  max_norm=max_norm, groups=eeg_chans)
            self.conv1_point = Conv1dWithConstraint(n_outputs, n_outputs, kernel_size=1, stride=1, bias=bias)
        else:
            self.conv1 = Conv1dWithConstraint(eeg_chans, n_outputs, kernel_size, stride=stride, padding=padding,
                                              dilation=dilation, bias=bias, doWeightNorm=WeightNorm, max_norm=max_norm)
        self.chomp1 = Chomp1d(padding)
        self.bn1 = nn.BatchNorm1d(num_features=n_outputs)
        self.relu1 = nn.ELU()
        self.dropout1 = nn.Dropout(dropout)

        if group:
            self.conv2 = Conv1dWithConstraint(n_outputs, n_outputs, kernel_size, stride=stride, padding=padding,
                                              dilation=dilation, bias=bias, doWeightNorm=WeightNorm, max_norm=max_norm,
                                              groups=n_outputs)
            self.conv2_point = Conv1dWithConstraint(n_outputs, n_outputs, kernel_size=1, stride=1, bias=bias)
        else:
            self.conv2 = Conv1dWithConstraint(n_outputs, n_outputs, kernel_size, stride=stride, padding=padding,
                                              dilation=dilation, bias=bias, doWeightNorm=WeightNorm, max_norm=max_norm)
        self.chomp2 = Chomp1d(padding)
        self.bn2 = nn.BatchNorm1d(num_features=n_outputs)
        self.relu2 = nn.ELU()
        self.dropout2 = nn.Dropout(dropout)

        self.net = nn.Sequential(self.conv1, self.conv1_point, self.chomp1, self.bn1, self.relu1, self.dropout1,
                                 self.conv2, self.conv2_point, self.chomp2, self.bn2, self.relu2, self.dropout2)
        self.downsample = nn.Conv1d(eeg_chans, n_outputs, 1) if eeg_chans != n_outputs else None
        self.relu = nn.ELU()


    def forward(self, x):
        out = self.net(x)
        res = x if self.downsample is None else self.downsample(x)
        out = out + res
        out = self.relu(out)
        return out


# 修改 TemporalConvNet 类，添加全连接层进行分类
class TemporalConvNet(nn.Module):
    def __init__(self, eeg_chans, num_channels, kernel_size=4, dropout=0.2, bias=False, WeightNorm=False, group=True,
                 max_norm=1., n_classes=2):
        super(TemporalConvNet, self).__init__()
        layers = []
        num_levels = len(num_channels)
        for i in range(num_levels):
            dilation_size = 2 ** i
            in_channels = eeg_chans if i == 0 else num_channels[i - 1]
            out_channels = num_channels[i]
            layers += [TemporalBlock(in_channels, out_channels, kernel_size, stride=1, dilation=dilation_size,
                                     padding=(kernel_size - 1) * dilation_size,
                                     dropout=dropout, bias=bias, WeightNorm=WeightNorm, group=group, max_norm=max_norm)]

        self.network = nn.Sequential(*layers)
        self.sk_attention = SKAttention1D(
            channel=eeg_chans,
            kernels=[1, 3, 5, 7],
            reduction=8,
            group=eeg_chans,
            L=eeg_chans
        )

        # 添加全连接层，用于分类
        self.fc = nn.Linear(num_channels[-1], n_classes)  # 使用最后一层的输出通道数进行分类

    def forward(self, x):
        x = self.sk_attention(x)
        # 通过卷积网络提取特征
        out = self.network(x)

        # 获取卷积后的最后一维（T 维度）上的输出，即 batch_size * features
        out = out.mean(dim=2)  # 沿着时间轴（T 维度）进行池化，得到每个样本的固定长度特征

        # 全连接层进行分类
        out = self.fc(out)
        return out


# 示例：初始化模型并测试
def main():
    input = torch.randn(64,22,1024)  # 假设批量大小为 32，通道数为 1，序列长度为 250
    model = TemporalConvNet(
        eeg_chans=22,
        num_channels=[22, 44],  # 假设有 2 层 TCN，分别有 22 和 44 个输出通道
        kernel_size=4,
        n_classes=2  # 输出 2 个类别用于二分类
    )
    out = model(input)
    print('==============================================================')
    print('out shape:', out.shape)  # 预期输出形状 (32, 2)


if __name__ == "__main__":
    main()
