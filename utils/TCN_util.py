import torch
import torch.nn as nn
from torch.nn.utils import weight_norm
from util import Conv1dWithConstraint


# %%
class Chomp1d(nn.Module):
    """
    移除多余的填充部分，确保卷积后的序列长度与输出相同
    """

    def __init__(self, chomp_size):
        super(Chomp1d, self).__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        return x[:, :, :-self.chomp_size].contiguous()



# %%
class TemporalBlock(nn.Module):
    """
    Depthwise Separable Convolution TCN block
    深度卷积：conv1:conv1dwithconstraint(带有权重约束的1d/2d卷积）
    点卷积：conv1_point:conv1dwithconstraint(将卷积核设置为1)
    1*1娟妮对每个位置的所有输入通道进行线性组合，输入cin 输出cout 计算复杂度（cin*cout),每个输出通道是所有输入通道的加权和，输出（H*W*Cout)
    """
    def __init__(self, n_inputs, n_outputs, kernel_size, stride, dilation, padding, dropout=0.2, bias=False,
                 WeightNorm=False, group=True, max_norm=1.):
        super(TemporalBlock, self).__init__()
        if group:
            if n_inputs >= n_outputs:
                self.conv1 = Conv1dWithConstraint(n_inputs, n_outputs, kernel_size, stride=stride, padding=padding,
                                                  dilation=dilation, bias=bias, doWeightNorm=WeightNorm,
                                                  max_norm=max_norm, groups=n_outputs)
            else:
                self.conv1 = Conv1dWithConstraint(n_inputs, n_outputs, kernel_size, stride=stride, padding=padding,
                                                  dilation=dilation, bias=bias, doWeightNorm=WeightNorm,
                                                  max_norm=max_norm, groups=n_inputs)
            self.conv1_point = Conv1dWithConstraint(n_outputs, n_outputs, kernel_size=1, stride=1, bias=bias)
        else:
            self.conv1 = Conv1dWithConstraint(n_inputs, n_outputs, kernel_size, stride=stride, padding=padding,
                                              dilation=dilation, bias=bias, doWeightNorm=WeightNorm, max_norm=max_norm)
        self.chomp1 = Chomp1d(padding)
        self.bn1 = nn.BatchNorm1d(num_features=n_outputs)
        self.relu1 = nn.ELU()  # inplace=True
        self.dropout1 = nn.Dropout(dropout)

        if group:
            # 深度卷积对每个输入通道单独进行卷积，不是通道混合，groups=channels(groups=n_outputs)输入或输出通道数量
            # 点卷积 通过kernel_size=1 的操作将不同通道信息进行整合，进行深度卷积之后进行点卷积，跨通道整合信息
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

        if group:
            self.net = nn.Sequential(self.conv1, self.conv1_point, self.chomp1, self.bn1, self.relu1, self.dropout1,
                                     self.conv2, self.conv2_point, self.chomp2, self.bn2, self.relu2, self.dropout2)
        else:
            self.net = nn.Sequential(self.conv1, self.chomp1, self.bn1, self.relu1, self.dropout1,
                                     self.conv2, self.chomp2, self.bn2, self.relu2, self.dropout2)
        self.downsample = nn.Conv1d(n_inputs, n_outputs, 1) if n_inputs != n_outputs else None
        self.relu = nn.ELU()

    def forward(self, x):
        out = self.net(x)
        res = x if self.downsample is None else self.downsample(x)
        out = out + res
        out = self.relu(out)
        return out


class TemporalConvNet(nn.Module):
    """
    Temporal Convolutional
    input:(B,C,T)
    output:(B,out_dim,T)
    """

    def __init__(self, num_inputs, num_channels, kernel_size=2, dropout=0.2, bias=False, WeightNorm=False, group=True,
                 max_norm=1.):
        super(TemporalConvNet, self).__init__()
        layers = []
        num_levels = len(num_channels)
        for i in range(num_levels):
            dilation_size = 2 ** i
            in_channels = num_inputs if i == 0 else num_channels[i - 1]
            out_channels = num_channels[i]
            layers += [TemporalBlock(in_channels, out_channels, kernel_size, stride=1, dilation=dilation_size,
                                     padding=(kernel_size - 1) * dilation_size,
                                     dropout=dropout, bias=bias, WeightNorm=WeightNorm, group=group, max_norm=max_norm)]

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


# %%
###============================ Initialization parameters ============================###
channels = 22
samples = 4 * 250


###============================ main function ============================###
def main():
    input = torch.randn(32, 1, samples)
    TCN = TemporalConvNet(
        num_inputs=1,
        num_channels=[22],
        kernel_size=4,
    )
    out = TCN(input)
    print('===============================================================')
    print('out', out.shape)


if __name__ == "__main__":
    main()
