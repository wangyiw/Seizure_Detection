import torch
import torch.nn as nn
import numpy as np
import mne



# 步骤1：获取通道位置
def get_channel_positions(channels):
    montage = mne.channels.make_standard_montage('standard_1020')
    ch_pos = {ch: montage.dig[i + 3]['r'] for i, ch in enumerate(montage.ch_names) if ch in channels}

    positions = []
    for ch in channels:
        if ch in ch_pos:
            positions.append(ch_pos[ch])
        else:
            raise ValueError(f"Channel {ch} not found in montage.")

    return np.array(positions)


channels = ['AF7', 'TP7', 'PO7', 'AF3', 'FC3',  # channel name in international 10-20 system
              'CP3', 'PO3', 'FCz', 'CPz', 'FC4',
              'CP4', 'FT8', 'PO8']
channel_positions = get_channel_positions(channels)  # (C, 3)


# 步骤2：计算距离矩阵
def compute_distance_matrix(positions):
    C = positions.shape[0]
    distance_matrix = np.zeros((C, C))
    for i in range(C):
        for j in range(C):
            distance_matrix[i, j] = np.linalg.norm(positions[i] - positions[j])
    return distance_matrix


distance_matrix = compute_distance_matrix(channel_positions)  # (C, C)


# 步骤3：转换为权重矩阵
def distance_to_weight(distance_matrix, sigma=1.0):
    weight_matrix = np.exp(- (distance_matrix ** 2) / (2 * sigma ** 2))
    return weight_matrix


weight_matrix = distance_to_weight(distance_matrix, sigma=0.5)  # (C, C)


class Conv2dWithConstraint(nn.Conv2d):
    '''
    Lawhern V J, Solon A J, Waytowich N R, et al. EEGNet: a compact convolutional neural network for EEG-based brain–computer interfaces[J]. Journal of neural engineering, 2018, 15(5): 056013.
    权重约束的2d卷积，确保权重的范数不超过指定的最大值
    '''

    def __init__(self, *args, doWeightNorm=True, max_norm=1, **kwargs):
        self.max_norm = max_norm
        self.doWeightNorm = doWeightNorm
        super(Conv2dWithConstraint, self).__init__(*args, **kwargs)
        # if self.bias:
        #     self.bias.data.fill_(0.0)

    def forward(self, x):
        if self.doWeightNorm:
            self.weight.data = torch.renorm(
                self.weight.data, p=2, dim=0, maxnorm=self.max_norm
            )
        return super(Conv2dWithConstraint, self).forward(x)

    def __call__(self, *input, **kwargs):
        return super()._call_impl(*input, **kwargs)

# 步骤4：定义自定义卷积层
class ChannelWeightedConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, weight_matrix=None, max_norm=1):
        super(ChannelWeightedConv2d, self).__init__()
        # 将 nn.Conv2d 替换为 Conv2dWithConstraint，并传入 max_norm 参数
        self.conv = Conv2dWithConstraint(in_channels, out_channels, kernel_size, stride, padding, max_norm=max_norm)

        if weight_matrix is not None:
            # 将 weight_matrix 从 NumPy 数组转换为 PyTorch 张量
            weight_matrix = torch.from_numpy(weight_matrix).float()
            # 归一化：将每行（通道）的权重之和设为 1
            weight_matrix = weight_matrix / weight_matrix.sum(dim=1, keepdim=True)
            # 注册为一个持久化缓冲区（不可训练的参数）
            self.register_buffer('weight_matrix', weight_matrix)
        else:
            # 如果未提供权重矩阵，则使用单位矩阵
            self.weight_matrix = torch.eye(in_channels)

    def forward(self, x):
        # x 的形状: (BATCH, 1, C, T)
        B, _, C, T = x.size()

        # (C, C) -> (1, C, C, 1)
        weight = self.weight_matrix.unsqueeze(0).unsqueeze(-1)  # (1, C, C, 1)

        # 扩展权重
        weight = weight.expand(B, C, C, T)  # (B, C, C, T)

        # 重塑输入
        x = x.squeeze(1)  # (B, C, T)
        x = x.unsqueeze(2)  # (B, C, 1, T)

        # 应用权重
        x = x * weight  # (B, C, C, T)

        # 聚合通道
        x = x.sum(dim=2)  # (B, C, T)

        # 恢复形状
        x = x.unsqueeze(1)  # (B, 1, C, T)

        # 卷积
        out = self.conv(x)  # (B, out_channels, C_out, T_out)

        return out


# 步骤5：定义模型
class EEGNet(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, weight_matrix=None, max_norm=1):
        super(EEGNet, self).__init__()
        self.weighted_conv = ChannelWeightedConv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            weight_matrix=weight_matrix,
            max_norm=max_norm  # 添加 max_norm 参数
        )
        self.relu = nn.ReLU()
        self.pool = nn.AvgPool2d(
            kernel_size=(1, 8),
            stride=(1, 8)
        )  # 仅在时间维度上池化
        self.flatten = nn.Flatten()
        # 假设经过卷积和池化后，C_out = out_channels, T_out = T / 8
        self.fc = nn.Linear(out_channels * len(channels) * (1024 // 8), 2)  # 示例全连接层

    def forward(self, x):
        x = self.weighted_conv(x)
        x = self.relu(x)
        x = self.pool(x)
        # x = self.flatten(x)
        # x = self.fc(x)
        return x


# 步骤6：实例化和测试模型

# 实例化模型
channels = ['AF7', 'TP7', 'PO7', 'AF3', 'FC3',  # channel name in international 10-20 system
              'CP3', 'PO3', 'FCz', 'CPz', 'FC4',
              'CP4', 'FT8', 'PO8']
channel_positions = get_channel_positions(channels)
distance_matrix = compute_distance_matrix(channel_positions)
weight_matrix = distance_to_weight(distance_matrix, sigma=0.5)

# 创建模型实例
model = EEGNet(
    in_channels=1,
    out_channels=16,
    kernel_size=(3, 1),
    stride=1,
    padding=1,
    weight_matrix=weight_matrix
)

if __name__ == "__main__":
    # 示例输入
    batch_size = 64
    C = len(channels)
    T = 1024
    input_data = torch.randn(batch_size, 1, C, T)  # (B, 1, C, T)
    for name, param in model.named_parameters():
        if param.requires_grad:
            print(f"层: {name}，参数量: {param.numel()}")

    # 前向传播
    output = model(input_data)
    print("输出形状:", output.shape)  # 应根据全连接层调整