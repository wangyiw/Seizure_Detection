import torch
import torch.nn as nn
import numpy as np
from torchsummary import summary

from utils.BandFilterConv.data_utils import filterBank
from utils.BandFilterConv.lightconv_util import Conv2dWithConstraint
from utils.BandFilterConv.model_utils import SSA
from utils.BandFilterConv.model_utils import *

# 定义 5 个频带
# filtBand = [[4, 8], [8, 12], [12, 16], [16, 20], [20, 24], [24, 28], [28, 32], [32, 36], [36, 40]]
filtBand = [[4, 8], [8, 14], [14, 31], [31, 49]]
num_filtBand = len(filtBand)  # 频带数量是 4

# 创建 filterBank 实例，采样频率是 250 Hz
transform = filterBank(filtBand, 256, filtAllowance=2, axis=1, filtType='filtfilt')


# def apply_filterbank(data):
#     # 确保数据至少有三个维度
#     if data.ndim == 2:  # 假设 data 的形状为 (batch_size, length)
#         data = data.unsqueeze(1)  # 添加一个维度作为通道维度
#
#     data_np = data.cpu().numpy()
#
#     # 检查数据是否有足够的维度
#     if data_np.ndim < 4:
#         raise ValueError("Input data must have at least 4 dimensions (batch, channels, height, width)")
#
#     filtered_data = np.zeros((data_np.shape[0], num_filtBand, data_np.shape[2], data_np.shape[3]), dtype=np.float32)
#
#     for i in range(data_np.shape[0]):
#         filtered_data[i, :, :, :] = transform(data_np[i])
#
#     return torch.tensor(filtered_data, dtype=torch.float32).to(data.device)


def apply_filterbank(data):
    # 将 CUDA 张量转换为 CPU 张量，然后转换为 NumPy 数组
    data_np = data.cpu().numpy()

    # 初始化输出数组
    filtered_data = np.zeros((data_np.shape[0], num_filtBand, data_np.shape[1], data_np.shape[2]), dtype=np.float32)

    # 应用滤波器组
    for i in range(data_np.shape[0]):
        filtered_data[i, :, :, :] = transform(data_np[i])

    # 将 NumPy 数组转换为张量并移动到 GPU
    return torch.tensor(filtered_data, dtype=torch.float32).to(data.device)


class lightConv_Inception(nn.Module):
    def __init__(self, chans=18, samples=1024,
                 kerSize=32,  F1=16, D=2, poolSize1=8, poolSize2=8, num_bands=4,
                 dropout_band=0.1):
        super(lightConv_Inception, self).__init__()
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.eeg_chans = chans
        self.device = device
        self.F2 = F1 * D
        self.band_conv = nn.Sequential(
            Conv2dWithConstraint(  # Conv2dWithConstraint( # sincConv
                in_channels=num_bands,
                out_channels=F1 * D,
                kernel_size=(num_bands, 1),
                stride=1,
                padding='same',
                bias=False,
                max_norm=.5
            ),
            nn.BatchNorm2d(num_features=self.F2)
        )
        self.avgpool_depth = nn.AvgPool2d(
            kernel_size=(1, poolSize1),
            stride=(1, poolSize1)
        )
        # 在这里的池化层就将采样率降低为32hz，通过（1，8）的卷积核，步长为（1，8）
        # 在时间维度上使用poolsize1与步长poolsize1 进行池化，空间维度不变，后面的池化层同理，两次降采样保留重要的时间特征
        self.drop_depth = nn.Dropout(p=dropout_band)

        self.spacial_block = nn.Sequential(
            Conv2dWithConstraint(
                in_channels=self.F2,
                out_channels=self.F2 * D,
                kernel_size=(chans, 1),
                groups=self.F2,
                bias=False,
                max_norm=.5
            ),
            nn.BatchNorm2d(num_features=self.F2*D),
            nn.ELU())

        self.ssa = SSA(samples//poolSize1, self.F2 * D)
        self.val_pool = VarMaxPool1D(kernel_size=samples // poolSize1)

    # def forward(self, x):
    #     print(x.shape)
    #     x = apply_filterbank(x)
    #     if x.dtype != torch.float32:
    #         x = x.to(dtype=torch.float32)
    #     print(f"input size: {x.shape}")
    #     x = self.band_conv(x)
    #     print(f"band size: {x.shape}")
    #     x = self.drop_depth(self.avgpool_depth(x))
    #     print(f"drop depth: {x.shape}")
    #     x = self.spacial_block(x)
    #     print(f"spacial size: {x.shape}")
    #     x = torch.squeeze(x)
    #     print(f"squeeze size: {x.shape}")
    #     x = self.ssa(x)
    #     print(f"ssa size: {x.shape}")
    #     x = self.val_pool(x)
    #     print(f"val size: {x.shape}")
    #     x = torch.squeeze(x)
    #     print(f"output size: {x.shape}")
    #     return x

    def forward(self, x):
        x = apply_filterbank(x)
        if x.dtype != torch.float32:
            x = x.to(dtype=torch.float32)
        x = self.band_conv(x)
        x = self.drop_depth(self.avgpool_depth(x))
        x = self.spacial_block(x)
        x = torch.squeeze(x)
        x = self.ssa(x)
        x = self.val_pool(x)
        x = torch.squeeze(x)
        return x


if __name__ == "__main__":
    # a simple mixed
    batch_size = 64
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = lightConv_Inception(chans=18, samples=1024).cuda()
    summary(model, (18, 1024))
