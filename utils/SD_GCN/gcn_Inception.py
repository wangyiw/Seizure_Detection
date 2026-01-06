from torch import nn
import torch

from utils.SD_GCN.Inception_temp import TemporalInception
from utils.SD_GCN.conv_util import Conv2dWithConstraint


class GCN_Inception(nn.Module):
    def __init__(self, eeg_chans=18, samples=1024,
                 kerSize=32, kerSize_Tem=4, F1=16, D=2, poolSize1=8, poolSize2=8,
                 heads_num=8, head_dim=8, tcn_filters=32, tcn_kernelSize=4,
                 dropout_temp=0.1, dropout_temp2=0.3, dropout_atten=0.3, dropout_tcn=0.3,
                 ):
        super(GCN_Inception, self).__init__()
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.eeg_chans = eeg_chans
        self.device = device
        self.F2 = F1 * D

        self.temp_conv = Conv2dWithConstraint(  # Conv2dWithConstraint( # sincConv
            in_channels=1,
            out_channels=F1 * D,
            kernel_size=(1, kerSize),
            stride=1,
            padding='same',
            bias=False,
            max_norm=.5
        )
        # 在时间维度上卷积提取特征（B,F1,C,T)
        self.bn = nn.BatchNorm2d(num_features=F1)  # bn_sinc

        self.bn_temp = nn.BatchNorm2d(num_features=self.F2)

        self.act_temp = nn.ELU()
        self.drop_temp1 = nn.Dropout(p=dropout_temp)
        self.incept_temp2 = TemporalInception(
            in_chan=self.F2,
            kerSize_1=(1, kerSize_Tem * 4),
            kerSize_2=(1, kerSize_Tem * 2),
            kerSize_3=(1, kerSize_Tem),
            kerStr=1,
            out_chan=self.F2 // 2,
            pool_ker=(1, 3),
            pool_str=1,
            bias=False,
            max_norm=.5
        )
        self.bn_inception2 = nn.BatchNorm2d(num_features=self.F2 * 2)

        self.avgpool_temp = nn.AvgPool2d(
            kernel_size=(1, poolSize2),
            # 在时间维度上使用8个时间步长进行池化
            stride=(1, poolSize2)
            # 每次移动8个时间步长，时间步减少为原来的1/8，采样率降低为4hz
        )
        # self.varpool_temp = VarPoold(kernel_size=(1, poolSize2), stride=(1, poolSize2)) #　方差池化
        self.drop_temp2 = nn.Dropout(p=dropout_temp2)
        self.average_pooling = nn.AdaptiveAvgPool2d((None, 1))
        self.temp_conv2 = nn.Conv2d(in_channels=self.F2 * 2, out_channels=self.F2 * 2, kernel_size=(1, 16), stride=1,
                                    padding=0, bias=False)

    def forward(self, x):
        if len(x.shape) != 4:
            x = torch.unsqueeze(x, 1)
        x = x.to(self.device)
        x = self.temp_conv(x)
        x = self.drop_temp1(self.avgpool_temp(self.act_temp(self.bn_temp(x))))
        x = self.incept_temp2(x)
        x = self.drop_temp2(self.avgpool_temp(self.act_temp(self.bn_inception2(x))))
        x = self.average_pooling(x)
        # x = self.temp_conv2(x)
        x = x.permute(0, 1, 3, 2)

        return x

    # def forward(self,x):
    #     if len(x.shape) != 4:
    #         x = torch.unsqueeze(x, 1)
    #         print("input data:",x.shape)
    #     x = x.to(self.device)
    #     x = self.temp_conv(x)
    #     x = self.drop_temp1(self.avgpool_temp(self.act_temp(self.bn_temp(x))))
    #     print("output temp feature: ", x.shape)
    #     x = self.incept_temp2(x)
    #     print("output inception2 feature: ", x.shape)
    #     x = self.drop_temp2(self.avgpool_temp(self.act_temp(self.bn_inception2(x))))
    #     print("output drop_inception2 feature: ", x.shape)
    #     # x = self.average_pooling(x)
    #     # print("output average pooling feature: ", x.shape)
    #     x = self.temp_conv2(x)
    #     print("output 1*1conv ",x.shape)
    #     x = x.permute(0,1,3,2)
    #
    #     return x

#
# batch_size = 64
# eeg_chans = 18
# samples = 1024
# input_data = torch.randn(batch_size, eeg_chans, samples)
# device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")  # 假设输入数据形状 (batch_size, channel, height, width)
# exp_model = GCN_Inception(batch_size, eeg_chans, samples).to("cuda:0")
# output = exp_model(input_data)
# print("Final output: ", output.shape)
