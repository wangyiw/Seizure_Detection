import os
import sys

current_path = os.path.abspath(os.path.dirname(__file__))
rootPath = os.path.split(current_path)[0]
sys.path.append(current_path)
sys.path.append(rootPath)
sys.path.append(os.path.join(current_path, 'utils'))

import torch
import torch.nn as nn
from torchinfo import summary
from torchstat import stat
from utils.TemInc_util import TemporalInception
from utils.util import Conv2dWithConstraint, LinearWithConstraint


# %%
class DTNet_EEGNET(nn.Module):
    def __init__(self, eeg_chans=22, samples=1024,
                 kerSize=32, kerSize_Tem=4, F1=16, D=2, poolSize1=8, poolSize2=8,
                 heads_num=8, head_dim=8,dropout_dep=0.1, dropout_temp=0.3, dropout_atten=0.3, dropout_tcn=0.3,
                 n_classes=4, device='cpu'):
        super(DTNet_EEGNET, self).__init__()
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
        # 在时间维度上卷积提取特征（B,F1,C,T)
        self.bn = nn.BatchNorm2d(num_features=F1)  # bn_sinc

        self.conv_depth = Conv2dWithConstraint(
            in_channels=F1,
            out_channels=F1 * D,
            kernel_size=(eeg_chans, 1),
            groups=F1,
            padding='valid',
            bias=False,
            max_norm=.5
        )
        # 通过将groups=F1,使每个通道有独立的卷积核，卷积核大小为（channels,1)宽度覆盖了所有的 EEG 通道。每个卷积核会处理所有 EEG 通道的数据。
        # 深度卷积 out:(batch_size, F1 * D, 1, samples),EEG通道特征独立整合，后续在时间维度处理特征，不需要关注EEG通道维度
        self.depthwise = nn.Sequential(
            Conv2dWithConstraint(
                in_channels=self.F2,
                out_channels=self.F2,
                kernel_size=(1, 1),
                stride=1,
                padding='same',
                bias=False,
                max_norm=.5
            )
        )

        self.bn_depth = nn.BatchNorm2d(num_features=self.F2)
        self.act_depth = nn.ELU()  # inplace=True
        self.avgpool_depth = nn.AvgPool2d(
            kernel_size=(1, poolSize1),
            stride=(1, poolSize1)
        )
        # 在这里的池化层就将采样率降低为32hz，通过（1，8）的卷积核，步长为（1，8）
        # 在时间维度上使用poolsize1与步长poolsize1 进行池化，空间维度不变，后面的池化层同理，两次降采样保留重要的时间特征
        self.drop_depth = nn.Dropout(p=dropout_dep)

        # self.incept_temp = TemporalInception(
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
        # self.varpool_temp = VarPoold(kernel_size=(1, poolSize2), stride=(1, poolSize2)) #　方差池化
        self.drop_temp = nn.Dropout(p=dropout_temp)

        # ============================= Decision Fusion exp_model =============================
        self.flatten_eeg = nn.Flatten()
        self.liner_eeg = LinearWithConstraint(
            in_features=self.F2 * (samples // poolSize1 // poolSize2),
            out_features=n_classes,
            max_norm=.5,
            bias=True
        )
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
        # x = self.incept_temp(x)
        x = self.depthwise(x)
        x = self.drop_temp(self.avgpool_temp(self.act_temp(self.bn_temp(x))))  # (batch, F1*D, 1, 15)

        eegFatures = x
        # print(eegFatures.shape)

        # ============================= Decision Fusion exp_model =============================
        eeg_out = self.liner_eeg(self.flatten_eeg(x))
        out = self.softmax(eeg_out)
        return out



# %%
# ###============================ Initialization parameters ============================###
# channels = 18
# samples = 1024
# batch_size = 32
#
#
# ###============================ main function ============================###
# def main():
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     input = torch.randn(batch_size, channels, samples).to(device)
#     exp_model = DTNet(eeg_chans=18, n_classes=2).to(device)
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
    net = DTNet_EEGNET(eeg_chans=10,n_classes=2).cuda()
    summary(net, (batch_size, 10, 1024))