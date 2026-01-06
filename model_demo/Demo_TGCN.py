import os
import sys

from utils.Classification.Classification import Classification_MLP
from utils.SD_GCN.SDGCN import Spatio_Dynamic_Graph_Convolutional_Net
from utils.SD_GCN.SDGCN_pooling import Spatio_Dynamic_Graph_Convolutional_Net2
current_path = os.path.abspath(os.path.dirname(__file__))
rootPath = os.path.split(current_path)[0]
sys.path.append(current_path)
sys.path.append(rootPath)
sys.path.append(os.path.join(current_path, 'utils'))

from utils.TCN_util import TemporalConvNet

import torch
import torch.nn as nn
from utils.TemInc_util import TemporalInception
from utils.CNNMHAS_util import CNNAttention
from utils.util import Conv2dWithConstraint, LinearWithConstraint


class DTNet_Demo_TGCN(nn.Module):
    def __init__(self, eeg_chans=22, samples=1024,
                 kerSize=32, kerSize_Tem=4, F1=16, D=2, poolSize1=8, poolSize2=8,
                 heads_num=8, head_dim=8,
                 tcn_filters=32, tcn_kernelSize=4,
                 dropout_dep=0.1, dropout_temp=0.3, dropout_atten=0.3, dropout_tcn=0.3,
                 n_classes=2, device='cpu'):
        super(DTNet_Demo_TGCN, self).__init__()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device
        self.F2 = F1 * D

        # ============================= EEGINC exp_model =============================
        self.temp_conv = Conv2dWithConstraint(
            in_channels=1,
            out_channels=F1,
            kernel_size=(1, kerSize),
            stride=1,
            padding='same',
            bias=False,
            max_norm=.5
        )
        self.bn = nn.BatchNorm2d(num_features=F1)

        self.conv_depth = Conv2dWithConstraint(
            in_channels=F1,
            out_channels=F1 * D,
            kernel_size=(eeg_chans, 1),
            groups=F1,
            bias=False,
            max_norm=.5
        )
        self.bn_depth = nn.BatchNorm2d(num_features=self.F2)
        self.act_depth = nn.ELU()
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
            stride=(1, poolSize2)
        )
        self.drop_temp = nn.Dropout(p=dropout_temp)

        self.flatten_eeg = nn.Flatten()
        self.liner_eeg = LinearWithConstraint(
            in_features=self.F2 * (samples // poolSize1 // poolSize2),
            out_features=n_classes,
            max_norm=.5,
            bias=True
        )

        self.layerNorm = nn.LayerNorm(
            normalized_shape=(samples // poolSize1 // poolSize2),
            eps=1e-6
        )
        self.cnnMSA = CNNAttention(
            dim=self.F2,
            heads=heads_num,
            dim_head=head_dim,
            keral_size=3,
            patch_height=1,
            patch_width=(samples // poolSize1 // poolSize2),
            dropout=dropout_atten,
            max_norm1=.5,
            max_norm2=.5,
            device=device,
            groups=True
        )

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
        # 动态图卷积特征提取，DEMO1中增加一条Inception的分支，SDGCN与TCN的特征融合
        self.SD_GCN = Spatio_Dynamic_Graph_Convolutional_Net(
            dim=F1,
            inchan=eeg_chans,
            device_number=0,
            position_embedding=True,
            reduction=16
        )
        # 动态图卷积特征提取，GCN2使用池化层整合通道维度（直接池化的效果不好，舍弃），gcn1使用线性层整合后拼接
        # self.SD_GCN_pooling = Spatio_Dynamic_Graph_Convolutional_Net2(
        #     dim=F1,
        #     inchan=eeg_chans,
        #     device_number=0,
        #     position_embedding=True,
        #     reduction=16
        # )

        self.flatten_tcn = nn.Flatten()
        self.liner_tcn = LinearWithConstraint(
            in_features=tcn_filters * 2,
            out_features=n_classes,
            max_norm=.5,
            bias=True
        )

        self.beta = nn.Parameter(torch.randn(1, requires_grad=True))
        self.beta_sigmoid = nn.Sigmoid()

        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        if len(x.shape) != 4:
            x = torch.unsqueeze(x, 1)
        x = x.to(self.device)
        # ============================= SDGCN exp_model =============================
        gcn_out = self.SD_GCN(x)
        print(gcn_out)
        # gcn_out = self.SD_GCN_pooling(x)

        # ============================= EEGINC exp_model =============================
        x = self.temp_conv(x)
        x = self.bn(x)
        x = self.conv_depth(x)
        x = self.drop_depth(self.avgpool_depth(self.act_depth(self.bn_depth(x))))
        x = self.incept_temp(x)
        x = self.drop_temp(self.avgpool_temp(self.act_temp(self.bn_temp(x))))

        eegFatures = x


        # ============================= Decision Fusion exp_model =============================
        # eeg_out = self.liner_eeg(self.flatten_eeg(x))
        # 放弃eeg inception的特征提取分支，使用gcn的特征与TCN feature 决策融合

        # ============================= MSA exp_model =============================
        x = self.layerNorm(x)
        x = self.cnnMSA(x)
        msaFatures = x

        # ============================= Feature Fusion exp_model =============================
        fusionFeature = torch.cat((eegFatures, msaFatures), dim=1)


        # ============================= TCN exp_model =============================
        x = torch.squeeze(fusionFeature, dim=2)
        x = self.tcn_block(x)
        x = x[:, :, -1]
        tcnFeature = x

        # ============================= Decision Fusion exp_model =============================
        # tcn_out = self.liner_tcn(self.flatten_tcn(tcnFeature))

        # ============================= Decision Fusion exp_model =============================
        fusionDecision = self.beta_sigmoid(self.beta) * gcn_out + (1 - self.beta_sigmoid(self.beta)) * tcnFeature
        feature = fusionDecision

        out = self.liner_tcn(fusionDecision)
        # print("OUT FEATURE :", out.shape)

        # out = self.softmax(out)
        # 最终特征融合后对结果输出不要使用 softmax, 融合前不要使用，交叉熵损失函数通常期望输入是类别的概率分布，celoss集成了softmax

        return out, feature
        # return out


# channels = 18
# samples = 1024
# batch_size = 64
#
#
# def main():
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     input = torch.randn(batch_size, channels, samples).to(device)
#     exp_model = DTNet_Demo_TGCN(eeg_chans=18, n_classes=2).to(device)
#     out = exp_model(input)
#     print('===============================================================')
#     print('out', out.shape)
#     print('exp_model', exp_model)
#     # summary(exp_model=exp_model, input_size=(1,1,channels,samples), device="cpu")
#     # stat(exp_model, (1, channels, samples))
#
#
# if __name__ == "__main__":
#     main()
