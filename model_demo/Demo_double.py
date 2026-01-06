import os
import sys
import torch
import torch.nn as nn
from torch.nn import AvgPool2d
from torchinfo import summary

from utils.BandFilterConv.Sinc_block import sinc_conv, sinc_convM
from utils.TemInc_util import TemporalInception
from utils.CNNMHAS_util import CNNAttention
from utils.mixed.test_mixed import freq_spec
from utils.util import Conv2dWithConstraint, LinearWithConstraint
from utils.TCN_util import TemporalConvNet
from utils.BandFilterConv.lightC_inception import lightConv_Inception


current_path = os.path.abspath(os.path.dirname(__file__))
rootPath = os.path.split(current_path)[0]
sys.path.append(current_path)
sys.path.append(rootPath)
sys.path.append(os.path.join(current_path, 'utils'))

"""
双分支的EEGNET结构，不同大小的TEMPCoNV32,64
"""
class DTNet_Demo2(nn.Module):
    def __init__(self, eeg_chans=22, samples=1024,
                 kerSize=32, kerSize_Tem=4, F1=16, D=2, poolSize1=8, poolSize2=8,
                 heads_num=8, head_dim=8, num_bands=5,
                 tcn_filters=32, tcn_kernelSize=4,
                 dropout_dep=0.1, dropout_temp=0.3, dropout_atten=0.3, dropout_tcn=0.3,
                 n_classes=2, device='cpu', band_ranges=None):
        super(DTNet_Demo2, self).__init__()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device
        self.F2 = F1 * D
        if band_ranges is None:
            band_ranges = [
                [1, 4],  # Delta band
                [4, 8],  # Theta band
                [8, 14],  # Alpha band
                [14, 31],  # Beta band
                [31, 49]  # Gamma band
            ]
        # ============================= EEGINC exp_model =============================
        # self.sinc_layer = sinc_conv(band_ranges=band_ranges, Filt_dim=31, fs=256)


        self.eeg_block1 = nn.Sequential(
            # tempconv
            Conv2dWithConstraint(
                in_channels=1,
                out_channels=F1,
                kernel_size=(1, kerSize//2),
                stride=1,
                padding='same',
                bias=False,
                max_norm=.5),
            nn.BatchNorm2d(num_features=F1),
            # depthwiseconv
            Conv2dWithConstraint(
                in_channels=F1,
                out_channels=F1,
                kernel_size=(eeg_chans, 1),
                groups=F1,
                padding='valid',
                bias=False,
                max_norm=.5
            ),
            Conv2dWithConstraint(
                in_channels=F1,
                out_channels=F1,
                kernel_size=(1, 1),
                padding='valid',
                bias=False,
                max_norm=.5
            ),
            nn.BatchNorm2d(num_features=F1),
            nn.ELU(),
            AvgPool2d(
                kernel_size=(1, poolSize1),
                stride=(1, poolSize1)
            ),
            nn.Dropout(p=dropout_dep)
        )
        self.eeg_block2 = nn.Sequential(
            # tempconv
            Conv2dWithConstraint(
                in_channels=1,
                out_channels=F1 // 2,
                kernel_size=(1, kerSize),
                stride=1,
                padding='same',
                bias=False,
                max_norm=.5),
            nn.BatchNorm2d(num_features=F1 // 2),
            # depthwiseconv
            Conv2dWithConstraint(
                in_channels=F1 // 2,
                out_channels=F1 // 2,
                kernel_size=(eeg_chans, 1),
                groups=F1 // 2,
                padding='valid',
                bias=False,
                max_norm=.5
            ),
            Conv2dWithConstraint(
                in_channels=F1 // 2,
                out_channels=F1,
                kernel_size=(1, 1),
                padding='valid',
                bias=False,
                max_norm=.5
            ),
            nn.BatchNorm2d(num_features=F1),
            nn.ELU(),
            AvgPool2d(
                kernel_size=(1, poolSize1),
                stride=(1, poolSize1)
            ),
            nn.Dropout(p=dropout_dep)
        )





        # 深度可分离sinc_temp Block
        # self.sinc_dsTemp_layer = nn.Sequential(
        #     sinc_conv(band_ranges=band_ranges, Filt_dim=101, fs=256),
        #     Conv2dWithConstraint(
        #         in_channels=num_bands,
        #         out_channels=num_bands,
        #         kernel_size=(1, kerSize),
        #         stride=1,
        #         padding='same',
        #         groups=num_bands,
        #         bias=False,
        #         max_norm=.5),
        #     Conv2dWithConstraint(
        #         in_channels=num_bands,
        #         out_channels=F1,
        #         kernel_size=(1, 1),
        #         stride=1,
        #         padding='same',
        #         bias=False,
        #         max_norm=.5),
        #     nn.BatchNorm2d(num_features=F1),
        #     nn.ELU(),
        #     # nn.Dropout(p=dropout_temp),
        #     AvgPool2d(
        #         kernel_size=(1, poolSize1),
        #         stride=(1, poolSize1)
        #     )
        # )

        # self.depth_conv_layer = nn.Sequential(
        #     Conv2dWithConstraint(
        #         in_channels=self.F2,
        #         out_channels=self.F2,
        #         kernel_size=(eeg_chans, 1),
        #         groups=self.F2,
        #         padding='valid',
        #         bias=False,
        #         max_norm=.5
        #     ),
        #     nn.BatchNorm2d(num_features=self.F2),
        #     nn.ELU(),
        #     nn.Dropout(p=dropout_dep),
        # )

        # self.temp_conv = Conv2dWithConstraint(
        #     in_channels=num_bands,
        #     out_channels=F1,
        #     kernel_size=(1, kerSize),
        #     stride=1,
        #     padding='same',
        #     bias=False,
        #     max_norm=.5
        # )
        # self.bn = nn.BatchNorm2d(num_features=F1)

        # self.conv_depth = Conv2dWithConstraint(
        #     in_channels=F1,
        #     out_channels=F1 * D,
        #     kernel_size=(eeg_chans, 1),
        #     groups=F1,
        #     bias=False,
        #     max_norm=.5
        # )
        # self.bn_depth = nn.BatchNorm2d(num_features=self.F2)
        # self.act_depth = nn.ELU()
        # self.avgpool_depth = nn.AvgPool2d(
        #     kernel_size=(1, poolSize1),
        #     stride=(1, poolSize1)
        # )
        # self.drop_depth = nn.Dropout(p=dropout_dep)
        # self.test_demo = freq_spec(in_channels=9, out_channels=9, nChan=13, outFeature=16, dropoutP=0.3)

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
            point_fusion=True,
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

    def forward(self,x):
        if len(x.shape) != 4:
            x = torch.unsqueeze(x, 1)
        x = x.to(self.device)
        x1 = self.eeg_block1(x)
        x2 = self.eeg_block2(x)
        x = torch.cat((x1, x2), dim=1)
        # print(x.shape)
        x = self.incept_temp(x)
        x = self.drop_temp(self.avgpool_temp(self.act_temp(self.bn_temp(x))))
        eeg_feature = x
        eeg_out = self.liner_eeg(self.flatten_eeg(x))
        x = self.layerNorm(x)
        x = self.cnnMSA(x)
        msaFatures = x

        # ============================= Feature Fusion exp_model =============================
        fusionFeature = torch.cat((eeg_feature, msaFatures), dim=1)

        # ============================= TCN exp_model =============================
        x = torch.squeeze(fusionFeature, dim=2)
        x = self.tcn_block(x)
        x = x[:, :, -1]
        tcnFeature = x

        # ============================= Decision Fusion exp_model =============================
        tcn_out = self.liner_tcn(self.flatten_tcn(tcnFeature))

        # ============================= Decision Fusion exp_model =============================
        fusionDecision = self.beta_sigmoid(self.beta) * eeg_out + (1 - self.beta_sigmoid(self.beta)) * tcn_out
        # print("FEATURE :", feature.shape)

        out = fusionDecision
        # out = self.liner_tcn(fusionDecision)

        # out = self.softmax(out)
        # 最终特征融合后对结果输出不要使用 softmax, 融合前不要使用，交叉熵损失函数通常期望输入是类别的概率分布，celoss集成了softmax

        return out



    # def forward(self, x):
    #     # print(x.shape)
    #
    #     if len(x.shape) != 4:
    #         x = torch.unsqueeze(x, 1)
    #     x = x.to(self.device)
    #
    #     # Instantiate the sinc_conv layer
    #     x = self.sinc_layer(x)
    #     # print("bandFeature.shape", x.shape)
    #
    #     # ============================= EEGINC exp_model =============================
    #     x = self.temp_conv(x)
    #     x = self.bn(x)
    #     x = self.conv_depth(x)
    #     x = self.drop_depth(self.avgpool_depth(self.act_depth(self.bn_depth(x))))
    #     x = self.incept_temp(x)
    #     x = self.drop_temp(self.avgpool_temp(self.act_temp(self.bn_temp(x))))
    #
    #     eegband_Features = x
    #
    #     # ============================= Decision Fusion exp_model =============================
    #     eeg_out = self.liner_eeg(self.flatten_eeg(x))
    #     # 放弃eeg inception的特征提取分支，使用频带卷积网络的特征与TCN feature 融合
    #
    #     # ============================= MSA exp_model =============================
    #     x = self.layerNorm(x)
    #     x = self.cnnMSA(x)
    #     msaFatures = x
    #
    #     # ============================= Feature Fusion exp_model =============================
    #     fusionFeature = torch.cat((eegband_Features, msaFatures), dim=1)
    #
    #     # ============================= TCN exp_model =============================
    #     x = torch.squeeze(fusionFeature, dim=2)
    #     x = self.tcn_block(x)
    #     x = x[:, :, -1]
    #     tcnFeature = x
    #
    #     # ============================= Decision Fusion exp_model =============================
    #     tcn_out = self.liner_tcn(self.flatten_tcn(tcnFeature))
    #
    #     # ============================= Decision Fusion exp_model =============================
    #     fusionDecision = self.beta_sigmoid(self.beta) * eeg_out + (1 - self.beta_sigmoid(self.beta)) * tcn_out
    #     # print("FEATURE :", feature.shape)
    #
    #     out = fusionDecision
    #     # out = self.liner_tcn(fusionDecision)
    #
    #     # out = self.softmax(out)
    #     # 最终特征融合后对结果输出不要使用 softmax, 融合前不要使用，交叉熵损失函数通常期望输入是类别的概率分布，celoss集成了softmax
    #
    #     return out



if __name__ == "__main__":
    # a simple mixed
    batch_size = 64
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DTNet_Demo2(eeg_chans=6, samples=1024).cuda()
    summary(model, (batch_size, 6, 1024))
