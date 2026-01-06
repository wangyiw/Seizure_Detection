
import torch.nn as nn
import torch
from fontTools.misc.classifyTools import Classifier
from torch.autograd import Variable
import numpy as np

from EEG_model.GCN_Inception import GCN_Inception
from EEG_model.TripletAttention import TripletAttention
from EEG_model.position_embedding import positionEmbedding_CHB



class Classification_MLP(nn.Module):
    '''
    classification net
    output the seizure predicting results
    '''

    def __init__(self,in_channels=16*4,out_channels=2):
        super(Classification_MLP, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=in_channels, out_channels=32, kernel_size=(1, 1),
                               stride=1, padding=(0, 0), bias=True)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=out_channels, kernel_size=(1, 1),
                               stride=1, padding=(0, 0), bias=True)
        self.ELU = nn.ELU(inplace=False)
        self.initialize()

    def initialize(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight, gain=1)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):

        # print(f"Classification_Net input: {x.shape}")
        output1 = self.conv1(x)
        # print(f"After conv1: {output1.shape}")
        output2 = self.bn1(output1)
        output3 = self.conv2(output2)
        # print(f"After conv2: {output3.shape}")
        return output3
class Dynamic_Adjacent_Net(nn.Module):
    """
    生成动态邻接矩阵
    输入：(1,inchan*inchan),输入展平为1D
    输出：（Inchan,inchan) 动态邻接矩阵Ms
    """

    def __init__(self, channel, inchan, reduction=16):
        super(Dynamic_Adjacent_Net, self).__init__()

        self.inchan = inchan
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ELU(inplace=False),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Tanh(),
            nn.PReLU())

    def forward(self, x):
        # print("input x:", x.shape)
        x = x.reshape(1, self.inchan * self.inchan)  # 展平为一维
        # print("reshape后：", x.shape)
        y = self.fc(x).reshape(self.inchan, self.inchan)
        # print("输出的y矩阵：", y.shape)
        return y


class interGConv(nn.Module):
    """
    图卷积计算：
    输入：(batch_size,conv_length,height,width)
    输出：（batch_size,outc,height,width) gcn输出
    """

    def __init__(self, conv_length, outc, inchan):
        super(interGConv, self).__init__()
        '''
        Gconv Gconv2表示图5(a)中的W1和W2
        '''
        self.inchan = inchan
        self.outc = outc
        self.GConv = nn.Conv2d(in_channels=conv_length, out_channels=outc, kernel_size=(1, 1),
                               stride=(1, 1), padding=(0, 0),
                               groups=4, bias=False)
        self.GConv2 = nn.Conv2d(in_channels=outc, out_channels=outc, kernel_size=(1, 1),
                                stride=(1, 1), padding=(0, 0),
                                groups=4, bias=False)

        self.bn1 = nn.BatchNorm2d(outc)
        self.bn2 = nn.BatchNorm2d(outc)
        self.ELU = nn.ELU(inplace=False)
        self.initialize()

    def initialize(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight, gain=1)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.ModuleList):
                for j in m:
                    if isinstance(j, nn.Linear):
                        nn.init.xavier_uniform_(j.weight, gain=1)

    def forward(self, x, L):
        x = self.bn2(self.GConv2(self.ELU(self.bn1(self.GConv(x)))))#
        y = []
        for data, edge in zip(x.split(16, 1), L.split(1, 0)):
            y.append(torch.einsum('bijk,kp->bijp', (data, edge.squeeze())))#data  ([128, 64, 1, 19] edge.squeeze()([19, 19]]) 将数据和动态临界矩阵相乘（data*(19*19)
        y = torch.cat(y, 1)#([128, 320, 1, 19])
        return y
    # def forward(self, x, L):
    #     print("Input to interGConv: ", x.shape)
    #     x = self.bn2(self.GConv2(self.ELU(self.bn1(self.GConv(x)))))  # (batch_size, outc, 1, width)
    #     print("Output after GConv and GConv2: ", x.shape)
    #     y = []
    #     for data, edge in zip(x.split(16, 1), L.split(1, 0)):  # x、L分为5组
    #         y.append(torch.einsum('bijk,kp->bijp', (data, edge.squeeze())))  # (data * (19 * 19))
    #     y = torch.cat(y, 1)  # (batch_size, outc, 1, width)
    #     print("Output after einsum and concatenation: ", y.shape)
    #     return y


class Spatio_Dynamic_Graph_Convolutional_Net_Demo1(nn.Module):
    '''
    Spatio Dynamic Graph Convolutional Net
    输入：(batch_size,channel,height,width)
    输出：(batch_size,5,1,1)
    '''

    def __init__(self, dim, inchan, reduction, device_number, position_embedding):
        super(Spatio_Dynamic_Graph_Convolutional_Net_Demo1, self).__init__()
        self.device = "cuda:" + str(device_number)
        self.reduction = reduction  # reduction ratio r
        self.inchan = inchan  # input channel number
        self.bn = nn.BatchNorm2d(1)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.dim = dim
        self.position_embedding = position_embedding
        self.intraGConv = interGConv(conv_length=dim * 4,
                                     outc=dim * 4,
                                     inchan=inchan)
        self.ELU = nn.ELU(inplace=False)
        if self.position_embedding:
            # 如果使用位置嵌入，从position_chb生成一个初始邻接矩阵A_init,否则初始化为一个元素均是1 的矩阵
            self.A_init = torch.from_numpy(positionEmbedding_CHB(inchan).astype('float32')).to(self.device)
        else:
            self.A_init = torch.ones((self.inchan, self.inchan), dtype=torch.float32, requires_grad=False).to(
                self.device)

        self.DAN = Dynamic_Adjacent_Net(self.inchan * self.inchan, self.inchan, self.reduction)

        self.self_add01 = nn.Conv2d(in_channels=dim * 4, out_channels=dim * 4, kernel_size=(1, 1),
                                    stride=1, padding=(0, 0), groups=4, bias=False)
        self.bn0 = nn.BatchNorm2d(dim * 4)
        self.attPool = TripletAttention()
        self.avg_Pooling = nn.AdaptiveAvgPool2d((None, 1))
        self.importance1 = nn.Linear(inchan, 1)
        self.importance2 = nn.Linear(inchan, 1)
        self.importance3 = nn.Linear(inchan, 1)
        self.importance4 = nn.Linear(inchan, 1)

        self.initialize()
        self.inception = GCN_Inception(eeg_chans=inchan)
        self.classification = Classification_MLP()
        self.linear = nn.Linear(in_features=dim * 4, out_features=2)
        self.softmax = nn.Softmax(dim=-1)

    def initialize(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight, gain=1)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Sequential):
                for j in m:
                    if isinstance(j, nn.Linear):
                        nn.init.xavier_uniform_(j.weight, gain=1)

    # def forward(self, feature):
    #     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    #     feature = feature.to(device)
    #     s1, s2, s3, s4 = feature.size()
    #
    #     #adjacent matrix Ms from DAN,计算邻接矩阵Ms，动态生成的邻接矩阵，即（inchan,inchan)
    #     Ms = self.DAN(self.A_init)
    #
    #     #adjacent matrix A multiplied by degree matrix,计算Ms和度量矩阵成绩结果Ms_D
    #     # torch.diag(torch.reciprocal(sum(Ms))计算度矩阵，表示节点的度的倒数。即度矩阵转置
    #     Ms_D = torch.einsum('ik,kp->ip', (Ms, torch.diag(torch.reciprocal(sum(Ms)))))
    #
    #     #Dynamic Graph convolution（图卷积）MS：邻接矩阵，MS_D：度矩阵
    #     # 度矩阵与邻接矩阵相乘得到归一化的邻接矩阵Ms_D
    #     Graph = self.intraGConv(feature, torch.stack([Ms_D, Ms_D, Ms_D, Ms_D, Ms_D])).contiguous()
    #     Graph = self.ELU(torch.add(Graph, feature))# graph与输入特征相加，得到最终图特征,FEATURE 是节点间特征
    #
    #     # rhythm Attentional Pooling 节律注意力池化后计算重要性分数，将生成的图特征分成5个部分，对每个部分注意力池化，得到每个部分的重要性特征，计算重要性分数，得到输出y
    #     # 输出维度: (batch_size, 5, 1, 1) - 包含五个部分的重要性分数。
    #     A, B, C, D, E = Graph.split(self.dim, 1)
    #     Graph = torch.cat((A, B, C, D, E), 2)
    #     Graph = self.attPool(Graph)
    #     A, B, C, D, E = Graph[:,:,0,:], Graph[:,:,1,:], Graph[:,:,2,:], Graph[:,:,3,:], Graph[:,:,4,:]
    #     y = torch.cat((self.importance1(A.view(A.size(0), A.size(1), -1)).unsqueeze(-1).contiguous(),
    #         self.importance2(B.view(B.size(0), B.size(1), -1)).unsqueeze(-1).contiguous(),
    #         self.importance3(C.view(C.size(0), C.size(1), -1)).unsqueeze(-1).contiguous(),
    #         self.importance4(D.view(D.size(0), D.size(1), -1)).unsqueeze(-1).contiguous(),
    #         self.importance5(E.view(E.size(0), E.size(1), -1)).unsqueeze(-1).contiguous()), 1)
    #
    #     return y, Ms, Ms_D

    def forward(self, feature):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        feature = feature.to(device)

        feature = self.inception(feature)

        # adjacent matrix Ms from DAN
        Ms = self.DAN(self.A_init)

        # Degree matrix
        Ms_D = torch.einsum('ik,kp->ip', (Ms, torch.diag(torch.reciprocal(sum(Ms)))))

        # Dynamic Graph convolution
        Graph = self.intraGConv(feature, torch.stack([Ms_D] * 4)).contiguous()
        Graph = self.ELU(torch.add(Graph, feature))

        A, B, C, D = Graph.split(self.dim, 1)

        Graph = torch.cat((self.attPool(A), self.attPool(B), self.attPool(C), self.attPool(D)), dim=2)
        # Graph = torch.cat((A, B, C, D), 2)
        # print(f"Graph size after cat: {Graph.size()}")
        graph = self.avg_Pooling(Graph)
        graph = graph.view(graph.size(0), -1)
        y = self.linear(graph)
        output = self.softmax(y)
        return output, Ms, Ms_D

    # def forward(self, feature):
    #     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    #     feature = feature.to(device)
    #
    #     print(f"Input feature size: {feature.size()}")
    #     feature = self.inception(feature)
    #
    #     # adjacent matrix Ms from DAN
    #     Ms = self.DAN(self.A_init)
    #     print(f"Ms size: {Ms.size()}")
    #
    #     # Degree matrix
    #     Ms_D = torch.einsum('ik,kp->ip', (Ms, torch.diag(torch.reciprocal(sum(Ms)))))
    #     print(f"Ms_D size: {Ms_D.size()}")
    #
    #     # Dynamic Graph convolution
    #     Graph = self.intraGConv(feature, torch.stack([Ms_D] * 4)).contiguous()
    #     print(f"Graph size after intraGConv: {Graph.size()}")
    #
    #     Graph = self.ELU(torch.add(Graph, feature))
    #
    #     # Graph = self.attPool(Graph)
    #     # print(f"Graph size after attPool: {Graph.size()}")
    #
    #     # Rhythm Attentional Pooling
    #     A, B, C, D = Graph.split(self.dim, 1)
    #     print(f"A size: {A.size()}, B size: {B.size()}, C size: {C.size()}, D size: {D.size()}")
    #     Graph = torch.cat((self.attPool(A), self.attPool(B), self.attPool(C), self.attPool(D)), dim=2)
    #     print(f"Graph after attpool cat ABCD: {Graph.size()}")
    #
    #     # Graph = torch.cat((A, B, C, D), 2)
    #     # print(f"Graph size after cat: {Graph.size()}")
    #     graph = self.avg_Pooling(Graph)
    #     print(f"Graph size after avg_pool: {graph.size()}")
    #     graph = graph.view(graph.size(0), -1)
    #     print(f"Graph size of output feature:{graph.size()}")
    #     y = self.linear(graph)
    #     output = self.softmax(y)
    #     print(f"output feature size: {output.size()}")
    #     return output
    #



        # # Importance scores
        # y = torch.cat((self.importance1(A.view(A.size(0), A.size(1), -1)).unsqueeze(-1).contiguous(),
        #                self.importance2(B.view(B.size(0), B.size(1), -1)).unsqueeze(-1).contiguous(),
        #                self.importance3(C.view(C.size(0), C.size(1), -1)).unsqueeze(-1).contiguous(),
        #                self.importance4(D.view(D.size(0), D.size(1), -1)).unsqueeze(-1).contiguous()), 1)
        # print(f"y size: {y.size()}")
        # y = self.classification(y)
        # print(f"Classification Net:",y.shape)
        #
        # y = y.view(y.size(0), -1)  # 将 [B, C, H, W] 转换为 [B, C*H*W]
        # output = self.softmax(y)
        #
        # print(f"out feature size : {output.size()}")
        # return output

    #
    #
    #     # # 使用全局平均池化
    #     # global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))
    #     # y_pooled = global_avg_pool(y)
    #
    #     # # 调整形状
    #     # y_pooled = y_pooled.view(y_pooled.size(0), -1)  # 将 [B, C, 1, 1] 转换为 [B, C]
    #     #
    #     # print(y_pooled.size())  # 打印新的特征图维度
    #
    #     return output, Ms, Ms_D


#
# # 设置随机种子，以确保可重复性
# torch.manual_seed(42)
#
# # 模型参数
# batch_size = 64
# inchan = 18
# seq_length = 1024
# dim = 16
# reduction = 16
# device_number = 0
# position_embedding = True
#
# # 生成随机输入数据
# input_data = torch.randn(batch_size, inchan, seq_length)
# # input_data = torch.randn(batch_size, out_channel, seq_length, inchan)
#
#
# device = torch.device("cuda:" + str(device_number) if torch.cuda.is_available() else "cpu")
# # 初始化模型
# model = Spatio_Dynamic_Graph_Convolutional_Net_Demo1(dim=dim, inchan=inchan, reduction=reduction,
#                                               device_number=device_number, position_embedding=position_embedding).to(device)
#
# # 测试模型的前向传播
# output = model(input_data)
#
# # 打印输出的形状
# print("Output shape:", output.shape)

