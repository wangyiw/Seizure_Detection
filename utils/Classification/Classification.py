
import torch.nn as nn
import torch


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