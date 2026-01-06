import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class Bottleneck(nn.Module):
    def __init__(self, nChannels, growthRate):
        super(Bottleneck, self).__init__()
        interChannels = 4 * growthRate
        self.net = nn.Sequential(
            nn.BatchNorm2d(nChannels),
            nn.ReLU(),
            nn.Conv2d(nChannels, interChannels, kernel_size=1, bias=False),
            nn.BatchNorm2d(interChannels),
            nn.ReLU(),
            nn.Conv2d(interChannels, growthRate, kernel_size=(1, 25), padding=(0, 12), bias=False)
        )

    def forward(self, x):
        out = self.net(x)
        out = torch.cat((x, out), 1)  # Concatenate input and output along the channel dimension
        return out


class SingleLayer(nn.Module):
    def __init__(self, nChannels, growthRate):
        super(SingleLayer, self).__init__()
        self.net = nn.Sequential(
            nn.BatchNorm2d(nChannels),
            nn.ReLU(),
            nn.Conv2d(nChannels, growthRate, kernel_size=(1, 25), padding=(0, 12), bias=False)
        )

    def forward(self, x):
        out = self.net(x)
        out = torch.cat((x, out), 1)  # Concatenate input and output along the channel dimension
        return out


class Transition(nn.Module):
    def __init__(self, eeg_chans, nOutChannels):
        super(Transition, self).__init__()
        self.net = nn.Sequential(
            nn.BatchNorm2d(eeg_chans),
            nn.ReLU(),
            nn.Conv2d(eeg_chans, nOutChannels, kernel_size=1, bias=False),
            nn.AvgPool2d(kernel_size=(1, 2))  # Average pooling over time dimension
        )

    def forward(self, x):
        return self.net(x)


class DENSENET_V3(nn.Module):
    def __init__(self, growthRate=12, depth=100, reduction=0.5, n_classes=2):
        super(DENSENET_V3, self).__init__()
        self.growthRate = growthRate
        self.depth = depth
        self.reduction = reduction
        self.output_dim = n_classes

        nChannels = 2 * growthRate
        nDenseBlocks = (depth - 4) // 3
        self.bottleneck = True
        if self.bottleneck:
            nDenseBlocks //= 2

        # Initial convolution
        self.conv1 = nn.Conv2d(1, nChannels, kernel_size=(1, 51), stride=(1, 10), padding=(0, 25), bias=False)

        # Dense Blocks and Transitions
        self.dense1 = self._make_dense(nChannels, growthRate, nDenseBlocks, self.bottleneck)
        nChannels += nDenseBlocks * growthRate
        nOutChannels = int(math.floor(nChannels * reduction))
        self.trans1 = Transition(nChannels, nOutChannels)

        nChannels = nOutChannels
        self.dense2 = self._make_dense(nChannels, growthRate, nDenseBlocks, self.bottleneck)
        nChannels += nDenseBlocks * growthRate
        nOutChannels = int(math.floor(nChannels * reduction))
        self.trans2 = Transition(nChannels, nOutChannels)

        nChannels = nOutChannels
        self.dense3 = self._make_dense(nChannels, growthRate, nDenseBlocks, self.bottleneck)
        nChannels += nDenseBlocks * growthRate

        # Final BatchNorm and Fully Connected Layer
        self.bn1 = nn.BatchNorm2d(nChannels)
        self.fc = nn.Linear(nChannels, n_classes)

        # Weight initialization
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()
            elif isinstance(m, nn.Linear):
                m.bias.data.zero_()

    def _make_dense(self, nChannels, growthRate, nDenseBlocks, bottleneck):
        layers = []
        for i in range(int(nDenseBlocks)):
            if bottleneck:
                layers.append(Bottleneck(nChannels, growthRate))
            else:
                layers.append(SingleLayer(nChannels, growthRate))
            nChannels += growthRate
        return nn.Sequential(*layers)

    def forward(self, x):
        # Input shape check
        if len(x.shape) != 4 or x.shape[1:] != (1, 22, 1024):
            raise ValueError(f"Expected input shape (B, 1, 22, 1024), but got {x.shape}")

        x = self.conv1(x)
        x = self.trans1(self.dense1(x))
        x = self.trans2(self.dense2(x))
        x = self.dense3(x)

        x = F.relu(self.bn1(x))
        x = nn.AdaptiveAvgPool2d((1, 1))(x)
        x = torch.flatten(x, 1)  # Flatten the feature map
        x = self.fc(x)

        return x

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

# Test the model
if __name__ == "__main__":
    batch_size = 32
    model = DENSENET_V3()
    input_tensor = torch.randn(batch_size, 1, 22, 1024)  # Simulate input data
    output = model(input_tensor)
    print(f"Total trainable parameters: {count_parameters(model):,}")
    print(f"Output shape: {output.shape}")  # Expected: (batch_size, output_dim)
