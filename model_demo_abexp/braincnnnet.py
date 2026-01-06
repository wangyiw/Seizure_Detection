import torch
import torch.nn.functional as F
from torch import nn



class E2EBlock(nn.Module):
    """
    E2EBlock: A module for edge-to-edge convolution in BrainNetCNN.
    """

    def __init__(self, in_planes, planes, roi_num, bias=True):
        super().__init__()
        self.d = roi_num
        self.cnn1 = nn.Conv2d(in_planes, planes, (1, self.d), bias=bias)
        self.cnn2 = nn.Conv2d(in_planes, planes, (self.d, 1), bias=bias)

    def forward(self, x):
        a = self.cnn1(x)
        b = self.cnn2(x)
        return torch.cat([a] * self.d, dim=3) + torch.cat([b] * self.d, dim=2)


class BrainNetCNNConfig(nn.Module):
    """
    Configuration for BrainNetCNN.

    Args:
        node_size (int): Number of nodes in the brain network.
        num_classes (int): Number of output classes.
    """

    def __init__(self, node_size, num_classes):
        super().__init__(node_size=node_size, num_classes=num_classes)


class BrainNetCNN(nn.Module):
    """
    BrainNetCNN: Convolutional Neural Network for brain network analysis,
    aimed at predicting neurodevelopment.

    Args:
        config (BrainNetCNNConfig): Configuration object containing model parameters.
    """

    def __init__(self, config: BrainNetCNNConfig):
        super().__init__()
        self.in_planes = 1
        self.d = config.node_size

        # Define layers
        self.e2econv1 = E2EBlock(1, 32, config.node_size, bias=True)
        self.e2econv2 = E2EBlock(32, 64, config.node_size, bias=True)
        self.E2N = nn.Conv2d(64, 1, (1, self.d))
        self.N2G = nn.Conv2d(1, 256, (self.d, 1))
        self.dense1 = nn.Linear(256, 128)
        self.dense2 = nn.Linear(128, 30)
        self.dense3 = nn.Linear(30, config.num_classes)

        # Loss function
        self.loss_fn = nn.CrossEntropyLoss()

    def forward(self, node_feature: torch.Tensor, labels: torch.Tensor):
        """
        Forward pass of BrainNetCNN.

        Args:
            node_feature (torch.Tensor): Input tensor of shape (batch_size, node_size, node_size).
            labels (torch.Tensor): Ground truth labels.

        Returns:
            ModelOutputs: Contains logits and loss.
        """
        # Add channel dimension
        node_feature = node_feature.unsqueeze(dim=1)

        # Edge-to-edge convolutions
        out = F.leaky_relu(self.e2econv1(node_feature), negative_slope=0.33)
        out = F.leaky_relu(self.e2econv2(out), negative_slope=0.33)

        # Edge-to-node and node-to-graph convolutions
        out = F.leaky_relu(self.E2N(out), negative_slope=0.33)
        out = F.dropout(F.leaky_relu(self.N2G(out), negative_slope=0.33), p=0.5)

        # Flatten and pass through fully connected layers
        out = out.view(out.size(0), -1)
        out = F.dropout(F.leaky_relu(self.dense1(out), negative_slope=0.33), p=0.5)
        out = F.dropout(F.leaky_relu(self.dense2(out), negative_slope=0.33), p=0.5)
        out = self.dense3(out)

        # Compute loss
        # loss = self.loss_fn(out, labels)

        return out



