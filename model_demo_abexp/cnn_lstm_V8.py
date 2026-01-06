import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable


class CNN2D_LSTM(nn.Module):
    """
    CNN2D_LSTM: A model combining 2D convolutional layers and LSTM layers for EEG data processing.

    Input: (B, 1, 22, 1024)
    """

    def __init__(self, eeg_chans=22,num_layers=2, hidden_dim=256, dropout=0.5, n_classes=2):
        super(CNN2D_LSTM, self).__init__()
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim
        self.eeg_chans = eeg_chans
        self.dropout = dropout
        self.output_dim = n_classes

        # Define activations
        activation = 'relu'
        self.activations = nn.ModuleDict({
            'relu': nn.ReLU(inplace=True),
        })

        # Define convolutional layers
        def conv2d_bn(inp, oup, kernel_size, stride, padding):
            return nn.Sequential(
                nn.Conv2d(inp, oup, kernel_size=kernel_size, stride=stride, padding=padding),
                nn.BatchNorm2d(oup),
                self.activations[activation],
                nn.Dropout(self.dropout),
            )

        # CNN Feature extractor
        self.features = nn.Sequential(
            conv2d_bn(1, 64, (1, 51), (1, 4), (0, 25)),  # Temporal convolution
            nn.MaxPool2d(kernel_size=(1, 4), stride=(1, 4)),
            conv2d_bn(64, 128, (1, 21), (1, 2), (0, 10)),
            conv2d_bn(128, 256, (1, 9), (1, 2), (0, 4)),
        )

        # Adaptive average pooling
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        # LSTM layers
        self.lstm = nn.LSTM(
            input_size=256,
            hidden_size=self.hidden_dim,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=self.dropout
        )

        # Fully connected classifier
        self.classifier = nn.Sequential(
            nn.Linear(self.hidden_dim, 64, bias=True),
            nn.BatchNorm1d(64),
            self.activations[activation],
            nn.Linear(64, self.output_dim, bias=True),
        )

    def forward(self, x):
        if len(x.shape) != 4:
            x = torch.unsqueeze(x, 1)

        # Apply CNN feature extraction
        x = self.features(x)

        # Adaptive average pooling
        x = self.avgpool(x)

        # Reshape for LSTM: (B, T, C)
        x = torch.squeeze(x, 2)  # Remove channel dimension (B, C, T)
        x = x.permute(0, 2, 1)  # Rearrange to (B, T, C)

        # LSTM
        output, _ = self.lstm(x)  # (B, T, hidden_dim)
        output = output[:, -1, :]  # Take the last timestep (B, hidden_dim)

        # Fully connected classifier
        output = self.classifier(output)

        return output


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

# Test the model
if __name__ == "__main__":
    batch_size = 32
    input_tensor = torch.randn(batch_size, 1, 22, 1024)  # Simulated input data
    model = CNN2D_LSTM(num_layers=2, hidden_dim=256, dropout=0.5, n_classes=2)
    output = model(input_tensor)
    print(f"Total trainable parameters: {count_parameters(model):,}")
    print(f"Output shape: {output.shape}")  # Expected output shape: (B, output_dim)
