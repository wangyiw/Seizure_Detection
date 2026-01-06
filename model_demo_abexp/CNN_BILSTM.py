import torch
import torch.nn as nn
import torch.nn.functional as F


class CNN2D_BLSTM_V8(nn.Module):
    def __init__(self, eeg_chans=22, samples=1024, n_classes=2, hidden_dim=256, num_layers=1, dropout=0.5):
        super(CNN2D_BLSTM_V8, self).__init__()

        self.num_channels = eeg_chans
        self.time_series = samples
        self.output_dim = n_classes
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout = dropout

        # Activation function
        self.activation = nn.ReLU()

        # CNN feature extraction layers
        def conv2d_bn(inp, oup, kernel_size, stride, padding):
            return nn.Sequential(
                nn.Conv2d(inp, oup, kernel_size=kernel_size, stride=stride, padding=padding),
                nn.BatchNorm2d(oup),
                nn.ReLU(),
                nn.Dropout(self.dropout),
            )

        self.features = nn.Sequential(
            conv2d_bn(1, 64, (1, 51), (1, 4), (0, 25)),
            nn.MaxPool2d(kernel_size=(1, 4), stride=(1, 4)),
            conv2d_bn(64, 128, (1, 21), (1, 2), (0, 10)),
            conv2d_bn(128, 256, (1, 9), (1, 2), (0, 4)),
        )

        # Adaptive pooling layer
        self.agvpool = nn.AdaptiveAvgPool2d((1, 8))

        # BiLSTM layer
        self.blstm = nn.LSTM(
            input_size=256,
            hidden_size=self.hidden_dim // 2,
            num_layers=1,
            batch_first=True,
            bidirectional=True
        )

        # LSTM layer
        self.lstm = nn.LSTM(
            input_size=self.hidden_dim,
            hidden_size=self.hidden_dim,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=self.dropout
        )

        # Classification layers
        self.classifier = nn.Sequential(
            nn.Linear(in_features=self.hidden_dim, out_features=64, bias=True),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Linear(in_features=64, out_features=self.output_dim, bias=True),
        )

    def forward(self, x):
        # Input shape check
        if len(x.shape) != 4 or x.shape[1:] != (1, self.num_channels, self.time_series):
            raise ValueError(f"Expected input shape (B, 1, {self.num_channels}, {self.time_series}), but got {x.shape}")

        # CNN feature extraction
        x = self.features(x)
        x = self.agvpool(x)
        x = torch.squeeze(x, 2)  # Remove the second dimension after pooling

        # Reshape for LSTM input
        x = x.permute(0, 2, 1)  # Reshape to (B, T, F)

        # BiLSTM
        output, _ = self.blstm(x)

        # LSTM
        output, _ = self.lstm(output)

        # Classification
        output = output[:, -1, :]  # Take the last timestep's features
        output = self.classifier(output)

        return output

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

# Test the model
if __name__ == "__main__":
    batch_size = 32
    num_channels = 22
    time_series = 1024
    output_dim = 2

    model = CNN2D_BLSTM_V8(eeg_chans=num_channels, samples=time_series, n_classes=output_dim)
    input_tensor = torch.randn(batch_size, 1, num_channels, time_series)  # Simulate input data

    output = model(input_tensor)
    print(f"Total trainable parameters: {count_parameters(model):,}")
    print(f"Output shape: {output.shape}")  # Expected: (batch_size, output_dim)
