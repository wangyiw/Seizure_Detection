import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import weight_norm


class CNNLSTM(nn.Module):
    def __init__(self, n_classes, eeg_chans, samples, dropout_rate=0.7, weight_decay=1):
        super(CNNLSTM, self).__init__()

        # Block 1: Conv2D + DepthwiseConv2D + BatchNorm + Activation + AveragePooling
        self.conv1 = nn.Conv2d(1, 32, kernel_size=(1, 32), padding='same', bias=False)
        self.batch_norm1 = nn.BatchNorm2d(32)

        # DepthwiseConv2D equivalent in PyTorch using groups
        self.depthwise_conv1 = nn.Conv2d(32, 64, kernel_size=(eeg_chans, 1), groups=32, bias=False)
        self.batch_norm2 = nn.BatchNorm2d(64)

        # Activation and Pooling
        self.activation1 = nn.ELU()
        self.pool1 = nn.AvgPool2d(kernel_size=(1, 32), stride=(1, 32))

        # Dropout after block 1
        self.dropout1 = nn.Dropout(dropout_rate)

        # LSTM layers
        self.lstm1 = nn.LSTM(input_size=64, hidden_size=32, batch_first=True, dropout=dropout_rate,
                             bidirectional=False)
        self.lstm2 = nn.LSTM(input_size=32, hidden_size=32, batch_first=True, dropout=dropout_rate, bidirectional=False)

        # Final Dense Layer
        self.fc = nn.Linear(32, n_classes)

        # Softmax activation will be applied outside the model (for numerical stability)

    def forward(self, x):
        if len(x.shape) != 4:
            x = torch.unsqueeze(x, 1)
        # Block 1
        x = self.conv1(x)
        x = self.batch_norm1(x)
        x = self.depthwise_conv1(x)
        x = self.batch_norm2(x)
        x = self.activation1(x)
        x = self.pool1(x)
        x = self.dropout1(x)

        # Reshape for LSTM (time_steps, features)
        x = x.view(x.size(0), -1, 64)  # Reshape to (batch_size, time_steps, features)

        # LSTM layers
        x, _ = self.lstm1(x)
        x = self.dropout1(x)  # Dropout after LSTM1
        x, _ = self.lstm2(x)
        x = self.dropout1(x)  # Dropout after LSTM2

        # Fully connected layer
        x = x[:, -1, :]  # Get the last timestep output from LSTM
        feature = x
        x = self.fc(x)

        return F.softmax(x, dim=-1),feature# Apply softmax to get class probabilities



# # Example usage
# input_shape = (22, 1024)  # Example input shape (eeg_Chans=22, samples=1024)
# n_classes = 2  # Number of output classes
# dropout_rate = 0.5
#
# model = CNNLSTM(n_classes, eeg_chans=22, samples=1024, dropout_rate=dropout_rate)
#
# # Random input tensor with shape (batch_size, channels, height, width)
# input_tensor = torch.randn(32, 1, 22, 1024)  # Batch size of 32, 1 channel, 22x1024
#
# # Forward pass
# output = model(input_tensor)
# print("Output shape:", output.shape)  # Expected output shape: (32, n_classes)
