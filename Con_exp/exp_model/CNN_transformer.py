import math
import os
import torch
from torch import nn, Tensor
from torch.nn import TransformerEncoder, TransformerEncoderLayer
from torchinfo import summary


class PositionalEncoding(nn.Module):

    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x: Tensor) -> Tensor:
        """
        Args:
            x: Tensor, shape [seq_len, batch_size, embedding_dim]
        """
        x = x + self.pe[:x.size(0)]
        return self.dropout(x)


class CNNModule(nn.Module):
    def __init__(self, CNN_last_out_channels=128):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=32, kernel_size=(1, 4),
                               stride=(1, 2), padding=0)
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=(1, 4),
                               stride=(1, 2), padding=0)
        self.conv3 = nn.Conv2d(in_channels=64, out_channels=CNN_last_out_channels, kernel_size=(1, 4),
                               stride=(1, 2), padding=0)
        self.relu = nn.ReLU()
        self.bn1 = nn.BatchNorm2d(32)
        self.bn2 = nn.BatchNorm2d(64)
        # self.pooling = nn.AvgPool2d((1, ))

    def forward(self, x):
        # input x shape: (batch_size, num_channels, seq_len) = (batch_size, 22, 1000)

        x = torch.unsqueeze(x, 1)
        x = self.conv1(x)
        x = self.relu(x)
        x = self.bn1(x)
        x = self.conv2(x)
        x = self.relu(x)
        x = self.bn2(x)
        x = self.conv3(x)
        x = self.relu(x)
        out = torch.mean(x, 3)  # output shape is (batch size, cnn_filters=128, eeg_channels=22)

        return out


class CNNTransformer(nn.Module):
    def __init__(self, nclasses, nhead, num_layers, dim_feedforward, CNN_last_out_channels=128, dropout=0.1):
        super(CNNTransformer, self).__init__()
        self.cnn = CNNModule(CNN_last_out_channels)
        encoder_layers = TransformerEncoderLayer(d_model=CNN_last_out_channels, nhead=nhead,
                                                 dim_feedforward=dim_feedforward, dropout=dropout)
        self.transformer = TransformerEncoder(encoder_layers, num_layers=num_layers)
        self.fc = nn.Linear(CNN_last_out_channels, nclasses)
        self.pos_encoder = PositionalEncoding(CNN_last_out_channels, dropout)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device

    def forward(self, x):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # input x shape: (batch_size, num_channels, seq_len) = (batch_size, 22, 1000)
        x = self.cnn(x)  # output shape is (batch size, cnn_filters=128, eeg_channels=22)
        print('Shape of x after CNN Module: ', x.shape)

        batch_size, seq_len, num_channels = x.shape  ## cnn_filters == seq_len
        x = torch.cat((torch.zeros((batch_size, seq_len, 1), requires_grad=True).to(device), x), 2)
        # output shape: (batch size, cnn_filters=128, eeg_channels=22+1)
        x = x.permute(2, 0, 1)  # ouptut shape: (channels+1, batch_size, seq_len). cnn_filters (or seq_len) is seen as the embedding size
        print('Shape of x before Transformer: ', x.shape)
            # x = x * math.sqrt(self.d_model)
        x = x * math.sqrt(seq_len)
        x = self.pos_encoder(x)  ## output matrix shape: (num_channels+1, batch_size, seq_len)
        print('Positional Encoding Done!')
        print('Shape of x after positional encoding: ', x.shape)
        x = self.transformer(x)  # ouptut shape: (channels+1, batch_size, seq_len)
        out = x[0, :, :].reshape(batch_size, -1)
        res = self.fc(out)
        return res

if __name__ == "__main__":
    batch_size = 64
    net = CNNTransformer(dim_feedforward=32,num_layers=22,nclasses=2,nhead=8).cuda()
    summary(net, (batch_size, 22, 1024))