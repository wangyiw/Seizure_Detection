import torch
import torch.nn as nn
from torchsummary import summary

def last_relevant_pytorch(output, lengths, batch_first=True):
    lengths = lengths.cpu()

    # masks of the true seq lengths
    masks = (lengths - 1).view(-1, 1).expand(len(lengths), output.size(2))
    time_dimension = 1 if batch_first else 0
    masks = masks.unsqueeze(time_dimension)
    masks = masks.to(output.device)
    last_output = output.gather(time_dimension, masks).squeeze(time_dimension)
    last_output.to(output.device)

    return last_output


class CNN_LSTM(nn.Module):
    def __init__(self, num_classes=1):
        super(CNN_LSTM, self).__init__()
        self.num_classes = num_classes

        # CNN layers
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=32, kernel_size=(1, 3), stride=(1, 2))
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=32, kernel_size=(1, 3), stride=(1, 2))
        self.pool = nn.MaxPool2d(kernel_size=(1, 2), stride=(1, 2))

        # Compute flattened size after convolution and pooling
        self.flattened_size = 32 * 22 * 127  # Adjust this based on calculations

        # Fully connected layers and LSTM
        self.fc1 = nn.Linear(self.flattened_size, 512)
        self.lstm = nn.LSTM(input_size=512, hidden_size=128, num_layers=2, batch_first=True)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x, seq_lengths=None):
        batch, num_ch, seq_len = x.shape
        x = x.unsqueeze(1)  # Add channel dimension, shape: (batch, 1, num_channels, seq_len)

        # CNN layers
        out = self.conv1(x)
        out = self.conv2(out)
        out = self.pool(out)

        print("Shape after convolution and pooling:", out.shape)

        # Flatten
        out = out.view(batch, -1)
        print("Flattened shape:", out.shape)

        # Fully connected layer
        out = self.fc1(out)
        out = out.unsqueeze(1)  # Add time dimension for LSTM

        # LSTM
        lstm_out, _ = self.lstm(out)
        if seq_lengths is None:
            seq_lengths = torch.tensor([1] * batch).to(x.device)  # Default sequence length
        lstm_out = last_relevant_pytorch(lstm_out, seq_lengths, batch_first=True)

        # Final classification layer
        logits = self.fc2(lstm_out)
        return logits


if __name__ == "__main__":
    batch_size = 2
    seq_len = 1024
    num_channels = 22

    # Instantiate and test the model
    net = CNN_LSTM(num_classes=2).cuda()
    x = torch.randn(batch_size, num_channels, seq_len).cuda()
    output = net(x)

    print("Final output shape:", output.shape)
    summary(net, (num_channels, seq_len))
