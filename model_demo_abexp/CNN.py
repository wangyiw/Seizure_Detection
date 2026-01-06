import torch
import torch.nn as nn
import torch.nn.functional as F
from torchinfo import summary


class CNNModel(nn.Module):
    def __init__(self, eeg_chans, samples, n_classes):
        super(CNNModel, self).__init__()

        self.features = nn.Sequential(
            nn.BatchNorm2d(1),
            nn.Conv2d(1, 16, kernel_size=(3, 3), padding=0),  # Reduced out_channels
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 1)),

            nn.BatchNorm2d(16),
            nn.Conv2d(16, 32, kernel_size=(3, 3), padding=0),  # Reduced out_channels
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 1)),

            nn.BatchNorm2d(32),
            nn.Conv2d(32, 32, kernel_size=(3, 3), padding=0),  # Reduced out_channels
            nn.ReLU()
        )

        # Dynamically compute the size after the feature extractor
        with torch.no_grad():
            sample_input = torch.randn(1, 1, eeg_chans, samples)
            flattened_size = self.features(sample_input).view(-1).shape[0]

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.6),  # Increased dropout
            nn.Linear(flattened_size, 64),  # Reduced size
            nn.Linear(64, n_classes)
        )

    def forward(self, x):
        if len(x.shape) == 3:  # Add channel dimension if missing
            x = x.unsqueeze(1)

        x = self.features(x)
        x = self.classifier[:-1](x)  # Extract features
        logits = self.classifier[-1:](x)  # Final classification layer
        return F.softmax(logits, dim=-1), x  # Return classification and features


if __name__ == "__main__":
    batch_size = 64
    model = CNNModel(eeg_chans=22, samples=1024, n_classes=2).cuda()
    summary(model, (batch_size, 22, 1024))
