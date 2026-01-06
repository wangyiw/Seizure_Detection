import torch
import torch.nn as nn


class ShallowConvNetConfig(nn.Module):
    def __init__(self, node_size, time_series_size, num_classes, num_kernels=40):
        super(ShallowConvNetConfig, self).__init__(node_size=node_size,
                                                   time_series_size=time_series_size,
                                                   num_classes=num_classes)
        self.num_kernels = num_kernels


class ShallowConvNet(nn.Module):
    """
    Implementation of ShallowConvNet for EEG signal decoding.
    Based on the paper:
    "Deep learning with convolutional neural networks for EEG decoding and visualization"
    by R. T. Schirrmeister et al., Human Brain Mapping, 2017.
    """
    def __init__(self, config: ShallowConvNetConfig):
        super(ShallowConvNet, self).__init__()
        self.config = config

        # Feature extraction layers
        self.features = nn.Sequential(
            nn.Conv2d(1, config.num_kernels, (1, 25)),  # Temporal convolution
            nn.Conv2d(config.num_kernels, config.num_kernels, (config.node_size, 1), bias=False),  # Spatial convolution
            nn.BatchNorm2d(config.num_kernels)
        )

        # Pooling and dropout
        self.avgpool = nn.AvgPool2d(kernel_size=(1, 75), stride=(1, 15))
        self.dropout = nn.Dropout()

        # Classifier
        hidden_size = (((config.time_series_size - 25 + 1) - 75) // 15 + 1) * config.num_kernels
        self.classifier = nn.Linear(hidden_size, config.num_classes)

        # Loss function
        self.loss_fn = nn.CrossEntropyLoss()

    def forward(self, time_series, labels=None):
        """
        Forward pass for ShallowConvNet.
        Args:
            time_series (torch.Tensor): Input EEG data of shape (batch_size, node_size, time_series_size).
            labels (torch.Tensor, optional): Ground truth labels of shape (batch_size,).
        Returns:
            logits (torch.Tensor): Predicted class scores of shape (batch_size, num_classes).
            loss (torch.Tensor, optional): Cross-entropy loss if labels are provided.
        """
        time_series = time_series.unsqueeze(1)  # Add channel dimension
        hidden_state = self.features(time_series)
        hidden_state = torch.square(hidden_state)
        hidden_state = self.avgpool(hidden_state)
        hidden_state = torch.log(hidden_state.clamp(min=1e-7))  # Avoid log(0)
        hidden_state = self.dropout(hidden_state)
        features = torch.flatten(hidden_state, 1)
        logits = self.classifier(features)

        if labels is not None:
            loss = self.loss_fn(logits, labels)
            return logits, loss
        else:
            return logits

# Test code
if __name__ == "__main__":
    # Configuration for the model
    config = ShallowConvNetConfig(
        node_size=22,         # Number of EEG channels
        time_series_size=1024,  # Time series length
        num_classes=4,        # Number of classes
        num_kernels=40        # Number of convolution kernels
    )

    # Create the model
    model = ShallowConvNet(config)

    # Generate a random input tensor with the shape (32, 1, 22, 1024)
    input_tensor = torch.randn(32, 1, 22, 1024)  # Batch size of 32, 1 channel, 22 EEG channels, 1024 time points
    labels = torch.randint(0, 4, (32,))  # Random labels for 4 classes

    # Test the forward pass
    logits, loss = model(input_tensor, labels)

    # Print output shapes and loss
    print(f"Logits shape: {logits.shape}")  # Expected: (32, 4)
    print(f"Loss: {loss.item()}")