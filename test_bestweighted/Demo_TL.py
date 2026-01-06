import argparse
import os
import torch
from torch import optim
from torch.utils.data import Dataset, DataLoader
import numpy as np


from model_demo.Demo_spatial import DTNet_Spatial
from sklearn.metrics import classification_report, confusion_matrix
from utils.Loss.Cb_focalloss import CB_loss


# 定义选择通道的函数
def load_selected_channels(file_path, selected_channels):
    """
    从npy文件中加载选择的通道数据。

    参数:
    - file_path (str): .npy 文件的路径
    - selected_channels (list): 选择的通道索引列表

    返回:
    - selected_data (numpy array): 选择后的通道数据
    """
    try:
        data = np.load(file_path)  # 假设数据形状为 (B, C, T)
        num_channels = data.shape[1]
        if max(selected_channels) >= num_channels:
            raise ValueError(f"所选择的通道索引超出范围，数据通道数为 {num_channels}")
        # 选择指定的通道
        selected_data = data[selected_channels, :]
        return selected_data
    except Exception as e:
        print(f"Error loading or processing the .npy file: {e}")
        return None


# 自定义 Dataset 类，支持通道选择
class EEGDataset(Dataset):
    def __init__(self, root_dir, selected_channels):
        self.root_dir = root_dir
        self.selected_channels = selected_channels
        self.data = []
        self.classes = ['Normal', 'Seizure']
        # 遍历 Normal 和 Seizure 文件夹
        for class_index, class_name in enumerate(self.classes):
            class_dir = os.path.join(root_dir, class_name)
            if os.path.isdir(class_dir):
                for file_name in os.listdir(class_dir):
                    if file_name.endswith('.npy'):  # 只读取 .npy 文件
                        file_path = os.path.join(class_dir, file_name)
                        data = load_selected_channels(file_path, self.selected_channels)
                        if data is not None:
                            self.data.append((data, class_index))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        data, label = self.data[idx]
        data = torch.tensor(data, dtype=torch.float32)  # 转换为 FloatTensor
        return data, label


# 加载测试数据
def load_data(data_dir, batch_size, selected_channels, split):
    """
    加载 train/val/test 数据集
    :param data_dir: 根目录，包含 train/val/test 子文件夹
    :param batch_size: 批次大小
    :param selected_channels: 选择的通道列表
    :param split: 数据集划分 (train, val, test)
    :return: DataLoader 对象
    """
    dataset_path = os.path.join(data_dir, split)
    dataset = EEGDataset(dataset_path, selected_channels)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=(split == 'train'))
    return dataloader, dataset


# 加载预训练权重，并跳过通道相关的部分
def load_pretrained_weights(model, model_path, selected_channels):
    """
    加载预训练模型权重，同时重新初始化与通道相关的层
    :param model: 当前模型实例
    :param model_path: 预训练模型的路径
    :param selected_channels: 选择的通道数量
    """
    state_dict = torch.load(model_path)

    # 过滤掉与通道相关的层（如 channel_weight 和 conv_depth）
    model_dict = model.state_dict()
    pretrained_dict = {k: v for k, v in state_dict.items() if k in model_dict and model_dict[k].shape == v.shape}

    # 更新模型的其余部分权重
    model_dict.update(pretrained_dict)
    model.load_state_dict(model_dict)
    print("Loaded pretrained exp_model weights (skipped channel-specific layers)")
    return model


# 进行微调
def train_model(model, train_dataloader, criterion, optimizer, num_epochs):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.train()

    for epoch in range(num_epochs):
        running_loss = 0.0
        total_predictions = []
        total_labels = []

        for inputs, labels in train_dataloader:
            inputs, labels = inputs.to(device), labels.to(device)

            # 前向传播
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)

            # 反向传播和优化
            loss.backward()
            optimizer.step()

            # 计算损失
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total_predictions.extend(predicted.cpu().numpy())
            total_labels.extend(labels.cpu().numpy())

        epoch_loss = running_loss / len(train_dataloader)
        print(f"Epoch [{epoch + 1}/{num_epochs}], Loss: {epoch_loss:.4f}")


    return model


# 测试模型并评估性能
def evaluate_test(model, test_dataloader, criterion):
    model.eval()
    total_predictions = []
    total_labels = []
    running_loss = 0
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with torch.no_grad():
        for inputs, labels in test_dataloader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            running_loss += loss.item()

            _, predicted = torch.max(outputs.data, 1)
            total_predictions.extend(predicted.cpu().numpy())
            total_labels.extend(labels.cpu().numpy())

    test_loss = running_loss / len(test_dataloader)
    test_acc = sum(np.array(total_predictions) == np.array(total_labels)) / len(total_labels)

    print(f"Test Loss: {test_loss}")
    print(f"Test Accuracy: {test_acc}")
    print("\nClassification Report:\n", classification_report(total_labels, total_predictions, zero_division=0))
    print("\nConfusion Matrix:\n", confusion_matrix(total_labels, total_predictions))


# 主函数
def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 加载测试数据
    # 加载 train/val/test 数据
    train_dataloader, train_dataset = load_data(args.data_dir, args.batch_size, args.selected_channels, 'train')
    val_dataloader, val_dataset = load_data(args.data_dir, args.batch_size, args.selected_channels, 'val')
    test_dataloader, test_dataset = load_data(args.data_dir, args.batch_size, args.selected_channels, 'test')

    print(f"Loaded train dataset with {len(train_dataset)} samples.")
    print(f"Loaded val dataset with {len(val_dataset)} samples.")
    print(f"Loaded test dataset with {len(test_dataset)} samples.")

    # 初始化模型，使用选择后的通道

    # 使用预训练权重并进行微调
    model = DTNet_Spatial(eeg_chans=len(args.selected_channels), samples=args.seq_len, n_classes=args.out_dim).to(device)
    model = load_pretrained_weights(model, args.model_path , args.selected_channels)
    for name,param in model.named_parameters():
        if 'channel_weight' not in name and 'conv_depth' not in name:
            param.requires_grad = False

    # 定义损失函数
    criterion = CB_loss(beta=0.99, gamma=2.0)
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=0.001)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.1)

    # 训练模型
    model = train_model(model, train_dataloader, criterion, optimizer, num_epochs=args.epochs)
    scheduler.step()

    # 评估模型
    print("\nValidation Results:")
    evaluate_test(model, val_dataloader, criterion)

    print("\nTest Results:")
    evaluate_test(model, test_dataloader, criterion)



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune Pre-trained Model on New Dataset with Selected Channels")
    parser.add_argument('--data_dir', type=str, default=r'E:\Data\chbmit\CHB-Ch-Se',
                        help='Root data directory containing train/val/test folders')
    parser.add_argument('--batch_size', type=int, default=32, help='batch size for training/testing')
    parser.add_argument('--seq_len', type=int, default=1024, help='sequence length for EEG')
    parser.add_argument('--out_dim', type=int, default=2, help='number of classes')
    parser.add_argument('--model_path', type=str, default=r'../modelStat/final_model.pth',
                        help='path to pre-trained exp_model .pth file')
    parser.add_argument('--selected_channels', type=int, nargs='+', default=[0, 2, 3, 4, 5, 6],
                        help='List of selected channel indices')
    # 训练轮数
    parser.add_argument('--epochs', type=int, default=20,help='Number of epochs for fine-tuning')
    # 学习率
    parser.add_argument('--lr', type=float, default=0.001,help='Learning rate for fine-tuning')
    # 模型保存路径
    parser.add_argument('--save_dir', type=str, default='./fine_tuned_models',help='Directory to save fine-tuned models')
    args = parser.parse_args()
    main(args)
