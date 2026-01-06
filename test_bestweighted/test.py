import argparse
import os
from torch.utils.data import Dataset, DataLoader
import numpy as np
import torch
from model_demo.Demo_spatial import DTNet_Spatial
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt

from train_mtask.Demo_mtask import DTnet_mtask
from utils.Loss.Cb_focalloss import CB_loss


# def load_checkpoint(exp_model, model_path):
#     """
#     加载模型和优化器的checkpoint
#     :param exp_model: 模型实例
#     :param model_path: 已保存的checkpoint文件路径
#     :return: 加载权重后的模型以及其他信息（如epoch、最佳验证集准确率等）
#     """
#     if os.path.isfile(model_path):
#         checkpoint = torch.load(model_path)
#         exp_model.load_state_dict(checkpoint['model_state_dict'])
#         print(f"Loaded exp_model weights from {model_path}")
#
#         # 还可以返回其他checkpoint内容，如果需要加载优化器或学习率调度器状态：
#         # optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
#         # scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
#
#         print(f"Checkpoint was trained for {checkpoint['epoch']} epochs, Best Validation Accuracy: {checkpoint['best_val_acc']:.3f}")
#         return exp_model, checkpoint
#     else:
#         print(f"Model file not found: {model_path}")
#         return exp_model, None
def load_model(model, model_path):
    """
    加载模型权重
    :param model: 模型实例
    :param model_path: 已训练的 .pth 文件路径
    :return: 加载权重后的模型
    """
    if os.path.isfile(model_path):
        # 如果保存的是 exp_model.state_dict()，就直接加载权重
        state_dict = torch.load(model_path)
        model.load_state_dict(state_dict)
        print(f"Loaded exp_model weights from {model_path}")
    else:
        print(f"Model file not found: {model_path}")
    return model


class EEGTestDataset(Dataset):
    def __init__(self, root_dir):
        self.root_dir = root_dir
        self.classes = ['Normal', 'Seizure']
        self.data = []

        # 遍历 Normal 和 Seizure 文件夹
        for class_index, class_name in enumerate(self.classes):
            class_dir = os.path.join(root_dir, class_name)
            if os.path.isdir(class_dir):
                for file_name in os.listdir(class_dir):
                    if file_name.endswith('.npy'):  # 只读取 .npy 文件
                        file_path = os.path.join(class_dir, file_name)
                        data = np.load(file_path)
                        self.data.append((data, class_index))  # 保存数据和对应的标签

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        data, label = self.data[idx]
        data = torch.tensor(data, dtype=torch.float32)  # 确保转换为 FloatTensor
        return data, label


def load_test_data(root_dir, batch_size):
    """
    加载测试数据集，文件结构为 test/Seizure 和 test/Normal。

    参数:
    - root_dir: 测试数据集的根目录
    - batch_size: 每个批次的大小
    """
    test_dataset = EEGTestDataset(root_dir)
    test_dataloader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return test_dataloader, test_dataset


def evaluate_test(model, test_dataloader, criterion):
    """
    在测试集上评估模型，并使用 t-SNE 绘制嵌入的可视化
    """
    model.eval()  # 设置为评估模式
    total_predictions = []
    total_labels = []
    features = []  # 用于存储特征嵌入
    running_loss = 0
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with torch.no_grad():  # 关闭梯度计算，节省内存和加速推理
        for inputs, labels in test_dataloader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs, features_layer, _ = model(inputs)  # 假设模型输出特征为 `features_layer`
            loss = criterion(outputs, labels)
            running_loss += loss.item()

            _, predicted = torch.max(outputs.data, 1)
            total_predictions.extend(predicted.cpu().numpy())
            total_labels.extend(labels.cpu().numpy())
            features.append(features_layer.cpu().numpy())  # 收集特征

    test_loss = running_loss / len(test_dataloader)
    test_acc = sum(np.array(total_predictions) == np.array(total_labels)) / len(total_labels)

    # 输出分类报告和混淆矩阵
    print("Test Loss:", test_loss)
    print("Test Accuracy:", test_acc)
    print("\nClassification Report:\n", classification_report(total_labels, total_predictions, zero_division=0))
    print("\nConfusion Matrix:\n", confusion_matrix(total_labels, total_predictions))

    # 将特征堆叠为一个矩阵
    features = np.concatenate(features, axis=0)
    labels = np.array(total_labels)

    # 使用 t-SNE 降维
    tsne = TSNE(n_components=2, random_state=42)
    features_2d = tsne.fit_transform(features)
    if tsne:
        # 绘制 t-SNE 散点图
        plt.figure(figsize=(10, 8))
        scatter = plt.scatter(features_2d[:, 0], features_2d[:, 1], c=labels, cmap='viridis', alpha=0.7)
        plt.colorbar(scatter, ticks=[0, 1], label='Class')
        plt.xlabel("t-SNE Dimension 1")
        plt.ylabel("t-SNE Dimension 2")
        plt.title("t-SNE Visualization of Test Features")
        plt.show()


def main(args):
    # 检查 GPU 是否可用
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 加载数据集
    test_dataloader, test_dataset = load_test_data(args.data_dir, batch_size=args.batch_size)
    print(f"Loaded test dataset with {len(test_dataset)} samples.")
    # 测试输出样本的形状和标签
    for data, label in test_dataloader:
        print(f"Data shape: {data.shape}, Label: {label}")
        break  # 只输出第一个批次

    # 初始化模型
    model = DTnet_mtask(eeg_chans=args.enc_in, samples=args.seq_len, n_classes=args.out_dim).to(device)

    # 加载预训练模型权重
    model = load_model(model, args.model_path)

    # loss
    criterion = CB_loss(beta=0.99, gamma=2.0)

    evaluate_test(model, test_dataloader, criterion)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Pre-trained Model on Test Set")
    parser.add_argument('--data_dir', type=str, default=r'E:\Data\chbmit\CHB-new\chb01s\test', help='data directory')
    parser.add_argument('--batch_size', type=int, default=32, help='batch size for testing')
    parser.add_argument('--seq_len', type=int, default=1024, help='sequence length for EEG')
    parser.add_argument('--out_dim', type=int, default=2, help='number of classes')
    parser.add_argument('--enc_in', type=int, default=18, help='number of EEG channels')
    parser.add_argument('--model_path', type=str, default=r'../modelStat/final_model.pth',
                        help='path to pre-trained exp_model .pth file')
    parser.add_argument('--tsne', type=bool, default=True, help='plot for t-sne')

    args = parser.parse_args()
    main(args)
