import argparse
import os
from scipy.stats import chi2_contingency
from torch.utils.data import Dataset, DataLoader
import numpy as np
import torch
from model_demo.Demo_spatial import DTNet_Spatial
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import time
import random
from sklearn.metrics import classification_report, roc_curve, roc_auc_score, cohen_kappa_score

from train_mtask.Demo_mtask_n import DTnet_mtask
from utils.Loss.Cb_focalloss import CB_loss

# test patients
def load_model(model, model_path):
    """
    加载模型权重
    """
    if os.path.isfile(model_path):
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

        for class_index, class_name in enumerate(self.classes):
            class_dir = os.path.join(root_dir, class_name)
            if os.path.isdir(class_dir):
                for file_name in os.listdir(class_dir):
                    if file_name.endswith('.npy'):
                        file_path = os.path.join(class_dir, file_name)
                        data = np.load(file_path)
                        self.data.append((data, class_index))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        data, label = self.data[idx]
        data = torch.tensor(data, dtype=torch.float32)
        return data, label


def load_test_data(root_dir, batch_size):
    """
    加载测试数据集
    """
    test_dataset = EEGTestDataset(root_dir)
    test_dataloader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    return test_dataloader, test_dataset


# def plot_confusion_matrix(cm, classes, save_path):
#     """
#     绘制并保存混淆矩阵（以样本数量显示）
#     Args:
#         cm: 混淆矩阵
#         classes: 类别名称列表
#         save_path: 保存混淆矩阵的路径
#     """
#     plt.figure(figsize=(8, 6))
#     plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
#     plt.title('Confusion Matrix')
#     plt.colorbar()
#
#     tick_marks = np.arange(len(classes))
#     plt.xticks(tick_marks, classes, rotation=45)
#     plt.yticks(tick_marks, classes)
#
#     thresh = cm.max() / 2.
#     # 在每个格子上显示数值
#     for i in range(cm.shape[0]):  # 行
#         for j in range(cm.shape[1]):  # 列
#             plt.text(j, i, format(cm[i, j], 'd'),
#                      horizontalalignment="center",
#                      color="white" if cm[i, j] > thresh else "black")
#
#     plt.ylabel('True label')
#     plt.xlabel('Predicted label')
#     plt.tight_layout()
#
#     # 保存混淆矩阵图
#     os.makedirs(os.path.dirname(save_path), exist_ok=True)
#     plt.savefig(save_path)
#     print(f"Confusion matrix saved to {save_path}")
#     plt.close()

# def plot_confusion_matrix(cm, classes, save_path):
#     """
#     绘制并保存混淆矩阵（以百分比显示）
#     Args:
#         cm: 混淆矩阵
#         classes: 类别名称列表
#         save_path: 保存混淆矩阵的路径
#     """
#     plt.figure(figsize=(8, 6))
#     plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
#     plt.title('Confusion Matrix')
#     plt.colorbar()
#
#     tick_marks = np.arange(len(classes))
#     plt.xticks(tick_marks, classes, rotation=45)
#     plt.yticks(tick_marks, classes)
#
#     # 将混淆矩阵元素转换为百分比形式
#     cm_percentage = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
#
#     thresh = cm_percentage.max() / 2.
#     # 在每个格子上显示百分比
#     for i in range(cm_percentage.shape[0]):  # 行
#         for j in range(cm_percentage.shape[1]):  # 列
#             plt.text(j, i, format(cm_percentage[i, j], '.2f') + '%',
#                      horizontalalignment="center",
#                      color="white" if cm_percentage[i, j] > thresh else "black")
#
#     plt.ylabel('True label')
#     plt.xlabel('Predicted label')
#     plt.tight_layout()
#
#     # 保存混淆矩阵图
#     os.makedirs(os.path.dirname(save_path), exist_ok=True)
#     plt.savefig(save_path)
#     print(f"Confusion matrix saved to {save_path}")
#     plt.close()
def plot_confusion_matrix(cm, classes, save_path):
    """
    绘制并保存混淆矩阵（以小数显示，保留两位小数）
    Args:
        cm: 混淆矩阵
        classes: 类别名称列表
        save_path: 保存混淆矩阵的路径
    """
    plt.figure(figsize=(8, 6))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Confusion Matrix')
    plt.colorbar()

    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=45)
    plt.yticks(tick_marks, classes)

    # 将混淆矩阵标准化为小数形式
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    thresh = cm_normalized.max() / 2.
    # 在每个格子上显示小数值，保留两位小数
    for i in range(cm_normalized.shape[0]):  # 行
        for j in range(cm_normalized.shape[1]):  # 列
            plt.text(j, i, format(cm_normalized[i, j], '.2f'),
                     horizontalalignment="center",
                     color="white" if cm_normalized[i, j] > thresh else "black")

    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.tight_layout()

    # 保存混淆矩阵图
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path)
    print(f"Confusion matrix saved to {save_path}")
    plt.close()



def evaluate_test(model, test_dataloader, criterion, num_samples=10, tsne_save_path=None, cm_save_path=None):
    model.eval()
    test_running_loss = 0.0
    test_accuracy = 0
    test_total = 0
    total_predicted = []
    total_labels = []
    total_probabilities = []  # 用于存储每个样本的预测概率
    features = []  # 用于存储每个样本的特征
    sample_predictions = []
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 记录样本的检测时间和检测的样本
    total_time = 0.0
    total_samples = 0

    with torch.no_grad():
        for inputs, labels in test_dataloader:
            inputs, labels = inputs.to(device).float(), labels.to(device).long()

            start_time = time.time()  # 开始时间
            outputs, feature, _ = model(inputs)  # 假设feature是模型中间层的特征
            end_time = time.time()  # 结束时间
            inference_time = end_time - start_time
            total_time += inference_time
            total_samples += labels.size(0)  # 计算单个样本检测时间

            loss = criterion(outputs, labels)
            test_running_loss += loss.item()

            # 获取预测类别和对应的概率
            probabilities = torch.softmax(outputs, dim=1)[:, 1]  # 获取正样本类的概率
            _, predicted = torch.max(outputs.data, 1)

            test_total += labels.size(0)
            test_accuracy += (predicted == labels).sum().item()
            total_predicted += predicted.cpu().numpy().tolist()
            total_labels += labels.cpu().numpy().tolist()
            total_probabilities += probabilities.cpu().numpy().tolist()

            # 存储每个样本的特征，用于t-SNE可视化
            features.append(feature.cpu().numpy())

            # 随机选取一部分样本存储到对应的列表中
            if len(sample_predictions) < num_samples:
                indices = random.sample(range(len(labels)), min(len(labels), num_samples - len(sample_predictions)))
                for j in indices:
                    sample_predictions.append((predicted[j].item(), labels[j].item()))

    avg_test_loss = test_running_loss / len(test_dataloader)
    test_acc = test_accuracy / test_total

    # 计算其他评估指标
    conf_matrix = confusion_matrix(total_labels, total_predicted)
    TN, FP, FN, TP = conf_matrix.ravel()

    sensitivity = TP / (TP + FN) if (TP + FN) != 0 else 0
    specificity = TN / (TN + FP) if (TN + FP) != 0 else 0
    f1 = (2 * TP) / (2 * TP + FP + FN) if (2 * TP + FP + FN) != 0 else 0

    # 计算 G-Mean
    g_mean = np.sqrt(sensitivity * specificity)

    # 计算AUC
    fpr, tpr, thresholds = roc_curve(total_labels, total_probabilities)
    auc = roc_auc_score(total_labels, total_probabilities)  # 使用概率而不是预测标签

    # Calculate Kappa coefficient
    kappa = cohen_kappa_score(total_labels, total_predicted)

    # Average inference time per sample
    avg_inference_time = total_time / total_samples
    print(f"Average inference time per sample: {avg_inference_time:.6f} seconds")

    # Optionally, generate and save t-SNE visualization
    if tsne_save_path:
        features = np.concatenate(features, axis=0)  # 将所有特征合并为一个大的数组
        labels = np.array(total_labels)

        # 使用 t-SNE 降维
        tsne = TSNE(n_components=2, random_state=42)
        features_2d = tsne.fit_transform(features)

        # 保存 t-SNE 可视化图
        os.makedirs(os.path.dirname(tsne_save_path), exist_ok=True)
        plt.figure(figsize=(10, 8))
        scatter = plt.scatter(features_2d[:, 0], features_2d[:, 1], c=labels, cmap='viridis', alpha=0.7)
        plt.colorbar(scatter, ticks=[0, 1], label='Class')
        plt.xlabel("t-SNE Dimension 1")
        plt.ylabel("t-SNE Dimension 2")
        plt.title("t-SNE Visualization of Test Features")
        plt.savefig(tsne_save_path)
        print(f"t-SNE visualization saved to {tsne_save_path}")

    # Optionally, save confusion matrix visualization
    if cm_save_path:
        plot_confusion_matrix(conf_matrix, ['Normal', 'Seizure'], cm_save_path)

    # Return all metrics and results
    return avg_test_loss, test_acc, total_predicted, total_labels, sample_predictions, sensitivity, specificity, f1, auc, g_mean, kappa


def main(args):
    # 检查 GPU 是否可用
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 加载数据集
    test_dataloader, test_dataset = load_test_data(args.data_dir, batch_size=args.batch_size)
    print(f"Loaded test dataset with {len(test_dataset)} samples.")

    # 初始化模型
    model = DTnet_mtask(eeg_chans=args.enc_in, samples=args.seq_len, n_classes=args.out_dim).to(device)

    # 加载预训练模型权重
    model = load_model(model, args.model_path)

    # loss
    criterion = CB_loss(beta=0.99, gamma=2.0)

    # 评估模型并绘制 t-SNE 可视化
    avg_test_loss, test_acc, total_predicted, total_labels, sample_predictions, sensitivity, specificity, f1, auc, g_mean, kappa = evaluate_test(
        model, test_dataloader, criterion, tsne_save_path=args.tsne_save_path, cm_save_path=args.cm_save_path)

    # 打印评估结果
    print(f"Test Loss: {avg_test_loss:.4f}")
    print(f"Test Accuracy: {test_acc:.4f}")
    print(f"Sensitivity: {sensitivity:.4f}")
    print(f"Specificity: {specificity:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print(f"AUC: {auc:.4f}")
    print(f"g_mean: {g_mean:.4f}")
    print(f"Kappa: {kappa:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Pre-trained Model on Test Set")
    parser.add_argument('--data_dir', type=str, default=r'E:\Data\chbmit\CHB-new\chb01s\test', help='data directory')
    parser.add_argument('--batch_size', type=int, default=32, help='batch size for testing')
    parser.add_argument('--seq_len', type=int, default=1024, help='sequence length for EEG')
    parser.add_argument('--out_dim', type=int, default=2, help='number of classes')
    parser.add_argument('--enc_in', type=int, default=18, help='number of EEG channels')
    parser.add_argument('--model_path', type=str, default=r'../modelStat/final_model.pth',
                        help='path to pre-trained model .pth file')
    parser.add_argument('--tsne_save_path', type=str, default='../modelStat/tsne_visualization.png',
                        help='path to save t-SNE visualization')
    parser.add_argument('--cm_save_path', type=str, default='../modelStat/confusion_matrix.png',
                        help='path to save confusion matrix visualization')
    args = parser.parse_args()
    main(args)
