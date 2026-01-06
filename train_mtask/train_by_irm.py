import argparse
import os
import sys

from sklearn.manifold import TSNE

from Demo_mtask import DTnet_mtask
from train_mtask.lossFunction.bayesian_irm import BayesianInvariancePenaltyLoss

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import random
import time
from datetime import datetime
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from matplotlib import pyplot as plt
from scipy.stats import chi2_contingency
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score, roc_curve, cohen_kappa_score
from torch import optim
from dataLoad.EEGDataset import custom_data_loaders
from model_demo.Demo_spatial import DTNet_Spatial
from train_stable.Demo_stable import DTNet_Stable
from utils.Loss.Cb_focalloss import CB_loss
from train_mtask.lossFunction.coral import CorrelationAlignmentLoss as CORAL_loss


def get_model_stats(model):
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return f"Model structure:\n{model}\n\nNumber of trainable parameters: {num_params}"


def setup_seed(seed):
    """
    设置随机种子 42 3407 114514 23051215 20000411
    """
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = True


def calculate_samples_per_class(train_loader, num_classes):
    """统计训练集中的每个类别的样本数量"""
    samples_per_cls = [0] * num_classes
    for _, labels in train_loader:
        for label in labels:
            samples_per_cls[label] += 1
    return samples_per_cls


def train_bayesian_irm(model, train_dataloader, optimizer, criterion, trade_off_irm, ndomain, mean=1.0, stddev=0.1):
    """
    使用改进的贝叶斯 IRM 损失的训练函数
    参数:
        exp_model: 待训练的模型
        train_dataloader: 数据加载器
        optimizer: 优化器
        criterion: 交叉熵损失函数
        trade_off_irm: 贝叶斯 IRM 损失的权重系数
        ndomain: 将每个批次划分的子域数
        mean: 贝叶斯 IRM 中 scale 的均值
        stddev: 贝叶斯 IRM 中 scale 的标准差
    返回:
        epoch_loss: 平均损失
        epoch_accuracy: 准确率
    """

    # 使用贝叶斯 IRM 损失
    bayesian_irm_loss = BayesianInvariancePenaltyLoss(mean=mean, stddev=stddev)

    model.train()
    running_loss = 0.0
    correct_predictions = 0
    total_predictions = 0
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for inputs, labels in train_dataloader:
        inputs, labels = inputs.to(device).float(), labels.to(device).long()

        optimizer.zero_grad()
        outputs, feature, _ = model(inputs)  # 获得输出的概率和特征
        loss_ce = criterion(outputs, labels)

        # 初始化贝叶斯 IRM 损失
        loss_penalty = 0

        # 将输出和标签按照域划分成多个子批次
        outputs_chunked = outputs.chunk(ndomain, dim=0)
        labels_chunked = labels.chunk(ndomain, dim=0)

        # 遍历每个子域，计算贝叶斯 IRM 损失并累加
        for y_per_domain, labels_per_domain in zip(outputs_chunked, labels_chunked):
            # 计算贝叶斯 IRM 损失（normalized by ndomain）
            loss_penalty += bayesian_irm_loss(y_per_domain, labels_per_domain) / ndomain

        # 计算总损失（交叉熵损失 + 加权贝叶斯 IRM 损失）
        loss = loss_ce + trade_off_irm * loss_penalty

        # 反向传播和优化
        loss.backward()
        optimizer.step()

        # 累加损失和准确性统计
        running_loss += loss.item()
        _, predicted = torch.max(outputs, 1)
        total_predictions += labels.size(0)
        correct_predictions += (predicted == labels).sum().item()

    # 计算平均损失和准确率
    epoch_loss = running_loss / len(train_dataloader)
    epoch_accuracy = correct_predictions / total_predictions

    return epoch_loss, epoch_accuracy


def evaluate(model, val_dataloader, criterion):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with torch.no_grad():
        for inputs, labels in val_dataloader:
            inputs, labels = inputs.float(), labels.long()
            inputs, labels = inputs.to(device), labels.to(device)

            outputs, _, _ = model(inputs)
            loss = criterion(outputs, labels)
            running_loss += loss.item()

            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    return running_loss / len(val_dataloader), correct / total


def evaluate_test(model, test_dataloader, criterion, num_samples=10):
    model.eval()
    test_running_loss = 0.0
    test_accuracy = 0
    test_total = 0
    total_predicted = []
    total_labels = []
    total_probabilities = []  # 用于存储每个样本的预测概率
    sample_predictions = []
    all_features = []
    all_labels = []
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 记录样本的检测时间和检测的样本
    total_time = 0.0
    total_samples = 0

    with torch.no_grad():
        for inputs, labels in test_dataloader:
            inputs, labels = inputs.to(device).float(), labels.to(device).long()

            start_time = time.time()  # 开始时间
            outputs, features, _ = model(inputs)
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
            total_predicted += predicted.to('cpu').numpy().tolist()
            total_labels += labels.to('cpu').numpy().tolist()
            total_probabilities += probabilities.to('cpu').numpy().tolist()

            all_features.append(features.cpu().numpy())
            all_labels.append(labels.cpu().numpy())

            # 随机选取一部分样本存储到对应的列表中
            if len(sample_predictions) < num_samples:
                indices = random.sample(range(len(labels)), min(len(labels), num_samples - len(sample_predictions)))
                for j in indices:
                    sample_predictions.append((predicted[j].item(), labels[j].item()))

    all_features = np.concatenate(all_features, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)

    avg_test_loss = test_running_loss / len(test_dataloader)
    test_acc = test_accuracy / test_total

    # 计算其他评估指标
    conf_matrix = confusion_matrix(total_labels, total_predicted)
    TN, FP, FN, TP = conf_matrix.ravel()

    sensitivity = TP / (TP + FN) if (TP + FN) != 0 else 0
    specificity = TN / (TN + FP) if (TN + FP) != 0 else 0
    f1 = (2 * TP) / (2 * TP + FP + FN) if (2 * TP + FP + FN) != 0 else 0

    # 计算AUC
    fpr, tpr, thresholds = roc_curve(total_labels, total_probabilities)
    auc = roc_auc_score(total_labels, total_probabilities)  # 使用概率而不是预测标签
    # 计算 p-value
    # 计算 chi-square p-value
    if np.any(conf_matrix == 0):
        print("Confusion matrix contains zeros, skipping chi-square test.")
        p_value = None
    else:
        chi2, p_value, _, _ = chi2_contingency(conf_matrix)
    # 计算 Kappa 值
    kappa = cohen_kappa_score(total_labels, total_predicted)

    # Calculate average inference time per sample
    avg_inference_time = total_time / total_samples
    print(f"Average inference time per sample: {avg_inference_time:.6f} seconds")

    return avg_test_loss, test_acc, total_predicted, total_labels, sample_predictions, sensitivity, specificity, f1, auc, p_value, kappa,all_features, all_labels


def plot_tsne(features, labels, save_path=None):
    """
    绘制 t-SNE 可视化图并保存

    Args:
        features (numpy.ndarray): 模型提取的特征向量 (N, D)
        labels (numpy.ndarray): 样本对应的标签 (N,)
        save_path (str, optional): 保存路径。如果提供，将保存 t-SNE 图像到该路径
    """
    print("Performing t-SNE visualization...")
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    features_tsne = tsne.fit_transform(features)
    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(features_tsne[:, 0], features_tsne[:, 1], c=labels, cmap='tab10', alpha=0.8)
    plt.colorbar(scatter, label='Class')
    plt.title("t-SNE Visualization")
    plt.xlabel("t-SNE Component 1")
    plt.ylabel("t-SNE Component 2")

    if save_path:
        # 确保保存路径的文件夹存在
        os.makedirs(save_path, exist_ok=True)
        tsne_save_path = os.path.join(save_path, "tsne_visualization.png")
        plt.savefig(tsne_save_path)
        print(f"t-SNE plot saved to {tsne_save_path}")
    plt.show()


def plot_metrics(epochs, train_loss, val_loss, train_acc, val_acc, save_path=None):
    plt.figure(figsize=(10, 5))
    plt.plot(range(1, epochs + 1), train_loss, label='Training Loss')
    plt.plot(range(1, epochs + 1), val_loss, label='Validation Loss')
    plt.plot(range(1, epochs + 1), train_acc, label='Training Accuracy')
    plt.plot(range(1, epochs + 1), val_acc, label='Validation Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Value')
    plt.title('Training and Validation Loss/Accuracy')
    plt.legend()
    if save_path:
        plt.savefig(os.path.join(save_path, 'metrics_plot.png'))
    plt.show()


def plot_confusion_matrix(conf_matrix, class_names, save_path=None):
    conf_matrix_percent = conf_matrix.astype('float') / conf_matrix.sum(axis=1)[:, np.newaxis] * 100
    plt.figure(figsize=(10, 8))
    sns.heatmap(conf_matrix_percent, annot=True, fmt='.2f', cmap='Blues', xticklabels=class_names,
                yticklabels=class_names)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix (%)')
    if save_path:
        plt.savefig(os.path.join(save_path, 'confusion_matrix.png'))
    plt.show()


# Save training information
def save_training_info(file_name, content):
    current_directory = os.getcwd()
    save_directory = os.path.dirname(file_name)
    if not os.path.exists(save_directory):
        os.makedirs(save_directory)
    file_path = os.path.join(current_directory, file_name)
    with open(file_path, 'w') as file:
        file.write(content)


def main(args):
    # 设置随机种子
    setup_seed(args.seed)

    # 检查GPU是否可用
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory Allocated: {torch.cuda.memory_allocated(0)} bytes")
        print(f"GPU Memory Cached: {torch.cuda.memory_reserved(0)} bytes")
        torch.cuda.empty_cache()
    else:
        device = torch.device("cpu")
        print("Using CPU")

    train_dataloader, val_dataloader, test_dataloader, test_dataset = custom_data_loaders(args.data_dir,
                                                                                          batch_size=args.batch_size)

    print("train:", len(train_dataloader.dataset))
    print("val:", len(val_dataloader.dataset))
    print("test:", len(test_dataloader.dataset))

    train_iter = iter(train_dataloader)
    first_batch = next(train_iter)
    first_data, first_label = first_batch[0][0], first_batch[1][0]
    print("First data sample shape:", first_data.shape)
    print("First label:", first_label)

    # 初始化模型
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # exp_model = EEG_Atcn(eeg_chans=args.enc_in, samples=args.seq_len, n_classes=args.out_dim).to(device)
    model = DTnet_mtask(eeg_chans=args.enc_in, samples=args.seq_len, n_classes=args.out_dim).to(device)
    model_stats = get_model_stats(model)
    # print(model_stats)
    # criterion = nn.CrossEntropyLoss()
    criterion = CB_loss(beta=0.99, gamma=2.0)
    optimizer = optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.999), weight_decay=args.weight_decay,
                           amsgrad=False)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.6)

    # Early stopping variables 早停机制
    best_val_acc = 0.0  # 用于跟踪最佳验证准确率
    best_val_loss = float('inf')
    best_model = None
    early_stop_counter = 0
    early_stop_patience = args.patience  # 提前停止的耐心值，根据需要调整

    loss_train_array, loss_val_array = [], []

    starting_time = datetime.now()
    dt_string = starting_time.strftime("%Y-%m-%d-%H-%M")
    print("Starting date and time =", dt_string)

    # train
    loss_train_array = []
    accuracy_train_array = []
    loss_val_array = []
    accuracy_val_array = []

    for epoch in range(1, args.epochs + 1):
        epoch_start_time = time.time()
        # 清理GPU缓存
        torch.cuda.empty_cache()

        # 训练模型并记录损失和准确度
        train_loss, train_accuracy = train_bayesian_irm(model, train_dataloader, optimizer, criterion, trade_off_irm=args.trade_irm,ndomain=args.ndomain)
        loss_train_array.append(train_loss)
        accuracy_train_array.append(train_accuracy)

        # 在验证集上评估模型并记录损失和准确度
        val_loss, val_accuracy = evaluate(model, val_dataloader, criterion)
        loss_val_array.append(val_loss)
        accuracy_val_array.append(val_accuracy)

        # Check for early stopping using double criteria (loss and accuracy) 双重早停机制
        # 　条件：1.当前val损失 < 之前最小损失　2.当前准确性 ≥ 之前最佳准确性
        if val_loss < best_val_loss and val_accuracy >= best_val_acc:
            best_val_loss = val_loss
            best_val_acc = val_accuracy
            best_model = model.state_dict()
            early_stop_counter = 0  # 重置计时器
        else:
            early_stop_counter += 1

        # Trigger early stopping
        if early_stop_counter >= early_stop_patience:
            print(f"Early stopping triggered at epoch {epoch}.")
            break

        scheduler.step()

        elapsed = time.time() - epoch_start_time
        if epoch % args.print_freq == 0:
            print('-' * 130)
            print(f'| end of epoch {epoch:3d} | time: {elapsed:5.2f}s | '
                  f'| training loss {train_loss:5.3f} | validation loss {val_loss:5.3f} '
                  f'| training accuracy {train_accuracy:5.3f} | validation accuracy {val_accuracy:5.3f} ')
            print('-' * 130)

    # Save the exp_model
    if best_model is not None:
        model.load_state_dict(best_model)

    model_save_relative_path = args.savemodel
    current_directory = os.getcwd()
    model_save_path = os.path.join(current_directory, model_save_relative_path)
    model_save_directory = os.path.dirname(model_save_path)
    if not os.path.exists(model_save_directory):
        os.makedirs(model_save_directory)
    torch.save(model.state_dict(), model_save_path)

    # 在训练结束后进行测试评估
    test_loss, test_acc, total_predicted, total_labels, sample_predictions, sensitivity, specificity, f1, auc, p_value, kappa,all_features, all_labels = evaluate_test(
        model, test_dataloader, criterion)

    if args.plot:
        plot_tsne(all_features, all_labels, save_path=args.plot_path)

    if args.plot:
        plot_metrics(len(loss_train_array), loss_train_array, loss_val_array, accuracy_train_array, accuracy_val_array,
                     save_path=args.plot_path)

        # 绘制并保存混淆矩阵
        conf_matrix = confusion_matrix(total_labels, total_predicted)
        plot_confusion_matrix(conf_matrix, test_dataset.classes, save_path=args.plot_path)

    # Print classification report
    print(classification_report(total_labels, total_predicted, target_names=test_dataset.classes, zero_division=0))

    # save training info
    dt_string = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    training_info = f"Training start time: {dt_string}\n" + \
                    f"Number of parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad)}\n\n" + \
                    f"Training Loss: {loss_train_array}\n\n" + \
                    f"Validation Loss: {loss_val_array}\n\n" + \
                    f"Test Loss: {test_loss:5.3f}\n\n" + \
                    f"Training Accuracy: {accuracy_train_array}\n\n" + \
                    f"Validation Accuracy: {accuracy_val_array}\n\n" + \
                    f"Test Accuracy: {test_acc:8.3f}\n\n" + \
                    f"Sensitivity: {sensitivity:8.3f}\n\n" + \
                    f"Specificity: {specificity:8.3f}\n\n" + \
                    f"F1 Score: {f1:8.3f}\n\n" + \
                    f"AUC: {auc:8.3f}\n\n" + \
                    f"P-Value: {p_value if p_value is not None else 'N/A'}\n\n" + \
                    f"Kappa: {kappa:8.3f}\n\n" + \
                    f"Classification Report:\n{classification_report(total_labels, total_predicted, target_names=test_dataset.classes, zero_division=0)}\n"

    save_training_info('../modelStat/training_info.txt', training_info)
    print("Training Done! \n Best exp_model.pth is saved.")

    print('=' * 89)
    print(f'| End of training | test loss {test_loss:5.3f} | '
          f'test acc {test_acc:8.4f} | sensitivity {sensitivity:8.3f} | '
          f'specificity {specificity:8.3f} | f1 score {f1:8.3f} | auc {auc:8.3f}| '
          f'kappa {kappa:8.3f}')
    print('=' * 89)

    test_samples = list(test_dataset)
    random_samples = random.sample(test_samples, 5)

    # 对随机选择的样本进行预测
    for sample, true_label in random_samples:
        sample = sample.unsqueeze(0).to(device)  # 添加批次维度并将数据移动到设备上
        model.eval()
        with torch.no_grad():
            output, _, _ = model(sample)
            _, predicted = torch.max(output, 1)
            print(f"Random Sample: Predicted Label: {predicted.item()}, True Label: {true_label}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train My_Model")
    parser.add_argument('--data_dir', type=str, default=r'E:\Data\chbmit\CHB-Ch-Se\Test_18ch', help='data directory')
    parser.add_argument('--batch_size', type=int, default=32, help='batch size')
    parser.add_argument('--seq_len', type=int, default=1024, help='seq length for eeg')
    parser.add_argument('--out_dim', type=int, default=2, help='classes')
    parser.add_argument('--enc_in', type=int, default=18, help='channels for eeg')
    parser.add_argument('--lr', type=float, default=1e-4, help='initial learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-4, help='Weight decay for optimizer')
    parser.add_argument('--epochs', type=int, default=200, help='epochs')
    parser.add_argument('--seed', type=int, default=2022, help='Random seed for reproducibility')
    parser.add_argument('--print_freq', type=int, default=10, help='Print frequency of training details')
    parser.add_argument('--savemodel', type=str, default="../modelStat/final_model.pth", help='save exp_model file_name')
    parser.add_argument('--patience', type=int, default=20, help='early stop patience')
    parser.add_argument('--ndomain', type=int, default=4, help='domain in dataset')
    parser.add_argument('--trade_irm', type=float, default=1e-3, help='center_loss_weight')
    parser.add_argument('--plot', type=bool, default='True', help='save plots')
    parser.add_argument('--plot_path', type=str, default='../modelStat/train_byirm_plots', help='path to save plots')
    args = parser.parse_args()
    main(args)
