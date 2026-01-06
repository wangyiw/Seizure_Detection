import argparse
import os
import random
import time
from datetime import datetime
import numpy as np
from matplotlib import pyplot as plt
import seaborn as sns
import PIL
import torch
import torch.nn as nn
from scipy.stats import chi2_contingency
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score, roc_curve, cohen_kappa_score
from torch import optim

from dataLoad.EEGDataset import custom_data_loaders
from model_demo.Demo_Stablenet import DTNet_Stablenet
from utils.Loss.Cb_focalloss import CB_loss
from utils.Loss.FocalLoss import focal_loss
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

save_dir = r"E:\Data\chbmit\grad_cam"

def save_feature_map(feature_map, layer_name, epoch, batch_idx):
    """
    可视化并保存特征图。

    参数:
    - feature_map: 模型中间层的特征图，可以是2D或3D的张量（例如 shape 为 (H, W) 或 (C, H, W)）。
    - layer_name: 层的名字，用于保存文件时命名。
    - epoch: 当前训练的 epoch。
    - batch_idx: 当前训练的 batch index。
    """
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    # 检查特征图形状，如果是 3D 的，则取第一个通道来可视化
    if len(feature_map.shape) == 3:  # (C, H, W)
        feature_map = feature_map[0]  # 只显示第一个通道的特征图

    # 使用 matplotlib 显示和保存特征图
    plt.figure(figsize=(8, 6))
    plt.imshow(feature_map, cmap='viridis')
    plt.title(f'{layer_name} Feature Map - Epoch {epoch}, Batch {batch_idx}')
    plt.colorbar()
    plt.axis('off')
    save_path = os.path.join(save_dir, f'{layer_name}_epoch{epoch}_batch{batch_idx}.png')
    plt.savefig(save_path)
    plt.close()
    print(f'Feature map saved at: {save_path}')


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


def train(model, train_dataloader, optimizer, criterion, epoch, save_dir="feature_maps"):
    model.train()
    running_loss = 0.0
    correct_predictions = 0
    total_predictions = 0
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for batch_idx, (inputs, labels) in enumerate(train_dataloader):
        inputs, labels = inputs.to(device).float(), labels.to(device).long()

        optimizer.zero_grad()

        # 前向传播，获取模型输出和中间特征
        outputs, tcnfeature = model(inputs)  # 假设模型返回输出和特征图
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = torch.max(outputs, 1)
        total_predictions += labels.size(0)
        correct_predictions += (predicted == labels).sum().item()

        # 每隔10个batch保存一次特征图
        if batch_idx % 10 == 0:
            save_feature_map(tcnfeature[0].detach().cpu().numpy(), 'tcnfeature', epoch, batch_idx)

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

            outputs,tcnfeature = model(inputs)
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
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 记录样本的检测时间和检测的样本
    total_time = 0.0
    total_samples = 0

    with torch.no_grad():
        for inputs, labels in test_dataloader:
            inputs, labels = inputs.to(device).float(), labels.to(device).long()

            start_time = time.time()  # 开始时间
            outputs ,tcnfeature = model(inputs)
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

    return avg_test_loss, test_acc, total_predicted, total_labels, sample_predictions, sensitivity, specificity, f1, auc, p_value, kappa


# def evaluate_test(exp_model, test_dataloader, criterion, num_samples=10):
#     exp_model.eval()
#     test_running_loss = 0.0
#     test_accuracy = 0
#     test_total = 0
#     total_predicted = []
#     total_labels = []
#     sample_predictions = []
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#
#     with torch.no_grad():
#         for inputs, labels in test_dataloader:
#
#             inputs, labels = inputs.to(device).float(), labels.to(device).long()
#             outputs = exp_model(inputs)
#             loss = criterion(outputs, labels)
#             test_running_loss += loss.item()
#
#             _, predicted = torch.max(outputs.data, 1)
#             test_total += labels.size(0)
#             test_accuracy += (predicted == labels).sum().item()
#             total_predicted += predicted.to('cpu').numpy().tolist()
#             total_labels += labels.to('cpu').numpy().tolist()
#
#             # 随机选取一部分样本存储到对应的列表中
#             if len(sample_predictions) < num_samples:
#                 indices = random.sample(range(len(labels)), min(len(labels), num_samples - len(sample_predictions)))
#                 for j in indices:
#                     sample_predictions.append((predicted[j].item(), labels[j].item()))
#
#     avg_test_loss = test_running_loss / len(test_dataloader)
#     test_acc = test_accuracy / test_total
#
#     return avg_test_loss, test_acc, total_predicted, total_labels, sample_predictions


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
    # exp_model = DTNet_Student(eeg_chans=args.enc_in, samples=args.seq_len, n_classes=args.out_dim).to(device)
    model = DTNet_Stablenet(eeg_chans=args.enc_in, samples=args.seq_len, n_classes=args.out_dim).to(device)
    model_stats = get_model_stats(model)
    # print(model_stats)

    # criterion = nn.CrossEntropyLoss()
    # criterion = focal_loss(alpha=0.25, gamma=2.0, num_classes=args.out_dim, size_average=True) # Focal loss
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
    # loss_test_array = []
    # accuracy_test_array = []

    for epoch in range(1, args.epochs + 1):
        epoch_start_time = time.time()
        # 清理GPU缓存
        torch.cuda.empty_cache()

        # 训练模型并记录损失和准确度
        train_loss, train_accuracy = train(model, train_dataloader, optimizer, criterion, epoch, save_dir)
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
    test_loss, test_acc, total_predicted, total_labels, sample_predictions, sensitivity, specificity, f1, auc, p_value, kappa = evaluate_test(
        model, test_dataloader, criterion)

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

    # loss and acc
    completed_epochs = len(loss_train_array)
    plt.figure(figsize=(10, 5))
    plt.plot(range(1, completed_epochs + 1), loss_train_array, label='Training Loss')
    plt.plot(range(1, completed_epochs + 1), loss_val_array, label='Val Loss')
    plt.plot(range(1, completed_epochs + 1), accuracy_train_array, label='Training Accuracy')
    plt.plot(range(1, completed_epochs + 1), accuracy_val_array, label='Val Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Value')
    plt.title('Loss and Accuracy')
    plt.legend()
    plt.show()

    # Print classification report
    print(classification_report(total_labels, total_predicted, target_names=test_dataset.classes, zero_division=0))

    # Plot confusion matrix
    conf_matrix = confusion_matrix(total_labels, total_predicted)
    # normalized matrix
    conf_matrix_percent = conf_matrix.astype('float') / conf_matrix.sum(axis=1)[:, np.newaxis] * 100
    plt.figure(figsize=(10, 8))
    sns.heatmap(conf_matrix_percent, annot=True, fmt='.2f', cmap='Blues', xticklabels=test_dataset.classes,
                yticklabels=test_dataset.classes)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix(%)')
    plt.show()

    test_samples = list(test_dataset)
    random_samples = random.sample(test_samples, 5)

    # 对随机选择的样本进行预测
    for sample, true_label in random_samples:
        sample = sample.unsqueeze(0).to(device)  # 添加批次维度并将数据移动到设备上
        model.eval()
        with torch.no_grad():
            output = model(sample)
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

    args = parser.parse_args()
    main(args)
