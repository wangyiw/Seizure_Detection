import argparse
import os
import sys
from train_mtask.train_func import *
from model_Demo2.Demo_repConv import DTNet_repConv
from train_mtask.Demo_mtask import DTnet_mtask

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
from train_mtask.lossFunction.scl import SupConLoss as SCL_Loss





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


def train_multi_task(model, train_dataloader, optimizer, criterion, trade_off_coral, trade_off_scl, ndomain, num_selected_domains):
    """
    多任务训练，结合CE, CORAL 和 SCL 损失
    """
    model.train()
    coral_loss_fn = CORAL_loss()
    scl_loss_fn = SCL_Loss()
    running_loss = 0.0
    correct_predictions = 0
    total_predictions = 0
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for inputs, labels in train_dataloader:
        inputs, labels = inputs.to(device).float(), labels.to(device).long()

        optimizer.zero_grad()
        outputs, feats, proj = model(inputs)  # 获取模型的输出、特征和投影
        loss_ce = criterion(outputs, labels)  # CE损失

        # CORAL损失计算
        feats_chunked = feats.chunk(ndomain, dim=0)
        if len(feats_chunked) < ndomain:  # 检查子块数是否满足预期
            print(f"Warning: Expected {ndomain} domains, but got {len(feats_chunked)}. Skipping this batch.")
            continue

        loss_coral = 0
        # 遍历所有域组合，计算 CORAL 损失
        for i in range(ndomain):
            for j in range(i + 1, ndomain):
                f_i = feats_chunked[i]
                f_j = feats_chunked[j]
                loss_coral += coral_loss_fn(f_i, f_j)
        loss_coral /= (ndomain * (ndomain - 1)) / 2  # 平均 CORAL 损失

        # SCL损失计算
        with torch.no_grad():
            sorted_labels, indices = torch.sort(labels)
            sorted_proj = proj[indices]
            intervals = []
            prev_label = sorted_labels[0]
            for idx, label in enumerate(sorted_labels):
                if label != prev_label:
                    intervals.append(idx)
                    prev_label = label
            intervals.append(len(labels))

        lam = random.uniform(0.9, 1.0)
        mix1 = torch.zeros_like(proj)
        mix2 = torch.zeros_like(proj)
        ex = 0
        for end in intervals:
            shuffle_indices1 = torch.randperm(end - ex) + ex
            shuffle_indices2 = torch.randperm(end - ex) + ex
            mix1[ex:end] = proj[shuffle_indices1]
            mix2[ex:end] = proj[shuffle_indices2]
            ex = end

        p1 = lam * proj + (1 - lam) * mix1
        p2 = lam * proj + (1 - lam) * mix2
        paired_proj = torch.cat([p1.unsqueeze(1), p2.unsqueeze(1)], dim=1)
        loss_scl = scl_loss_fn(paired_proj, labels)  # SCL损失

        # 总损失
        loss = loss_ce + trade_off_coral * loss_coral + trade_off_scl * loss_scl
        loss.backward()
        optimizer.step()

        # 累加损失和准确率
        running_loss += loss.item()
        _, predicted = torch.max(outputs, 1)
        total_predictions += labels.size(0)
        correct_predictions += (predicted == labels).sum().item()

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
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 记录样本的检测时间和检测的样本
    total_time = 0.0
    total_samples = 0

    with torch.no_grad():
        for inputs, labels in test_dataloader:
            inputs, labels = inputs.to(device).float(), labels.to(device).long()

            start_time = time.time()  # 开始时间
            outputs, _, _ = model(inputs)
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

    for epoch in range(1, args.epochs + 1):
        epoch_start_time = time.time()
        # 清理GPU缓存
        torch.cuda.empty_cache()

        # 训练模型并记录损失和准确度
        train_loss, train_accuracy = train_multi_task(model, train_dataloader, optimizer, criterion,
                                               trade_off_coral=args.trade_coral,trade_off_scl=args.trade_scl,ndomain=args.ndomain,num_selected_domains=4)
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
    parser.add_argument('--trade_coral', type=float, default=1e-3, help='trade_irm')
    parser.add_argument('--trade_scl', type=float, default=1e-3, help='trade_irm')
    args = parser.parse_args()
    main(args)
