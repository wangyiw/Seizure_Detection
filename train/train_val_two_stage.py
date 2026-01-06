import argparse
import copy
import os
import random
import time
from datetime import datetime

import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from matplotlib import pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
from torch import optim

from dataLoad.EEGDataset import custom_data_loaders
from model import DTNet



def get_model_stats(model):
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return f"Model structure:\n{model}\n\nNumber of trainable parameters: {num_params}"


def setup_seed(seed):
    '''
    设置随机种子，确保实验可复现性
    '''
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = True


def train(model, train_dataloader, optimizer, criterion):
    model.train()
    running_loss = 0.0
    correct_predictions = 0
    total_predictions = 0
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for inputs, labels in train_dataloader:
        inputs, labels = inputs.to(device).float(), labels.to(device).long()

        optimizer.zero_grad()

        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

        # 计算准确度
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

            outputs = model(inputs)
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
    sample_predictions = []
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with torch.no_grad():
        for inputs, labels in test_dataloader:

            inputs, labels = inputs.to(device).float(), labels.to(device).long()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            test_running_loss += loss.item()

            _, predicted = torch.max(outputs.data, 1)
            test_total += labels.size(0)
            test_accuracy += (predicted == labels).sum().item()
            total_predicted += predicted.to('cpu').numpy().tolist()
            total_labels += labels.to('cpu').numpy().tolist()

            # 随机选取一部分样本存储到对应的列表中
            if len(sample_predictions) < num_samples:
                indices = random.sample(range(len(labels)), min(len(labels), num_samples - len(sample_predictions)))
                for j in indices:
                    sample_predictions.append((predicted[j].item(), labels[j].item()))

    avg_test_loss = test_running_loss / len(test_dataloader)
    test_acc = test_accuracy / test_total

    return avg_test_loss, test_acc, total_predicted, total_labels, sample_predictions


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

    print("训练集数量:", len(train_dataloader.dataset))
    print("验证集数量:", len(val_dataloader.dataset))
    print("测试集数量:", len(test_dataloader.dataset))

    train_iter = iter(train_dataloader)
    first_batch = next(train_iter)
    first_data, first_label = first_batch[0][0], first_batch[1][0]
    print("First data sample shape:", first_data.shape)
    print("First label:", first_label)

    # 初始化模型
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DTNet(eeg_chans=args.enc_in, samples=args.seq_len, n_classes=args.out_dim).to(device)
    print(get_model_stats(model))

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.999), weight_decay=1e-4, amsgrad=False)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.6)

    # Early stopping variables 早停机制
    best_val_acc = 0.0  # 用于跟踪最佳验证准确率
    best_val_loss = float('inf')
    best_model = None
    optimizer_state = None
    early_stop_counter = 0
    early_stop_patience = args.patience  # 提前停止的耐心值，根据需要调整

    loss_train_array, loss_val_array = [], []

    starting_time = datetime.now()
    print("Starting date and time =", starting_time.strftime("%Y-%m-%d-%H-%M"))

    # train
    loss_train_array = []
    accuracy_train_array = []
    loss_val_array = []
    accuracy_val_array = []
    loss_test_array = []
    accuracy_test_array = []

    # First phase 训练第一阶段
    for epoch in range(1, args.epochs_first + 1):
        epoch_start_time = time.time()
        torch.cuda.empty_cache()

        # 训练模型并记录损失和准确度
        train_loss, train_accuracy = train(model, train_dataloader, optimizer, criterion)
        loss_train_array.append(train_loss)
        accuracy_train_array.append(train_accuracy)

        # 在验证集上评估模型并记录损失和准确度
        val_loss, val_accuracy = evaluate(model, val_dataloader, criterion)
        loss_val_array.append(val_loss)
        accuracy_val_array.append(val_accuracy)

        # Check for early stopping using double criteria (loss and accuracy)
        if val_loss < best_val_loss and val_accuracy >= best_val_acc:
            best_val_loss = val_loss
            best_val_acc = val_accuracy
            best_model = copy.deepcopy(model.state_dict())
            optimizer_state = copy.deepcopy(optimizer.state_dict())  # 保存优化器状态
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
                  f'| training loss {train_loss:5.3f} | validation loss {val_loss:5.3f} | '
                  f'| training accuracy {train_accuracy:5.3f} | validation accuracy {val_accuracy:5.3f} ')
            print('-' * 130)

    # Save the best exp_model from the first phase 保存第一阶段best exp_model
    if best_model is not None:
        model.load_state_dict(best_model)
        optimizer.load_state_dict(optimizer_state)

    # Second phase 训练第二阶段 使用第一阶段的最佳状态，更新scheduler 引入缓冲区
    # optimizer = optim.Adam(exp_model.parameters(), lr=args.lr * 0.1, betas=(0.9, 0.999), weight_decay=1e-4)
    # scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.95)
    second_phase_best_loss = best_val_loss  # 使用第一阶段最佳验证损失作为初始值
    buffer = 0.002  # 定义一个小的缓冲值
    for epoch in range(1, args.epochs_second + 1):
        epoch_start_time = time.time()
        torch.cuda.empty_cache()

        # 训练模型并记录损失和准确度
        train_loss, train_accuracy = train(model, train_dataloader, optimizer, criterion)
        loss_train_array.append(train_loss)
        accuracy_train_array.append(train_accuracy)

        # 在验证集上评估模型并记录损失和准确度
        val_loss, val_accuracy = evaluate(model, val_dataloader, criterion)
        loss_val_array.append(val_loss)
        accuracy_val_array.append(val_accuracy)

        # 如果验证集损失小于或等于第一阶段训练集上的最小损失，结束第二阶段
        if val_loss <= second_phase_best_loss-buffer:
            print(
                f"Stopping second phase at epoch {epoch}. Validation loss {val_loss} is less than or equal to best validation loss {second_phase_best_loss}.")
            break

        # 更新最佳验证损失
        if val_loss < second_phase_best_loss:
            second_phase_best_loss = val_loss
            best_model = model.state_dict()
        scheduler.step()

        elapsed = time.time() - epoch_start_time
        if epoch % args.print_freq == 0:
            print('-' * 130)
            print(f'| end of epoch {epoch:3d} | time: {elapsed:5.2f}s | '
                  f'| training loss {train_loss:5.3f} | validation loss {val_loss:5.3f} | '
                  f'| training accuracy {train_accuracy:5.3f} | validation accuracy {val_accuracy:5.3f} ')
            print('-' * 130)

    # Save the final exp_model
    if best_model is not None:
        model.load_state_dict(best_model)
        model_save_path = os.path.join(os.getcwd(), args.savemodel)
        torch.save(model.state_dict(), model_save_path)

    print("训练结束，模型和训练信息已保存。")

    # Evaluate the exp_model on mixed data after training
    test_loss, test_acc, total_predicted, total_labels, sample_predictions = evaluate_test(model, test_dataloader,
                                                                                           criterion)
    print('=' * 89)
    print(f'| End of training | test loss {test_loss:5.3f} | test acc {test_acc:8.3f}')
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
    plt.figure(figsize=(10, 8))
    sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', xticklabels=test_dataset.classes, yticklabels=test_dataset.classes)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train My_Model")
    parser.add_argument('--data_dir', type=str, default=r'E:\Data\chbmit\CHB-Ch-Se\Test_18ch', help='数据目录')
    parser.add_argument('--batch_size', type=int, default=32, help='批处理大小')
    parser.add_argument('--seq_len', type=int, default=1024, help='序列长度')
    parser.add_argument('--out_dim', type=int, default=2, help='classes')
    parser.add_argument('--enc_in', type=int, default=18, help='输入通道数')
    parser.add_argument('--lr', type=float, default=1e-4, help='学习率')
    parser.add_argument('--epochs_first', type=int, default=500, help='第一阶段的最大训练轮数')
    parser.add_argument('--epochs_second', type=int, default=200, help='第二阶段的最大训练轮数')
    parser.add_argument('--seed', type=int, default=2023, help='Random seed for reproducibility')
    parser.add_argument('--print_freq', type=int, default=10, help='Print frequency of training details')
    parser.add_argument('--savemodel', type=str, default="../modelStat/final_model.pth", help='save exp_model file_name')
    parser.add_argument('--patience', type=int, default=30, help='early stop patience')

    args = parser.parse_args()
    main(args)

