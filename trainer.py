import argparse
import os
import random
import time
from datetime import datetime

import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from matplotlib import pyplot as plt
from scipy.stats import chi2_contingency
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, roc_auc_score, cohen_kappa_score
from torch import optim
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


def train_base(model, train_dataloader, optimizer, criterion):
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


def evaluate_base(model, val_dataloader, criterion):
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


def evaluate_test_base(model, test_dataloader, criterion, num_samples=10):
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


def evaluate_test_all(model, test_dataloader, criterion, num_samples=10):
    model.eval()
    test_running_loss = 0.0
    test_accuracy = 0
    test_total = 0
    total_predicted = []
    total_labels = []
    total_probabilities = []  # 用于存储每个样本的预测概率
    sample_predictions = []
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with torch.no_grad():
        for inputs, labels in test_dataloader:
            inputs, labels = inputs.to(device).float(), labels.to(device).long()
            outputs = model(inputs)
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
    chi2, p_value, _, _ = chi2_contingency(conf_matrix)
    # 计算 Kappa 值
    kappa = cohen_kappa_score(total_labels, total_predicted)

    return avg_test_loss, test_acc, total_predicted, total_labels, sample_predictions, sensitivity, specificity, f1, auc, p_value, kappa


# Save training information
def save_training_info(file_name, content):
    current_directory = os.getcwd()
    save_directory = os.path.dirname(file_name)

    # Check if save_directory is not empty
    if save_directory:
        if not os.path.exists(save_directory):
            os.makedirs(save_directory)

    file_path = os.path.join(current_directory, file_name)
    with open(file_path, 'w') as file:
        file.write(content)
