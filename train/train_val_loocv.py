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
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score, roc_curve, cohen_kappa_score
from torch import optim
from model import DTNet
from model_demo.Demo_double import DTNet_Demo2
from model_demo.Demo_sinc import DTNet_Demo_sinc
from model_demo.Demo_spatial import DTNet_Spatial
from train_loocv.dataLoad.EEGDataset_hloocv import EEGDataset_hlooc
from utils.Loss.FocalLoss import focal_loss

"""
留一法的训练，train-val=8:2 
"""


def get_model_stats(model):
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return f"Model structure:\n{model}\n\nNumber of trainable parameters: {num_params}"


def setup_seed(seed):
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
    total_probabilities = []
    sample_predictions = []
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with torch.no_grad():
        for inputs, labels in test_dataloader:
            inputs, labels = inputs.to(device).float(), labels.to(device).long()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            test_running_loss += loss.item()

            probabilities = torch.softmax(outputs, dim=1)[:, 1]
            _, predicted = torch.max(outputs.data, 1)

            test_total += labels.size(0)
            test_accuracy += (predicted == labels).sum().item()
            total_predicted += predicted.to('cpu').numpy().tolist()
            total_labels += labels.to('cpu').numpy().tolist()
            total_probabilities += probabilities.to('cpu').numpy().tolist()

            if len(sample_predictions) < num_samples:
                indices = random.sample(range(len(labels)), min(len(labels), num_samples - len(sample_predictions)))
                for j in indices:
                    sample_predictions.append((predicted[j].item(), labels[j].item()))

    avg_test_loss = test_running_loss / len(test_dataloader)
    test_acc = test_accuracy / test_total

    conf_matrix = confusion_matrix(total_labels, total_predicted)
    TN, FP, FN, TP = conf_matrix.ravel()

    sensitivity = TP / (TP + FN) if (TP + FN) != 0 else 0
    specificity = TN / (TN + FP) if (TN + FP) != 0 else 0
    f1 = (2 * TP) / (2 * TP + FP + FN) if (2 * TP + FP + FN) != 0 else 0

    fpr, tpr, thresholds = roc_curve(total_labels, total_probabilities)
    auc = roc_auc_score(total_labels, total_probabilities)
    if np.any(conf_matrix == 0):
        print("Confusion matrix contains zeros, skipping chi-square test.")
        p_value = None
    else:
        chi2, p_value, _, _ = chi2_contingency(conf_matrix)
    kappa = cohen_kappa_score(total_labels, total_predicted)

    return avg_test_loss, test_acc, total_predicted, total_labels, sample_predictions, sensitivity, specificity, f1, auc, p_value, kappa, conf_matrix


def plot_confusion_matrix(conf_matrix, classes, title):
    conf_matrix = conf_matrix.astype('float') / conf_matrix.sum(axis=1)[:, np.newaxis]
    plt.figure(figsize=(10, 8))
    sns.heatmap(conf_matrix, annot=True, fmt='.4%', cmap='Blues', xticklabels=classes, yticklabels=classes)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title(title)
    plt.show()


def plot_loss_accuracy_curve(losses, accuracies, title):
    plt.figure(figsize=(10, 5))
    plt.plot(range(1, len(losses) + 1), losses, label='Loss')
    plt.plot(range(1, len(accuracies) + 1), accuracies, label='Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Value')
    plt.title(title)
    plt.legend()
    plt.show()


def main(args):
    setup_seed(args.seed)

    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory Allocated: {torch.cuda.memory_allocated(0)} bytes")
        print(f"GPU Memory Cached: {torch.cuda.memory_reserved(0)} bytes")
        torch.cuda.empty_cache()
    else:
        device = torch.device("cpu")
        print("Using CPU")

    dataset = EEGDataset_hlooc(args.data_dir)

    overall_test_results = []
    overall_conf_matrix = np.zeros((2, 2))
    all_train_losses, all_train_accuracies = [], []
    all_val_losses, all_val_accuracies = [], []

    for fold_idx, (train_dataloader, val_dataloader, test_dataloader) in enumerate(
            dataset.hloocv_data_loaders(batch_size=args.batch_size, seed=args.seed)):

        print(f"Starting LOOCV fold {fold_idx + 1}/{len(dataset.session_map)}")
        print(
            f"Training set size: {len(train_dataloader.dataset)}, Validation set size: {len(val_dataloader.dataset)}, Testing set size: {len(test_dataloader.dataset)}")
        print('-' * 89)

        model = DTNet_Spatial(eeg_chans=args.enc_in, samples=args.seq_len, n_classes=args.out_dim).to(device)
        model_stats = get_model_stats(model)

        # criterion = nn.CrossEntropyLoss()
        criterion = focal_loss(alpha=0.25, gamma=2.0, num_classes=args.out_dim, size_average=True)  # Focal loss
        optimizer = optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.999), weight_decay=args.weight_decay,
                               amsgrad=False)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.6)

        best_val_acc = 0.0
        best_val_loss = float('inf')
        best_model = None
        early_stop_counter = 0
        early_stop_patience = args.patience

        current_fold_train_loss, current_fold_train_accuracy = [], []
        current_fold_val_loss, current_fold_val_accuracy = [], []

        for epoch in range(1, args.epochs + 1):
            epoch_start_time = time.time()
            torch.cuda.empty_cache()

            train_loss, train_accuracy = train(model, train_dataloader, optimizer, criterion)
            current_fold_train_loss.append(train_loss)
            current_fold_train_accuracy.append(train_accuracy)

            val_loss, val_accuracy = evaluate(model, val_dataloader, criterion)
            current_fold_val_loss.append(val_loss)
            current_fold_val_accuracy.append(val_accuracy)

            # Check for early stopping using double criteria (loss and accuracy) 双重早停机制
            # 　条件：1.当前val损失 < 之前最小损失　2.当前准确性 ≥ 之前最佳准确性
            if val_loss < best_val_loss and val_accuracy >= best_val_acc:
                best_val_loss = val_loss
                best_val_acc = val_accuracy
                best_model = model.state_dict()
                early_stop_counter = 0
            else:
                early_stop_counter += 1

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

        all_train_losses.extend(current_fold_train_loss)
        all_train_accuracies.extend(current_fold_train_accuracy)
        all_val_losses.extend(current_fold_val_loss)
        all_val_accuracies.extend(current_fold_val_accuracy)

        if best_model is not None:
            model.load_state_dict(best_model)

        test_results = evaluate_test(model, test_dataloader, criterion)  # 测试结果最终
        overall_test_results.append(test_results)

        test_loss, test_acc, _, _, _, sensitivity, specificity, f1, auc, p_value, kappa, conf_matrix = test_results
        overall_conf_matrix += conf_matrix

        print('=' * 89)
        print(f'| End of fold {fold_idx + 1} | test loss {test_loss:5.3f} | '
              f'test acc {test_acc:8.3f} | sensitivity {sensitivity:8.3f} | '
              f'specificity {specificity:8.3f} | f1 score {f1:8.3f} | auc {auc:8.3f}| '
              f'kappa {kappa:8.3f}')
        print('=' * 89)

        # Plot confusion matrix for each fold
        plot_confusion_matrix(conf_matrix, classes=dataset.classes, title=f'Confusion Matrix Fold {fold_idx + 1}')
        # Plot loss and accuracy curves for each fold
        plot_loss_accuracy_curve(current_fold_train_loss, current_fold_train_accuracy,
                                 title=f'Loss and Accuracy Fold {fold_idx + 1}')

    avg_test_loss = np.mean([result[0] for result in overall_test_results])
    avg_test_acc = np.mean([result[1] for result in overall_test_results])
    avg_sensitivity = np.mean([result[5] for result in overall_test_results])
    avg_specificity = np.mean([result[6] for result in overall_test_results])
    avg_f1 = np.mean([result[7] for result in overall_test_results])
    avg_auc = np.mean([result[8] for result in overall_test_results])
    # 处理 p_value 为 None 的情况
    valid_p_values = [result[9] for result in overall_test_results if result[9] is not None]
    if valid_p_values:
        avg_p_value = np.mean(valid_p_values)
    else:
        avg_p_value = None
    avg_kappa = np.mean([result[10] for result in overall_test_results])

    print('=' * 89)
    print(f'| End of LOOCV | avg test loss {avg_test_loss:5.3f} | '
          f'avg test acc {avg_test_acc:8.3f} | avg sensitivity {avg_sensitivity:8.3f} | '
          f'avg specificity {avg_specificity:8.3f} | avg f1 score {avg_f1:8.3f} | avg auc {avg_auc:8.3f}| '
          f'avg kappa {avg_kappa:8.3f}')
    print('=' * 89)

    # Plot final confusion matrix
    plot_confusion_matrix(overall_conf_matrix, classes=dataset.classes, title='Overall Confusion Matrix (LOOCV)')
    # Plot final loss and accuracy curves
    plot_loss_accuracy_curve(all_train_losses, all_train_accuracies, title='Overall Training Loss and Accuracy (LOOCV)')
    plot_loss_accuracy_curve(all_val_losses, all_val_accuracies, title='Overall Validation Loss and Accuracy (LOOCV)')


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
