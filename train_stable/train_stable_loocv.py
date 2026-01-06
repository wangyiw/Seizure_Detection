import numpy as np
import os
import sys

from tqdm import tqdm

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from train_loocv.dataLoad.EEGDataset_loocv import EEGDataset_looc
from model import DTNet
from model_demo.Demo_spatial import DTNet_Spatial
from stable_utils import weight_learner
from Demo_stable import DTNet_Stable
from utils.Loss.Cb_focalloss import CB_loss
from utils.Loss.FocalLoss import focal_loss
from trainer import *

"""
train for loocv dataset 
留一法验证：train(n-1),mixed(1) ,train_acc->early stopping, 
stablenet框架下的loocv training
"""


def train(model, train_dataloader, optimizer, criterion, epoch, args):
    model.train()
    running_loss = 0.0
    correct_predictions = 0
    total_predictions = 0

    for inputs, labels in train_dataloader:
        inputs, labels = inputs.cuda(), labels.cuda()

        # 清除梯度
        optimizer.zero_grad()

        # 获取模型输出的两个特征
        fusionDecision, tcnFeature = model(inputs)

        # 确保 fusionDecision 是 [batch_size, num_classes] 形状
        if len(fusionDecision.shape) != 2 or fusionDecision.shape[1] != args.out_dim:
            raise ValueError(
                f"Model output shape {fusionDecision.shape} does not match expected shape [batch_size, num_classes].")

        # 检查是否需要初始化 `exp_model.pre_features` 和 `exp_model.pre_weight1`
        if model.pre_features is None or model.pre_weight1 is None:
            # 动态初始化 `pre_features` 和 `pre_weight1`，根据 tcnFeature 的维度进行设置
            model.pre_features = torch.zeros((len(train_dataloader.dataset), tcnFeature.size(1))).to(inputs.device)
            model.pre_weight1 = torch.ones((len(train_dataloader.dataset), 1)).to(inputs.device)

        cfeatures = tcnFeature  # 使用展平的特征作为重加权输入

        # 初始化样本权重
        if epoch >= args.epochp:
            weight1, model.pre_features, model.pre_weight1 = weight_learner(cfeatures, model.pre_features,
                                                                            model.pre_weight1, args, epoch)
        else:
            weight1 = torch.ones((cfeatures.size(0), 1)).cuda()  # 初始化权重形状为 (batch_size, 1)

        # 使用样本权重加权后的损失计算
        # 确保 loss 的形状与 weight1 的形状匹配
        loss = criterion(fusionDecision, labels).view(-1, 1)  # 原始损失 shape: [batch_size]
        # 确保 loss 是二维张量，形状为 (batch_size, 1)，与 weight1 形状匹配 将 loss 展平为 (batch_size, 1)
        # 确保 loss 与 weight1 的形状一致，然后逐元素相乘
        weighted_loss = torch.sum(loss * weight1)  # 计算加权损失

        # # 打印 weighted_loss 的形状以确保正确性
        # print(f"Weighted loss shape: {weighted_loss.shape}")

        # 反向传播和优化
        weighted_loss.backward()
        optimizer.step()

        running_loss += weighted_loss.item()

        # 计算准确度
        _, predicted = torch.max(fusionDecision, 1)
        total_predictions += labels.size(0)
        correct_predictions += (predicted == labels).sum().item()

    epoch_loss = running_loss / len(train_dataloader)
    epoch_accuracy = correct_predictions / total_predictions
    return epoch_loss, epoch_accuracy


#
# def evaluate(exp_model, val_dataloader, criterion):
#     exp_model.eval()
#     running_loss = 0.0
#     correct = 0
#     total = 0
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#
#     with torch.no_grad():
#         for inputs, labels in val_dataloader:
#             inputs, labels = inputs.float(), labels.long()
#             inputs, labels = inputs.to(device), labels.to(device)
#
#             outputs = exp_model(inputs)[0]
#             loss = criterion(outputs, labels)
#             running_loss += loss.item()
#
#             _, predicted = torch.max(outputs.data, 1)
#             total += labels.size(0)
#             correct += (predicted == labels).sum().item()
#
#     return running_loss / len(val_dataloader), correct / total


def evaluate_test(model, test_dataloader, criterion):
    """ 测试集评估 """
    model.eval()
    test_running_loss = 0.0
    test_accuracy = 0
    test_total = 0
    total_predicted = []
    total_labels = []
    total_probabilities = []  # 用于存储每个样本的预测概率
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 记录样本的检测时间和检测的样本
    total_time = 0.0
    total_samples = 0

    with torch.no_grad():
        for inputs, labels in test_dataloader:
            inputs, labels = inputs.to(device).float(), labels.to(device).long()

            start_time = time.time()  # 开始时间
            outputs = model(inputs)[0]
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

    avg_test_loss = test_running_loss / len(test_dataloader)
    test_acc = test_accuracy / test_total

    # 计算其他评估指标
    conf_matrix = confusion_matrix(total_labels, total_predicted)
    TN, FP, FN, TP = conf_matrix.ravel()
    sensitivity = TP / (TP + FN) if (TP + FN) != 0 else 0
    specificity = TN / (TN + FP) if (TN + FP) != 0 else 0
    f1 = (2 * TP) / (2 * TP + FP + FN) if (2 * TP + FP + FN) != 0 else 0
    auc = roc_auc_score(total_labels, total_probabilities)
    avg_inference_time = total_time / total_samples
    print(f"Average inference time per sample: {avg_inference_time:.6f} seconds")

    return avg_test_loss, test_acc, total_predicted, total_labels, sensitivity, specificity, f1, auc
    # return avg_test_loss, test_acc, sensitivity, specificity, f1, auc


def plot_confusion_matrix(conf_matrix, classes, fold_idx,save_path):
    """
    绘制混淆矩阵，并显示为百分比
    """
    plt.figure(figsize=(10, 8))
    sns.heatmap(conf_matrix, annot=True, fmt='.4%', cmap='Blues', xticklabels=classes, yticklabels=classes)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    # 如果 fold_idx 是 'Final'，则直接设置标题为 'Final Confusion Matrix'
    if isinstance(fold_idx, str) and fold_idx == 'Final':
        plt.title('Final Confusion Matrix')
    else:
        plt.title(f'Confusion Matrix (Fold {fold_idx + 1})')

    # plt.title(f'Confusion Matrix (Fold {fold_idx + 1})')
    if save_path is not None:
        plt.savefig(os.path.join(save_path, f'confusion_matrix_fold_{fold_idx + 1}.png'))
    plt.close()  # 关闭图像，释放内存


def plot_loss_accuracy_curve(losses, accuracies, fold_idx,save_path):
    """
    绘制损失和精确度曲线
    """
    plt.figure(figsize=(10, 5))
    plt.plot(range(1, len(losses) + 1), losses, label='Loss')
    plt.plot(range(1, len(accuracies) + 1), accuracies, label='Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Value')
    # plt.title(f'Loss and Accuracy (Fold {fold_idx + 1})')
    # 如果 fold_idx 是 'Final'，则直接设置标题为 'Final Loss and Accuracy'
    if isinstance(fold_idx, str) and fold_idx == 'Final':
        plt.title('Final Loss and Accuracy')
    else:
        plt.title(f'Loss and Accuracy (Fold {fold_idx + 1})')
    plt.legend()
    if save_path is not None:
        plt.savefig(os.path.join(save_path, f'confusion_matrix_fold_{fold_idx + 1}.png'))
    plt.close()  # 关闭图像，释放内存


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

    # 创建保存图形和模型权重的文件夹
    os.makedirs(args.plot_save_folder, exist_ok=True)
    os.makedirs(args.save_folder, exist_ok=True)

    dataset = EEGDataset_looc(args.data_dir)

    all_train_losses = []
    all_train_accuracies = []
    all_test_losses = []
    all_test_accuracies = []
    all_labels = []
    all_predictions = []
    all_sensitivities = []
    all_specificities = []
    all_f1_scores = []
    all_aucs = []

    best_model = None
    best_test_acc = 0.0

    progress = tqdm(total=len(dataset.session_map), desc="LOOCV Progress", unit="fold")

    for fold_idx, (train_dataloader, test_dataloader) in enumerate(
            dataset.loocv_data_loaders(args.batch_size, args.seed)):
        print(f"Starting LOOCV fold {fold_idx + 1}/{len(dataset.session_map)}")
        print('-' * 89)
        print(f"Training set size: {len(train_dataloader.dataset)}, Testing set size: {len(test_dataloader.dataset)}")

        model = DTNet_Stable(eeg_chans=args.enc_in, samples=args.seq_len, n_classes=args.out_dim).to(device)
        # 直接使用模型的两个输出特征
        model.pre_features = None  # 初始化时为 None，以便后续直接使用模型输出的特征
        model.pre_weight1 = None  # 初始化时为 None，以便后续动态调整

        # criterion = nn.CrossEntropyLoss()
        # criterion = focal_loss(alpha=0.2, gamma=2.0, num_classes=args.out_dim, size_average=True)  # Focal loss
        criterion = CB_loss(beta=0.99, gamma=2.0)
        optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.6)

        best_train_acc = 0.0
        best_train_loss = float('inf')
        early_stop_counter = 0
        current_fold_train_loss = []
        current_fold_train_accuracy = []

        min_delta = 1e-4  # 损失的最小变化

        for epoch in range(1, args.epochs + 1):
            epoch_start_time = time.time()
            train_loss, train_accuracy = train(model, train_dataloader, optimizer, criterion, epoch, args)
            scheduler.step()

            current_fold_train_loss.append(train_loss)
            current_fold_train_accuracy.append(train_accuracy)

            # 检查是否是最佳损失，记录并重置计数器
            if best_train_loss - train_loss > min_delta:
                best_train_loss = train_loss
                best_model = model.state_dict()  # 保存最佳模型
                early_stop_counter = 0  # 重置计数器
            else:
                early_stop_counter += 1  # 增加计数器

            # 早停判断
            if early_stop_counter >= args.patience:
                print(f"Early stopping triggered at epoch {epoch}.")
                break

            elapsed = time.time() - epoch_start_time
            if epoch % args.print_freq == 0:
                print(f'| end of epoch {epoch:3d} | time: {elapsed:5.2f}s | '
                      f'| training loss {train_loss:5.3f} | training accuracy {train_accuracy:5.3f} ')

        all_train_losses.extend(current_fold_train_loss)
        all_train_accuracies.extend(current_fold_train_accuracy)

        model.load_state_dict(best_model)

        test_loss, test_acc, total_labels, total_predicted, sensitivity, specificity, f1, auc = evaluate_test(
            model, test_dataloader, criterion)

        # 保存每一折的模型权重
        model_save_path = os.path.join(args.save_folder, f"model_fold_{fold_idx + 1}.pth")
        torch.save(best_model, model_save_path)
        print(f"Saved exp_model for fold {fold_idx + 1} at {model_save_path}")

        all_test_losses.append(test_loss)
        all_test_accuracies.append(test_acc)
        all_specificities.append(total_labels)
        all_specificities.append(total_predicted)
        all_sensitivities.append(sensitivity)
        all_specificities.append(specificity)
        all_f1_scores.append(f1)
        all_aucs.append(auc)

        print(f"Fold {fold_idx + 1} - Test Loss: {test_loss:.4f}, Test Accuracy: {test_acc:.4f} | "
              f"Sensitivity: {sensitivity:.4f} | Specificity: {specificity:.4f} | "
              f"F1 Score: {f1:.4f} | AUC: {auc:.4f}")
        print('-' * 130)

        if test_acc > best_test_acc:
            best_test_acc = test_acc
            best_model = model.state_dict()

        # 计算并绘制混淆矩阵
        conf_matrix = confusion_matrix(total_labels, total_predicted)
        conf_matrix = conf_matrix.astype('float') / conf_matrix.sum(axis=1)[:, np.newaxis]  # 转换为百分比
        if args.plot:
            plot_confusion_matrix(conf_matrix, dataset.classes, fold_idx,save_path=args.plot_folder)
            # 绘制损失和精确度曲线
            plot_loss_accuracy_curve(current_fold_train_loss, current_fold_train_accuracy, fold_idx,
                                     save_path=args.plot_folder)
        progress.update(1)

    progress.close()  # close tqdm

    if best_model is not None:
        model_save_relative_path = args.savemodel
        current_directory = os.getcwd()
        model_save_path = os.path.join(current_directory, model_save_relative_path)
        model_save_directory = os.path.dirname(model_save_path)
        if not os.path.exists(model_save_directory):
            os.makedirs(model_save_directory)
        torch.save(best_model, model_save_path)

    avg_test_loss = np.mean(all_test_losses)
    avg_test_acc = np.mean(all_test_accuracies)
    avg_sensitivity = np.mean(all_sensitivities)
    avg_specificity = np.mean(all_specificities)
    avg_f1 = np.mean(all_f1_scores)
    avg_auc = np.mean(all_aucs)

    # print(f"Average Test Loss: {avg_test_loss:.4f}, Average Test Accuracy: {avg_test_acc:.4f}")
    # print(f"Average Sensitivity: {avg_sensitivity:.4f}, Average Specificity: {avg_specificity:.4f}")
    # print(f"Average F1 Score: {avg_f1:.4f}, Average AUC: {avg_auc:.4f}, Average Kappa: {avg_kappa:.4f}")
    print(f"Average Test Loss: {avg_test_loss:.4f} | Test Accuracy: {avg_test_acc:.4f} | "
          f"Sensitivity: {avg_sensitivity:.4f} | Specificity: {avg_specificity:.4f} | "
          f"F1 Score: {avg_f1:.4f} | AUC: {avg_auc:.4f}")
    print('-' * 130)

    # 最终混淆矩阵
    final_conf_matrix = confusion_matrix(all_labels, all_predictions)
    final_conf_matrix = final_conf_matrix.astype('float') / final_conf_matrix.sum(axis=1)[:, np.newaxis]  # 转换为百分比
    plot_confusion_matrix(final_conf_matrix, dataset.classes, fold_idx='Final',save_path=args.plot_folder)

    # 最终损失和精确度曲线
    if args.plot:
        plt.figure(figsize=(10, 5))
        plt.plot(range(1, len(all_train_losses) + 1), all_train_losses, label='Train Loss')
        plt.plot(range(1, len(all_train_accuracies) + 1), all_train_accuracies, label='Train Accuracy')
        plt.plot(range(1, len(all_test_losses) + 1), all_test_losses, label='Test Loss')
        plt.plot(range(1, len(all_test_accuracies) + 1), all_test_accuracies, label='Test Accuracy')
        plt.xlabel('Fold')
        plt.ylabel('Value')
        plt.title('Overall Loss and Accuracy (LOOCV)')
        plt.legend()
        plt.show()
    print(classification_report(all_labels, all_predictions, target_names=dataset.classes, zero_division=0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train My_Model")
    parser.add_argument('--data_dir', type=str, default=r'E:\Data\chbmit\CHB-Ch-Se\Test_18ch', help='data directory')
    parser.add_argument('--batch_size', type=int, default=32, help='batch size')
    parser.add_argument('--seq_len', type=int, default=1024, help='seq length for eeg')
    parser.add_argument('--out_dim', type=int, default=2, help='classes')
    parser.add_argument('--enc_in', type=int, default=18, help='channels for eeg')
    parser.add_argument('--lr', type=float, default=1e-4, help='initial learning rate')
    parser.add_argument('--lrbl', type=float, default=1e-4, help='initial learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-4, help='Weight decay for optimizer')
    parser.add_argument('--epochs', type=int, default=200, help='epochs')
    parser.add_argument('--epochp', type=int, default=0, help='epochp')
    parser.add_argument('--epochb', type=int, default=20, help='权重学习的循环次数')
    parser.add_argument('--num_f', type=int, default=5, help='Number of features after random fourier mapping')
    parser.add_argument('--sum', type=bool, default=True, help='Sum the features after fourier mapping or not')
    parser.add_argument('--decay_pow', type=float, default=2.0, help='Power for weight decay in weight regularization')
    parser.add_argument('--lambdap', type=float, default=0.5,
                        help='Weight balance for correlation loss and regularization loss')
    parser.add_argument('--lambda_decay_rate', type=float, default=1, help='Decay rate for lambda parameter')
    parser.add_argument('--lambda_decay_epoch', type=int, default=5,
                        help='Number of epochs after which lambda decay starts')
    parser.add_argument('--min_lambda_times', type=float, default=0.1,
                        help='Minimum value for lambda as a fraction of initial lambda')
    parser.add_argument('--first_step_cons', type=float, default=0.1,
                        help='Step constant to limit the first epoch changes')
    parser.add_argument('--seed', type=int, default=2022, help='Random seed for reproducibility')
    parser.add_argument('--print_freq', type=int, default=10, help='Print frequency of training details')
    parser.add_argument('--savemodel', type=str, default="../modelStat/final_model.pth", help='save exp_model file_name')
    parser.add_argument('--save_folder', type=str, default="../modelFolder/loocv_stable",
                        help='Directory to save each fold exp_model weights')
    parser.add_argument('--plot_folder', type=str, default="../plots",
                        help='Directory to save all plot images')
    parser.add_argument('--patience', type=int, default=20, help='early stop patience')
    parser.add_argument('--plot', type=bool, default=False, help='plot for loss& contrix')
    parser.add_argument('--presave_ratio', type=float, default=0.90,
                        help='Preservation ratio for feature and weight updates')
    args = parser.parse_args()
    main(args)
