import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from tqdm import tqdm
from train_mtask.Demo_mtask import DTnet_mtask
from train_mtask.train_kfold.loader_kfold import EEGDataset_k
from trainer import *
from utils.Loss.Cb_focalloss import CB_loss
from train_mtask.lossFunction.birmloss import BayesianInvariancePenaltyLoss2

"""
10-fold Cross-validation for training
"""


def train_bayesian_irm(model, train_dataloader, optimizer, criterion, trade_off_irm, ndomain, mean=1.0, stddev=0.1):
    """
    使用贝叶斯 IRM 损失的训练函数
    参数:
        model: 待训练的模型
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
    bayesian_irm_loss = BayesianInvariancePenaltyLoss2(mean=mean, stddev=stddev)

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


def evaluate_test(model, test_dataloader, criterion):
    model.eval()
    test_running_loss = 0.0
    test_accuracy = 0
    test_total = 0
    total_predicted = []
    total_labels = []
    total_probabilities = []

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with torch.no_grad():
        for inputs, labels in test_dataloader:
            inputs, labels = inputs.to(device).float(), labels.to(device).long()
            outputs, _, _ = model(inputs)
            loss = criterion(outputs, labels)
            test_running_loss += loss.item()

            probabilities = torch.softmax(outputs, dim=1)[:, 1]
            _, predicted = torch.max(outputs.data, 1)

            test_total += labels.size(0)
            test_accuracy += (predicted == labels).sum().item()
            total_predicted += predicted.to('cpu').numpy().tolist()
            total_labels += labels.to('cpu').numpy().tolist()
            total_probabilities += probabilities.to('cpu').numpy().tolist()

    avg_test_loss = test_running_loss / len(test_dataloader)
    test_acc = test_accuracy / test_total

    conf_matrix = confusion_matrix(total_labels, total_predicted)
    TN, FP, FN, TP = conf_matrix.ravel()

    sensitivity = TP / (TP + FN) if (TP + FN) != 0 else 0
    specificity = TN / (TN + FP) if (TN + FP) != 0 else 0
    f1 = (2 * TP) / (2 * TP + FP + FN) if (2 * TP + FP + FN) != 0 else 0

    fpr, tpr, thresholds = roc_curve(total_labels, total_probabilities)
    auc = roc_auc_score(total_labels, total_probabilities)
    kappa = cohen_kappa_score(total_labels, total_predicted)

    return avg_test_loss, test_acc, total_predicted, total_labels, sensitivity, specificity, f1, auc, kappa


def plot_confusion_matrix(conf_matrix, classes, fold_idx, save_path):
    """
    绘制混淆矩阵，并显示为百分比
    """
    plt.figure(figsize=(10, 8))
    sns.heatmap(conf_matrix, annot=True, fmt='.4%', cmap='Blues', xticklabels=classes, yticklabels=classes)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    title = 'Final Confusion Matrix' if fold_idx == 'Final' else f'Confusion Matrix (Fold {fold_idx + 1})'
    plt.title(title)
    if fold_idx == 'Final':
        file_name = 'confusion_matrix_final.png'
    else:
        file_name = f'confusion_matrix_fold_{fold_idx + 1}.png'

    # 如果指定了保存路径，则保存图像
    if save_path is not None:
        plt.savefig(os.path.join(save_path, file_name))
    plt.close()  # 关闭图像，释放内存


def plot_loss_accuracy_curve(losses, accuracies, fold_idx, save_path):
    """
    绘制损失和精确度曲线
    """
    plt.figure(figsize=(10, 5))
    plt.plot(range(1, len(losses) + 1), losses, label='Loss')
    plt.plot(range(1, len(accuracies) + 1), accuracies, label='Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Value')
    if fold_idx == 'Final':
        plt.title('Final Loss and Accuracy')
        file_name = 'loss_accuracy_curve_final.png'
    else:
        plt.title(f'Loss and Accuracy (Fold {fold_idx + 1})')
        file_name = f'loss_accuracy_curve_fold_{fold_idx + 1}.png'

    plt.legend()
    # 如果指定了保存路径，则保存图像
    if save_path is not None:
        plt.savefig(os.path.join(save_path, file_name))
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

    os.makedirs(args.plot_folder, exist_ok=True)
    os.makedirs(args.save_folder, exist_ok=True)

    dataset = EEGDataset_k(args.data_dir)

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
    all_kappas = []

    best_model = None
    best_test_acc = 0.0

    progress = tqdm(total=args.num_folds, desc="Cross-validation Progress", unit="fold")

    for fold_idx, (train_dataloader, val_dataloader, test_dataloader) in enumerate(
            dataset.custom_data_loaders(args.batch_size, args.num_folds, args.seed)):
        print(f"Starting fold {fold_idx + 1}/{args.num_folds}")

        model = DTnet_mtask(eeg_chans=args.enc_in, samples=args.seq_len, n_classes=args.out_dim).to(device)
        criterion = CB_loss(beta=0.99, gamma=2.0)
        optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.6)

        # Early stopping variables 早停机制
        best_val_acc = 0.0  # 用于跟踪最佳验证准确率
        best_val_loss = float('inf')
        best_model = None
        early_stop_counter = 0
        early_stop_patience = args.patience  # 提前停止的耐心值，根据需要调整

        # 训练过程中的一些变量
        current_fold_train_loss = []
        current_fold_train_accuracy = []
        loss_train_array = []
        accuracy_train_array = []
        loss_val_array = []
        accuracy_val_array = []

        for epoch in range(1, args.epochs + 1):
            epoch_start_time = time.time()
            train_loss, train_accuracy = train_bayesian_irm(model, train_dataloader, optimizer, criterion,
                                                            trade_off_irm=args.trade_irm, ndomain=args.ndomain)
            scheduler.step()
            # 记录训练损失和准确率
            current_fold_train_loss.append(train_loss)
            current_fold_train_accuracy.append(train_accuracy)
            loss_train_array.append(train_loss)
            accuracy_train_array.append(train_accuracy)

            # 在验证集上评估模型
            val_loss, val_accuracy = evaluate(model, val_dataloader, criterion)
            loss_val_array.append(val_loss)
            accuracy_val_array.append(val_accuracy)

            # 提前停止逻辑
            if val_loss < best_val_loss and val_accuracy >= best_val_acc:
                best_val_loss = val_loss
                best_val_acc = val_accuracy
                best_model = model.state_dict()
                early_stop_counter = 0  # 重置计数器
            else:
                early_stop_counter += 1

            # 检查是否触发早停
            if early_stop_counter >= early_stop_patience:
                print(f"Early stopping triggered at epoch {epoch}.")
                break

            elapsed = time.time() - epoch_start_time
            if epoch % args.print_freq == 0:
                print(f'| end of epoch {epoch:3d} | time: {elapsed:5.2f}s | '
                      f'| training loss {train_loss:5.3f} | validation loss {val_loss:5.3f} '
                      f'| training accuracy {train_accuracy:5.3f} | validation accuracy {val_accuracy:5.3f}')
                print('-' * 130)

        all_train_losses.extend(current_fold_train_loss)
        all_train_accuracies.extend(current_fold_train_accuracy)

        model.load_state_dict(best_model)

        test_loss, test_acc, predicted, labels, sensitivity, specificity, f1, auc, kappa = evaluate_test(
            model, test_dataloader, criterion)

        # 保存每一折的模型权重
        model_save_path = os.path.join(args.save_folder, f"model_fold_{fold_idx + 1}.pth")
        torch.save(best_model, model_save_path)
        print(f"Saved model for fold {fold_idx + 1} at {model_save_path}")

        all_test_losses.append(test_loss)
        all_test_accuracies.append(test_acc)
        all_labels.extend(labels)
        all_predictions.extend(predicted)
        all_sensitivities.append(sensitivity)
        all_specificities.append(specificity)
        all_f1_scores.append(f1)
        all_aucs.append(auc)
        all_kappas.append(kappa)

        print(f"Fold {fold_idx + 1} - Test Loss: {test_loss:.4f}, Test Accuracy: {test_acc:.4f} | "
              f"Sensitivity: {sensitivity:.4f} | Specificity: {specificity:.4f} | "
              f"F1 Score: {f1:.4f} | AUC: {auc:.4f} | Kappa: {kappa:.4f}")

        if test_acc > best_test_acc:
            best_test_acc = test_acc
            best_model = model.state_dict()

        # update tqdm : update with 1 fold train done
        progress.update(1)

        # 计算并绘制混淆矩阵
        conf_matrix = confusion_matrix(labels, predicted)
        conf_matrix = conf_matrix.astype('float') / conf_matrix.sum(axis=1)[:, np.newaxis]  # 转换为百分比
        plot_confusion_matrix(conf_matrix, dataset.classes, fold_idx, save_path=args.plot_folder)

        # 绘制损失和精确度曲线
        plot_loss_accuracy_curve(current_fold_train_loss, current_fold_train_accuracy, fold_idx,
                                 save_path=args.plot_folder)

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
    avg_kappa = np.mean(all_kappas)

    print(f"Average Test Loss: {avg_test_loss:.4f} | Test Accuracy: {avg_test_acc:.4f} | "
          f"Sensitivity: {avg_sensitivity:.4f} | Specificity: {avg_specificity:.4f} | "
          f"F1 Score: {avg_f1:.4f} | AUC: {avg_auc:.4f} | Kappa: {avg_kappa:.4f}")
    print('-' * 130)

    # 最终混淆矩阵
    final_conf_matrix = confusion_matrix(all_labels, all_predictions)
    final_conf_matrix = final_conf_matrix.astype('float') / final_conf_matrix.sum(axis=1)[:, np.newaxis]  # 转换为百分比
    plot_confusion_matrix(final_conf_matrix, dataset.classes, fold_idx='Final', save_path=args.plot_folder)

    # 最终损失和精确度曲线
    plt.figure(figsize=(10, 5))
    plt.plot(range(1, len(all_train_losses) + 1), all_train_losses, label='Train Loss')
    plt.plot(range(1, len(all_train_accuracies) + 1), all_train_accuracies, label='Train Accuracy')
    plt.plot(range(1, len(all_test_losses) + 1), all_test_losses, label='Test Loss')
    plt.plot(range(1, len(all_test_accuracies) + 1), all_test_accuracies, label='Test Accuracy')
    plt.xlabel('Fold')
    plt.ylabel('Value')
    plt.title('Overall Loss and Accuracy (10-Fold CV)')
    plt.legend()
    plt.show()

    print(classification_report(all_labels, all_predictions, target_names=dataset.classes, zero_division=0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train My_Model with 10-Fold Cross-Validation")
    parser.add_argument('--data_dir', type=str, default=r'E:\Data\chbmit\CHB-Ch-Se\Test_18ch', help='data directory')
    parser.add_argument('--batch_size', type=int, default=32, help='batch size')
    parser.add_argument('--seq_len', type=int, default=1024, help='seq length for eeg')
    parser.add_argument('--out_dim', type=int, default=2, help='classes')
    parser.add_argument('--enc_in', type=int, default=18, help='channels for eeg')
    parser.add_argument('--lr', type=float, default=1e-4, help='initial learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-4, help='Weight decay for optimizer')
    parser.add_argument('--epochs', type=int, default=50, help='epochs')
    parser.add_argument('--seed', type=int, default=2022, help='Random seed for reproducibility')
    parser.add_argument('--print_freq', type=int, default=10, help='Print frequency of training details')
    parser.add_argument('--savemodel', type=str, default="../modelStat/final_model.pth", help='save model file_name')
    parser.add_argument('--save_folder', type=str, default="../modelFolder/mtask",
                        help='Directory to save each fold model weights')
    parser.add_argument('--plot_folder', type=str, default="../plots",
                        help='Directory to save all plot images')
    parser.add_argument('--patience', type=int, default=20, help='early stop patience')
    parser.add_argument('--trade_irm', type=float, default=1e-2, help='trade_irm')
    parser.add_argument('--ndomain', type=int, default=4, help='domain in dataset')
    parser.add_argument('--num_folds', type=int, default=10, help='number of folds for cross-validation')
    args = parser.parse_args()
    main(args)
