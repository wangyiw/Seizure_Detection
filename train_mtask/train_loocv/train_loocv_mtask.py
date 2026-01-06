import numpy as np
import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from train_loocv.dataLoad.EEGDataset_loocv import EEGDataset_looc
from tqdm import tqdm
from model import DTNet
from model_demo.Demo_spatial import DTNet_Spatial
from model_Demo2.Demo_repConv import DTNet_repConv
from utils.Loss.Cb_focalloss import CB_loss
from utils.Loss.FocalLoss import focal_loss
from trainer import *
from train_mtask.lossFunction.irm import InvariancePenaltyLoss as IRM_loss
from train_mtask.lossFunction.scl import SupConLoss as SCL_Loss
"""
train for loocv dataset 
留一法验证：train(n-1),mixed(1) ,train_acc->early stopping, 
更新的留一法框架
"""


def train_mtask(model, train_dataloader, optimizer, criterion, trade_off_irm,trade_off_scl, ndomain=2):
    """
    使用IRM损失的训练函数
    参数:
        exp_model: 待训练的模型
        train_dataloader: 数据加载器
        optimizer: 优化器
        criterion: 交叉熵损失函数
        trade_off: 损失的权重系数
        ndomain: 将每个批次划分的子域数
    返回:
        epoch_loss: 平均损失
        epoch_accuracy: 准确率
    """
    irm_Loss = IRM_loss()
    scl_Loss = SCL_Loss()
    model.train()
    running_loss = 0.0
    correct_predictions = 0
    total_predictions = 0
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for inputs, labels in train_dataloader:
        inputs, labels = inputs.to(device).float(), labels.to(device).long()

        optimizer.zero_grad()
        outputs, feature, proj = model(inputs) # 获得输出的概率和特征
        loss_ce = criterion(outputs, labels)

        # 初始化IRM损失
        loss_penalty = 0
        # 将输出和标签按照域划分成多个子批次
        outputs_chunked = outputs.chunk(ndomain, dim=0)
        labels_chunked = labels.chunk(ndomain, dim=0)

        # 遍历每个子域，计算IRM损失并累加
        for y_per_domain, labels_per_domain in zip(outputs_chunked, labels_chunked):
            # IRM penalty loss, normalized by域数
            loss_penalty += irm_Loss(y_per_domain, labels_per_domain) / ndomain

        # 初始化 SCL 损失
        lam = np.random.uniform(0.9, 1.0)
        sorted_labels, indices = torch.sort(labels)
        sorted_projections = proj[indices]

        # 生成 SCL 的正负样本对
        intervals = []
        prev_label = sorted_labels[0]
        for idx, label in enumerate(sorted_labels):
            if label != prev_label:
                intervals.append(idx)
                prev_label = label
        intervals.append(len(labels))

        # 随机混合投影特征 shuffle
        mix1 = torch.zeros_like(proj)
        mix2 = torch.zeros_like(proj)
        ex = 0
        for end in intervals:
            shuffle_indices1 = torch.randperm(end - ex) + ex
            shuffle_indices2 = torch.randperm(end - ex) + ex
            mix1[ex:end] = proj[shuffle_indices1]
            mix2[ex:end] = proj[shuffle_indices2]
            ex = end

        # 混合投影特征
        p1 = lam * proj + (1 - lam) * mix1
        p2 = lam * proj + (1 - lam) * mix2
        paired_projections = torch.cat([p1.unsqueeze(1), p2.unsqueeze(1)], dim=1)

        # 计算 SCL 损失
        scl_loss = scl_Loss(paired_projections, labels)

        # 计算总损失（交叉熵损失 + 加权IRM损失）
        loss = loss_ce + trade_off_irm * loss_penalty + trade_off_scl * scl_loss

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


def evaluate_test(model, test_dataloader, criterion):
    model.eval()
    test_running_loss = 0.0
    test_accuracy = 0
    test_total = 0
    total_predicted = []
    total_labels = []
    total_probabilities = []
    # sample_predictions = []
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with torch.no_grad():
        for inputs, labels in test_dataloader:
            inputs, labels = inputs.to(device).float(), labels.to(device).long()
            outputs,_,_ = model(inputs)
            loss = criterion(outputs, labels)
            test_running_loss += loss.item()

            probabilities = torch.softmax(outputs, dim=1)[:, 1]
            _, predicted = torch.max(outputs.data, 1)

            test_total += labels.size(0)
            test_accuracy += (predicted == labels).sum().item()
            total_predicted += predicted.to('cpu').numpy().tolist()
            total_labels += labels.to('cpu').numpy().tolist()
            total_probabilities += probabilities.to('cpu').numpy().tolist()

            # if len(sample_predictions) < num_samples:
            #     indices = random.sample(range(len(labels)), min(len(labels), num_samples - len(sample_predictions)))
            #     for j in indices:
            #         sample_predictions.append((predicted[j].item(), labels[j].item()))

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

    return avg_test_loss, test_acc, total_predicted, total_labels, sensitivity, specificity, f1, auc, kappa

    # return avg_test_loss, test_acc, total_predicted, total_labels, sample_predictions, sensitivity, specificity, f1, auc, p_value, kappa


def plot_confusion_matrix(conf_matrix, classes, fold_idx,save_path):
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


def plot_loss_accuracy_curve(losses, accuracies, fold_idx,save_path):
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
    os.makedirs(args.save_folder, exist_ok=True)  # 新建保存每一折权重的文件夹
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
    all_kappas = []

    best_model = None
    best_test_acc = 0.0

    progress = tqdm(total=len(dataset.session_map), desc="LOOCV Progress", unit="fold")

    for fold_idx, (train_dataloader, test_dataloader) in enumerate(
            dataset.loocv_data_loaders(args.batch_size, args.seed)):
        print(f"Starting LOOCV fold {fold_idx + 1}/{len(dataset.session_map)}")
        print('-' * 89)
        print(f"Training set size: {len(train_dataloader.dataset)}, Testing set size: {len(test_dataloader.dataset)}")

        model = DTNet_Spatial(eeg_chans=args.enc_in, samples=args.seq_len, n_classes=args.out_dim).to(device)
        # criterion = nn.CrossEntropyLoss()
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
            train_loss, train_accuracy = train_mtask(model, train_dataloader, optimizer, criterion,
                                                     trade_off_irm=args.trade_irm,trade_off_scl=args.trade_scl,ndomain=args.ndomain)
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

        test_loss, test_acc, predicted, labels, sensitivity, specificity, f1, auc, kappa = evaluate_test(
            model, test_dataloader, criterion)

        # 保存每一折的模型权重
        model_save_path = os.path.join(args.save_folder, f"model_fold_{fold_idx + 1}.pth")
        torch.save(best_model, model_save_path)
        print(f"Saved exp_model for fold {fold_idx + 1} at {model_save_path}")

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
        print('-' * 130)

        if test_acc > best_test_acc:
            best_test_acc = test_acc
            best_model = model.state_dict()

        # update tqdm : update with 1 fold train done
        progress.update(1)

        # 计算并绘制混淆矩阵
        conf_matrix = confusion_matrix(labels, predicted)
        conf_matrix = conf_matrix.astype('float') / conf_matrix.sum(axis=1)[:, np.newaxis]  # 转换为百分比
        plot_confusion_matrix(conf_matrix, dataset.classes, fold_idx,save_path=args.plot_folder)

        # 绘制损失和精确度曲线
        plot_loss_accuracy_curve(current_fold_train_loss, current_fold_train_accuracy, fold_idx,save_path=args.plot_folder)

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

    # print(f"Average Test Loss: {avg_test_loss:.4f}, Average Test Accuracy: {avg_test_acc:.4f}")
    # print(f"Average Sensitivity: {avg_sensitivity:.4f}, Average Specificity: {avg_specificity:.4f}")
    # print(f"Average F1 Score: {avg_f1:.4f}, Average AUC: {avg_auc:.4f}, Average Kappa: {avg_kappa:.4f}")
    print(f"Average Test Loss: {avg_test_loss:.4f} | Test Accuracy: {avg_test_acc:.4f} | "
          f"Sensitivity: {avg_sensitivity:.4f} | Specificity: {avg_specificity:.4f} | "
          f"F1 Score: {avg_f1:.4f} | AUC: {avg_auc:.4f} | Kappa: {avg_kappa:.4f}")
    print('-' * 130)

    # 最终混淆矩阵
    final_conf_matrix = confusion_matrix(all_labels, all_predictions)
    final_conf_matrix = final_conf_matrix.astype('float') / final_conf_matrix.sum(axis=1)[:, np.newaxis]  # 转换为百分比
    plot_confusion_matrix(final_conf_matrix, dataset.classes, fold_idx='Final',save_path=args.plot_folder)

    # 最终损失和精确度曲线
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
    parser = argparse.ArgumentParser(description="Train My_Model with LOOCV")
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
    parser.add_argument('--savemodel', type=str, default="../modelStat/final_model.pth", help='save exp_model file_name')
    parser.add_argument('--save_folder', type=str, default="../modelFolder/Loocv",
                        help='Directory to save each fold exp_model weights')
    parser.add_argument('--plot_folder', type=str, default="../plots",
                        help='Directory to save all plot images')
    parser.add_argument('--patience', type=int, default=20, help='early stop patience')
    parser.add_argument('--trade_irm', type=float, default=1e-2, help='trade_irm')
    parser.add_argument('--trade_scl', type=float, default=1e-3, help='trade_scl')
    parser.add_argument('--ndomain', type=int, default=4, help='domain in dataset')
    args = parser.parse_args()
    main(args)
