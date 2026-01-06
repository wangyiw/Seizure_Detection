from train_loocv.loader_kfold import EEGDataset_k
from train_mtask.Demo_mtask_n import DTnet_mtask
from trainer import *
from utils.Loss.Cb_focalloss import CB_loss


def plot_confusion_matrix(conf_matrix, classes, fold_idx, save_path):
    """
    绘制混淆矩阵并保存到指定路径
    """
    plt.figure(figsize=(10, 8))
    sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Reds', xticklabels=classes, yticklabels=classes)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title(f'Confusion Matrix (Fold {fold_idx + 1})')

    file_name = f'confusion_matrix_fold_{fold_idx + 1}.png'
    plt.savefig(os.path.join(save_path, file_name))
    plt.close()

def plot_loss_accuracy_curve(losses, accuracies, fold_idx, save_path):
    """
    绘制损失和精确度曲线并保存到指定路径
    """
    plt.figure(figsize=(10, 5))
    plt.plot(range(1, len(losses) + 1), losses, label='Loss')
    plt.plot(range(1, len(accuracies) + 1), accuracies, label='Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Value')
    plt.title(f'Loss and Accuracy (Fold {fold_idx + 1})')
    plt.legend()

    file_name = f'loss_accuracy_curve_fold_{fold_idx + 1}.png'
    plt.savefig(os.path.join(save_path, file_name))
    plt.close()

def train(model, train_dataloader, optimizer, criterion):
    model.train()
    running_loss = 0.0
    correct_predictions = 0
    total_predictions = 0
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for inputs, labels in train_dataloader:
        inputs, labels = inputs.to(device).float(), labels.to(device).long()

        optimizer.zero_grad()
        outputs, _ = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = torch.max(outputs, 1)
        total_predictions += labels.size(0)
        correct_predictions += (predicted == labels).sum().item()

    return running_loss / len(train_dataloader), correct_predictions / total_predictions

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
            outputs,_= model(inputs)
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

def main(args):
    setup_seed(args.seed)
    dataset = EEGDataset_k(args.data_dir)
    os.makedirs(args.save_path, exist_ok=True)  # 创建保存路径
    os.makedirs(args.weights_save_path, exist_ok=True)  # 确保每一折的模型保存路径存在

    loss_train_array = []
    accuracy_train_array = []
    all_test_losses = []
    all_test_accuracies = []
    all_sensitivities = []
    all_specificities = []
    all_f1_scores = []
    all_aucs = []
    all_kappas = []

    for fold_idx, (train_dataloader, test_dataloader) in enumerate(
            dataset.custom_data_loaders(args.batch_size, args.k_folds, args.seed)):

        print(f"Starting fold {fold_idx + 1}/{args.k_folds}")
        print('-' * 90)

        model = DTnet_mtask(eeg_chans=args.enc_in, samples=args.seq_len, n_classes=args.out_dim).to(
            torch.device("cuda" if torch.cuda.is_available() else "cpu"))

        # criterion = nn.CrossEntropyLoss()
        criterion = CB_loss(beta=0.99, gamma=2.0)
        optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.6)

        # 训练过程
        for epoch in range(1, args.epochs + 1):
            train_loss, train_accuracy = train(model, train_dataloader, optimizer, criterion)
            loss_train_array.append(train_loss)
            accuracy_train_array.append(train_accuracy)

            # print(f"Epoch {epoch}/{args.epochs} - Loss: {train_loss:.4f} | Accuracy: {train_accuracy:.4f}")
            if epoch % args.print_freq == 0:
                print(f'| end of epoch {epoch:3d}'
                      f'| training loss {train_loss:5.3f} | training accuracy {train_accuracy:5.3f} ')


            scheduler.step()

        # 保存每一折的模型权重
        model_save_path = os.path.join(args.weights_save_path, f"model_fold_{fold_idx + 1}.pth")
        torch.save(model.state_dict(), model_save_path)
        print(f"Saved model for fold {fold_idx + 1} at {model_save_path}")

        # 评估测试集
        test_loss, test_acc, predicted, labels, sensitivity, specificity, f1, auc, kappa = evaluate_test(
            model, test_dataloader, criterion)

        # 保存测试结果
        all_test_losses.append(test_loss)
        all_test_accuracies.append(test_acc)
        all_sensitivities.append(sensitivity)
        all_specificities.append(specificity)
        all_f1_scores.append(f1)
        all_aucs.append(auc)
        all_kappas.append(kappa)

        print(f"Fold {fold_idx + 1} - Test Loss: {test_loss:.4f}, Test Accuracy: {test_acc:.4f} | "
              f"Sensitivity: {sensitivity:.4f} | Specificity: {specificity:.4f} | "
              f"F1 Score: {f1:.4f} | AUC: {auc:.4f} | Kappa: {kappa:.4f}")

        # 保存混淆矩阵
        # 计算并绘制混淆矩阵
        conf_matrix = confusion_matrix(labels, predicted)
        plot_confusion_matrix(conf_matrix, dataset.classes, fold_idx, save_path=args.save_path)

        # 绘制损失和精确度曲线
        plot_loss_accuracy_curve(loss_train_array, accuracy_train_array, fold_idx, save_path=args.save_path)

    # 计算最终平均测试指标
    avg_test_loss = np.mean(all_test_losses)
    avg_test_acc = np.mean(all_test_accuracies)
    avg_sensitivity = np.mean(all_sensitivities)
    avg_specificity = np.mean(all_specificities)
    avg_f1 = np.mean(all_f1_scores)
    avg_auc = np.mean(all_aucs)
    avg_kappa = np.mean(all_kappas)

    print('=' * 90)
    print(f"Average Test Loss: {avg_test_loss:.4f} | Test Accuracy: {avg_test_acc:.4f} | "
          f"Sensitivity: {avg_sensitivity:.4f} | Specificity: {avg_specificity:.4f} | "
          f"F1 Score: {avg_f1:.4f} | AUC: {avg_auc:.4f} | Kappa: {avg_kappa:.4f}")
    print('-' * 130)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train My_Model with K-Fold Cross Validation")
    parser.add_argument('--data_dir', type=str, default=r'E:\Data\chbmit\CHB-Ch-Se\Test_18ch', help='data directory')
    parser.add_argument('--batch_size', type=int, default=32, help='batch size')
    parser.add_argument('--seq_len', type=int, default=1024, help='seq length for eeg')
    parser.add_argument('--out_dim', type=int, default=2, help='classes')
    parser.add_argument('--print_freq', type=int, default=10, help='Print frequency of training details')
    parser.add_argument('--enc_in', type=int, default=18, help='channels for eeg')
    parser.add_argument('--lr', type=float, default=1e-4, help='initial learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-4, help='weight_decay')
    parser.add_argument('--seed', type=int, default=2022, help='Random seed for reproducibility')
    parser.add_argument('--epochs', type=int, default=200, help='epochs')
    parser.add_argument('--save_path', type=str, default='./results', help='Path to save models and plots')
    parser.add_argument('--weights_save_path', type=str, default='./weights', help='Path to save model weights')
    parser.add_argument('--k_folds', type=int, default=5, help='Number of K-Folds')

    args = parser.parse_args()
    main(args)