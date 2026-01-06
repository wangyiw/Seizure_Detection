from trainer import *
from train_loocv.dataLoad.EEGDataset_kloocv import EEGDataset_kloocv
from model import DTNet
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report


## 测试2：迭代最新版本
# k折保存最佳模型的逻辑，计算loss acc matrix的逻辑，计算最终结果的逻辑？？

# 　每一折都保存一个最佳model(双重早停），
# 在代码中，最终的测试结果是使用每一折交叉验证中验证集上表现最好的模型（best exp_model）来计算的。这意味着每一折的测试结果是基于这折中最优的模型来计算的。

# 对于每一折，代码都会保存：
#
# 测试集的损失 (test_loss)
# 测试集的准确率 (test_acc)
# 测试集的预测标签 (total_predicted)
# 测试集的真实标签 (total_labels)
# 这些数据会被保存到列表中，以便后续计算最终的平均测试结果 每一折的平均损失和准确率

# 损失曲线：代码会保存每一折的训练损失和验证损失。为了绘制平均的损失曲线，会将所有折的损失曲线进行补齐，使它们长度相同，然后计算平均值并绘制。
# 混淆矩阵：在每一折的测试过程中，都会保存测试集的预测标签和真实标签。最后将所有折的预测标签和真实标签汇总，用来计算最终的混淆矩阵。
# 问题：保存最佳模型：应该取每一次会话的k折的最佳Model，每一折都测试是否合理？计算结果应该是每次会话的平均，而不是每一折的平均（测试应该在每次会话测试而不是每一折），分割方法待优化(5折还是留出法）如何统计

def pad_to_equal_length(data_list, fill_value=np.nan):
    max_length = max(len(data) for data in data_list)
    return [np.pad(data, (0, max_length - len(data)), 'constant', constant_values=fill_value) for data in data_list]


def main(args):
    # 设置随机种子
    setup_seed(args.seed)

    # 检查GPU是否可用
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == 'cuda':
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory Allocated: {torch.cuda.memory_allocated(0)} bytes")
        print(f"GPU Memory Cached: {torch.cuda.memory_reserved(0)} bytes")
        torch.cuda.empty_cache()
    else:
        print("Using CPU")

    dataset = EEGDataset_kloocv(args.data_dir)

    # 初始化用于保存每一折结果的列表
    all_loss_train_array = []
    all_loss_val_array = []
    all_accuracy_train_array = []
    all_accuracy_val_array = []
    all_total_labels = []
    all_total_predicted = []
    session_test_accuracies = []
    session_test_losses = []

    # 创建保存训练信息的目录
    save_dir = os.path.join(os.getcwd(), "training_info")
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    # 训练过程和评估
    for session_fold_idx, (train_dataloader, val_dataloader, test_dataloader) in enumerate(
            dataset.custom_data_loaders(batch_size=args.batch_size, num_folds=args.num_folds, seed=args.seed)):
        print(f"Processing Session {session_fold_idx + 1}/{len(dataset.session_map)}")

        # 初始化模型
        model = DTNet(eeg_chans=args.enc_in, samples=args.seq_len, n_classes=args.out_dim).to(device)

        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.999), weight_decay=args.weight_decay,
                               amsgrad=False)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.6)

        # Early stopping variables 早停机制
        best_val_acc = 0.0  # 用于跟踪最佳验证准确率
        best_val_loss = float('inf')
        best_model = None
        early_stop_counter = 0
        early_stop_patience = args.patience  # 提前停止的耐心值，根据需要调整

        loss_train_array = []
        accuracy_train_array = []
        loss_val_array = []
        accuracy_val_array = []

        # K折交叉验证
        for epoch in range(1, args.epochs + 1):
            epoch_start_time = time.time()

            # 训练模型并记录损失和准确度
            train_loss, train_accuracy = train(model, train_dataloader, optimizer, criterion)
            loss_train_array.append(train_loss)
            accuracy_train_array.append(train_accuracy)

            # 在验证集上评估模型并记录损失和准确度
            val_loss, val_accuracy = evaluate(model, val_dataloader, criterion)
            loss_val_array.append(val_loss)
            accuracy_val_array.append(val_accuracy)

            # 双重早停机制：检查是否有新的最佳模型
            if val_loss < best_val_loss and val_accuracy >= best_val_acc:
                best_val_loss = val_loss
                best_val_acc = val_accuracy
                best_model = model.state_dict()
                early_stop_counter = 0  # 重置计时器
            else:
                early_stop_counter += 1

            # 触发早停机制
            if early_stop_counter >= early_stop_patience:
                print(f"Early stopping triggered at epoch {epoch}.")
                break

            scheduler.step()

            if epoch % args.print_freq == 0:
                print('-' * 130)
                print(f'| end of epoch {epoch:3d} | time: {time.time() - epoch_start_time:.2f}s | '
                      f'training loss {train_loss:.3f} | validation loss {val_loss:.3f} | '
                      f'training accuracy {train_accuracy:.3f} | validation accuracy {val_accuracy:.3f}')
                print('-' * 130)

        # 使用最佳模型进行测试
        if best_model is not None:
            model.load_state_dict(best_model)
        test_loss, test_acc, total_predicted, total_labels, sample_predictions = evaluate_test(model, test_dataloader,
                                                                                               criterion)

        # 保存每次会话的测试结果
        session_test_losses.append(test_loss)
        session_test_accuracies.append(test_acc)
        all_total_labels.extend(total_labels)
        all_total_predicted.extend(total_predicted)

        # 保存每个会话的模型
        model_save_path = os.path.join(save_dir, f"final_model_session_{session_fold_idx + 1}.pth")
        torch.save(model.state_dict(), model_save_path)

        # 保存训练信息
        training_info = {
            'Training Loss': loss_train_array,
            'Validation Loss': loss_val_array,
            'Test Loss': test_loss,
            'Training Accuracy': accuracy_train_array,
            'Validation Accuracy': accuracy_val_array,
            'Test Accuracy': test_acc,
            'Sample Predictions': sample_predictions,
        }
        save_training_info(os.path.join(save_dir, f'training_info_session_{session_fold_idx + 1}.txt'),
                           str(training_info))

        print("--training done--!\n--training info saved--")
        print(f'Test loss: {test_loss:.3f} | Test accuracy: {test_acc:.3f}')
        print('=' * 89)

        all_loss_train_array.append(loss_train_array)
        all_loss_val_array.append(loss_val_array)
        all_accuracy_train_array.append(accuracy_train_array)
        all_accuracy_val_array.append(accuracy_val_array)

    # 绘制损失曲线
    padded_loss_train_array = pad_to_equal_length(all_loss_train_array)
    padded_loss_val_array = pad_to_equal_length(all_loss_val_array)
    avg_loss_train_array = np.nanmean(padded_loss_train_array, axis=0)
    avg_loss_val_array = np.nanmean(padded_loss_val_array, axis=0)

    plt.figure(figsize=(10, 5))
    plt.plot(range(1, len(avg_loss_train_array) + 1), avg_loss_train_array, label='Average Training Loss')
    plt.plot(range(1, len(avg_loss_val_array) + 1), avg_loss_val_array, label='Average Val Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Average Training and Validation Loss across Folds')
    plt.legend()
    plt.show()

    # 打印最终的分类报告
    print(classification_report(all_total_labels, all_total_predicted, zero_division=0))

    # 绘制混淆矩阵
    conf_matrix = confusion_matrix(all_total_labels, all_total_predicted)
    plt.figure(figsize=(10, 8))
    sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.show()

    # 打印和保存所有session的平均结果
    avg_test_loss = np.mean(session_test_losses)
    avg_test_acc = np.mean(session_test_accuracies)
    print(f'Average Test Loss across sessions: {avg_test_loss:.3f}')
    print(f'Average Test Accuracy across sessions: {avg_test_acc:.3f}')

    save_training_info(os.path.join(save_dir, 'average_test_results.txt'),
                       f'Average Test Loss: {avg_test_loss:.3f}\nAverage Test Accuracy: {avg_test_acc:.3f}')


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
    parser.add_argument('--savemodel', type=str, default="modelStat/final_model.pth", help='save exp_model file_name')
    parser.add_argument('--patience', type=int, default=20, help='early stop patience')
    parser.add_argument('--num_folds', type=int, default=5, help='Number of folds for cross-validation')
    args = parser.parse_args()
    main(args)
