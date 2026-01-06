from trainer import *
from train_loocv.dataLoad.EEGDataset_kloocv import EEGDataset_kloocv
from model import DTNet


## 初代版本 k-loocv
def pad_to_equal_length(data_list, fill_value=np.nan):
    max_length = max(len(data) for data in data_list)
    return [np.pad(data, (0, max_length - len(data)), 'constant', constant_values=fill_value) for data in data_list]


def main(args):
    # 设置随机种子
    setup_seed(args.seed)

    # 检查GPU是否可用
    if torch.cuda.is_available():
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory Allocated: {torch.cuda.memory_allocated(0)} bytes")
        print(f"GPU Memory Cached: {torch.cuda.memory_reserved(0)} bytes")
        torch.cuda.empty_cache()
    else:
        device = torch.device("cpu")
        print("Using CPU")

    dataset = EEGDataset_kloocv(args.data_dir)

    # 初始化用于保存每一折结果的列表
    all_loss_train_array = []
    all_loss_val_array = []
    all_accuracy_train_array = []
    all_accuracy_val_array = []
    all_test_losses = []
    all_test_accuracies = []
    all_total_labels = []
    all_total_predicted = []
    last_test_dataloader = None

    model = None

    # 训练过程和评估
    for session_fold_idx, (train_dataloader, val_dataloader, test_dataloader) in enumerate(
            dataset.custom_data_loaders(batch_size=args.batch_size, num_folds=args.num_folds, seed=args.seed)):
        print(f"Processing Session {session_fold_idx + 1}/{len(dataset.session_map)}")

        train_iter = iter(train_dataloader)
        first_batch = next(train_iter)
        first_data, first_label = first_batch[0][0], first_batch[1][0]
        print("First data sample shape:", {first_data.shape})
        print("First label:", {first_label})

        # 初始化模型
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # exp_model = DTNet_Demo_TGCN(eeg_chans=args.enc_in, samples=args.seq_len, n_classes=args.out_dim).to(device)
        model = DTNet(eeg_chans=args.enc_in, samples=args.seq_len, n_classes=args.out_dim).to(device)
        model_stats = get_model_stats(model)
        print(model)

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

            # 训练模型并记录损失和准确度
            train_loss, train_accuracy = train(model, train_dataloader, optimizer, criterion)
            loss_train_array.append(train_loss)
            accuracy_train_array.append(train_accuracy)

            # 在验证集上评估模型并记录损失和准确度
            val_loss, val_accuracy = evaluate(model, val_dataloader, criterion)
            loss_val_array.append(val_loss)
            accuracy_val_array.append(val_accuracy)

            # # Check for early stopping 条件：val_loss < best_val_loss的早停
            # if val_loss < best_val_loss:
            #     best_val_loss = val_loss
            #
            #     best_model = exp_model.state_dict()
            #     early_stop_counter = 0  # 重置计时器
            # else:
            #     early_stop_counter += 1
            #
            # # Trigger early stopping
            # if early_stop_counter >= early_stop_patience:
            #     print(f"Early stopping triggered at epoch {epoch}.")
            #     break

            # Check for early stopping using double criteria (loss and accuracy) 双重早停机制
            # 　条件：1.当前损失 < 之前最小损失　2.当前准确性 ≥ 之前最佳准确性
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

            if epoch % args.print_freq == 0:
                print('-' * 130)
                print(f'| end of epoch {epoch:3d} | time: {time.time() - epoch_start_time:.2f}s | '
                      f'training loss {train_loss:.3f} | validation loss {val_loss:.3f} | '
                      f'training accuracy {train_accuracy:.3f} | validation accuracy {val_accuracy:.3f}')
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
        test_loss, test_acc, total_predicted, total_labels, sample_predictions = evaluate_test(model, test_dataloader,
                                                                                               criterion)
        # 保存结果到对应的列表中
        all_loss_train_array.append(loss_train_array)
        all_loss_val_array.append(loss_val_array)
        all_accuracy_train_array.append(accuracy_train_array)
        all_accuracy_val_array.append(accuracy_val_array)
        all_test_losses.append(test_loss)
        all_test_accuracies.append(test_acc)
        all_total_labels.extend(total_labels)
        all_total_predicted.extend(total_predicted)

        # save training info
        dt_string = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        training_info = f"Training start time: {dt_string}\n" + \
                        f"Model architecture:\n{model}\n" + \
                        f"Number of parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad)}\n\n" + \
                        f"Training Loss: {loss_train_array}\n\n" + \
                        f"Validation Loss: {loss_val_array}\n\n" + \
                        f"Test Loss: {test_loss:5.3f}\n\n" + \
                        f"Training Accuracy: {accuracy_train_array}\n\n" + \
                        f"Validation Accuracy: {accuracy_val_array}\n\n" + \
                        f"Test Accuracy: {test_acc:8.3f}\n\n" + \
                        f"Sample predictions (prediction, true label): {sample_predictions}\n\n" + \
                        f"Classification Report:\n{classification_report(total_labels, total_predicted, target_names=dataset.classes, zero_division=0)}\n"

        save_training_info(f'training_info_session_{session_fold_idx + 1}.txt', training_info)

        print("--training done--!\n--training info saved--")
        print(f'Test loss: {test_loss:.3f} | Test accuracy: {test_acc:.3f}')
        print('=' * 89)

        last_test_dataloader = test_dataloader  # 保存最后一个 test_dataloader

    # 在所有折完成后，进行绘图和分析
    padded_loss_train_array = pad_to_equal_length(all_loss_train_array)
    padded_loss_val_array = pad_to_equal_length(all_loss_val_array)
    padded_accuracy_train_array = pad_to_equal_length(all_accuracy_train_array)
    padded_accuracy_val_array = pad_to_equal_length(all_accuracy_val_array)

    avg_loss_train_array = np.nanmean(padded_loss_train_array, axis=0)
    avg_loss_val_array = np.nanmean(padded_loss_val_array, axis=0)
    avg_accuracy_train_array = np.nanmean(padded_accuracy_train_array, axis=0)
    avg_accuracy_val_array = np.nanmean(padded_accuracy_val_array, axis=0)

    plt.figure(figsize=(10, 5))
    plt.plot(range(1, len(avg_loss_train_array) + 1), avg_loss_train_array, label='Average Training Loss')
    plt.plot(range(1, len(avg_loss_val_array) + 1), avg_loss_val_array, label='Average Val Loss')
    plt.plot(range(1, len(avg_accuracy_train_array) + 1), avg_accuracy_train_array, label='Average Training Accuracy')
    plt.plot(range(1, len(avg_accuracy_val_array) + 1), avg_accuracy_val_array, label='Average Val Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Value')
    plt.title('Loss and Accuracy across Folds')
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

    # if last_test_dataloader is not None:
    #     test_samples = list(last_test_dataloader)
    #     if len(test_samples) < 5:
    #         random_samples = test_samples  # 如果样本少于5个，则选择所有样本
    #     else:
    #         random_samples = random.sample(test_samples, 5)  # 否则抽取5个样本
    #     for sample, true_label in random_samples:
    #         sample = sample.unsqueeze(0).to(device)
    #         exp_model.eval()
    #         with torch.no_grad():
    #             output = exp_model(sample)
    #             _, predicted = torch.max(output, 1)
    #             print(f"Random Sample: Predicted Label: {predicted.item()}, True Label: {true_label}")


    # 打印和保存所有session的平均结果
    avg_test_loss = np.mean(all_test_losses)
    avg_test_acc = np.mean(all_test_accuracies)
    print(f'Average Test Loss: {avg_test_loss:.3f}')
    print(f'Average Test Accuracy: {avg_test_acc:.3f}')

    save_training_info(f'average_test_results.txt',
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
    parser.add_argument('--savemodel', type=str, default="../modelStat/final_model.pth", help='save exp_model file_name')
    parser.add_argument('--patience', type=int, default=20, help='early stop patience')
    parser.add_argument('--num_folds', type=int, default=5, help='Number of folds for cross-validation')
    args = parser.parse_args()
    main(args)
