import argparse
from datetime import datetime
import os
import random
import time
import numpy as np
import torch
from matplotlib import pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score, roc_curve, cohen_kappa_score
from torch import optim
from torch.utils.tensorboard import SummaryWriter

from dataLoad.EEGDataset import custom_data_loaders
from Demo_stable import DTNet_Stable
from utils.Loss.Cb_focalloss import CB_loss
from utils.Loss.FocalLoss import focal_loss
from stable_utils import weight_learner  # 引入 StableNet 的权重学习
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

"""
添加了一些可视化plot
"""
def setup_seed(seed):
    """ 设置随机种子 """
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = True


if not os.path.exists('./test_stable'):
    os.makedirs('./test_stable')
tensor_writer = SummaryWriter(log_dir='./test_stable')



def plot_weights(weight1, epoch):
    """ 可视化权重的分布 """
    weight1_np = weight1.detach().cpu().numpy()

    plt.figure(figsize=(10, 6))
    plt.hist(weight1_np, bins=50, alpha=0.7, color='blue')  # 绘制直方图查看权重分布
    plt.title(f'Weight Distribution at Epoch {epoch}')
    plt.xlabel('Weight Value')
    plt.ylabel('Frequency')
    plt.show()


def log_weights_to_tensorboard(weight1, epoch, writer):
    """ 记录权重分布到 TensorBoard """
    weight1_np = weight1.detach().cpu().numpy()
    writer.add_histogram('sample_weights', weight1_np, epoch)


# 将 train 函数修改为传入输出的两个特征
# def train(exp_model, train_dataloader, optimizer, criterion, epoch, args):
#     exp_model.train()
#     running_loss = 0.0
#     correct_predictions = 0
#     total_predictions = 0
#
#     for inputs, labels in train_dataloader:
#         inputs, labels = inputs.cuda(), labels.cuda()
#
#         # 清除梯度
#         optimizer.zero_grad()
#
#         # 获取模型输出的两个特征
#         fusionDecision, tcnFeature = exp_model(inputs)
#
#         # 将 tcnFeature 展平为 [batch_size, -1]，确保特征是二维的
#         batch_size = tcnFeature.size(0)
#         feature_dim = tcnFeature.size(1)
#         cfeatures = tcnFeature.view(batch_size, feature_dim)
#
#         # 初始化样本权重
#         if epoch >= args.epochp:
#             # 检查是否初始化 pre_features 和 pre_weight1
#             if exp_model.pre_features is None or exp_model.pre_weight1 is None:
#                 # 动态初始化 pre_features 和 pre_weight1 的形状，确保与 cfeatures 对齐
#                 exp_model.pre_features = torch.zeros((1024, feature_dim)).cuda()  # 存储历史特征
#                 exp_model.pre_weight1 = torch.ones((1024, 1)).cuda()  # 存储历史样本权重
#
#             # 更新样本权重
#             weight1, exp_model.pre_features, exp_model.pre_weight1 = weight_learner(
#                 cfeatures, exp_model.pre_features, exp_model.pre_weight1, args, epoch)
#         else:
#             weight1 = torch.ones((cfeatures.size(0), 1)).cuda()
#
#         # 使用样本权重加权后的损失计算
#         loss = criterion(fusionDecision, labels).view(1, -1).mm(weight1).view(1)
#         loss.backward()
#         optimizer.step()
#
#         running_loss += loss.item()
#
#         # 计算准确度
#         _, predicted = torch.max(fusionDecision, 1)
#         total_predictions += labels.size(0)
#         correct_predictions += (predicted == labels).sum().item()
#
#     epoch_loss = running_loss / len(train_dataloader)
#     epoch_accuracy = correct_predictions / total_predictions
#
#     return epoch_loss, epoch_accuracy
def train(model, train_dataloader, optimizer, criterion, epoch, args):
    model.train()
    running_loss = 0.0
    correct_predictions = 0
    total_predictions = 0
    weight1 = 0.0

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
        # loss = criterion(fusionDecision, labels)  # 原始损失 shape: [batch_size]
        # # 确保 loss 是二维张量，形状为 (batch_size, 1)，与 weight1 形状匹配
        # loss = loss.view(-1, 1) # 将 loss 展平为 (batch_size, 1)
        # # 确保 loss 与 weight1 的形状一致，然后逐元素相乘
        # weighted_loss = torch.sum(loss * weight1)  # 计算加权损失,逐个元素乘法
        loss = criterion(fusionDecision, labels).view(-1, 1)
        weighted_loss = torch.sum(loss * weight1)  # 矩阵乘法计算加权损失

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

    log_weights_to_tensorboard(weight1, epoch, tensor_writer)
    tensor_writer.flush()
    # 在每个 epoch 结束时，可视化权重分布
    if epoch % 10 == 0:  # 每 10 个 epoch 可视化一次
        plot_weights(weight1, epoch)

    return epoch_loss, epoch_accuracy


def evaluate(model, val_dataloader, criterion):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_cfeatures = []
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with torch.no_grad():
        for inputs, labels in val_dataloader:
            inputs, labels = inputs.float(), labels.long()
            inputs, labels = inputs.to(device), labels.to(device)
            # outputs = exp_model(inputs)[0]
            outputs, cfeatures = model(inputs)
            loss = criterion(outputs, labels)
            running_loss += loss.item()

            # 存储特征
            all_cfeatures.append(cfeatures.cpu().numpy())

            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    all_cfeatures = np.concatenate(all_cfeatures, axis=0)

    return running_loss / len(val_dataloader), correct / total, all_cfeatures


def evaluate_test(model, test_dataloader, criterion):
    """ 测试集评估 """
    model.eval()
    test_running_loss = 0.0
    test_accuracy = 0
    test_total = 0
    total_predicted = []
    total_labels = []
    total_probabilities = []  # 用于存储每个样本的预测概率
    all_cfeatures = []
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 记录样本的检测时间和检测的样本
    total_time = 0.0
    total_samples = 0

    with torch.no_grad():
        for inputs, labels in test_dataloader:
            inputs, labels = inputs.to(device).float(), labels.to(device).long()

            start_time = time.time()  # 开始时间
            outputs, cfeatures = model(inputs)
            # outputs = exp_model(inputs)[0]
            end_time = time.time()  # 结束时间
            inference_time = end_time - start_time
            total_time += inference_time
            total_samples += labels.size(0)  # 计算单个样本检测时间

            loss = criterion(outputs, labels)
            test_running_loss += loss.item()

            # 存储特征
            all_cfeatures.append(cfeatures.cpu().numpy())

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

    # 将所有特征拼接成一个数组
    all_cfeatures = np.concatenate(all_cfeatures, axis=0)

    # 计算其他评估指标
    conf_matrix = confusion_matrix(total_labels, total_predicted)
    TN, FP, FN, TP = conf_matrix.ravel()
    sensitivity = TP / (TP + FN) if (TP + FN) != 0 else 0
    specificity = TN / (TN + FP) if (TN + FP) != 0 else 0
    f1 = (2 * TP) / (2 * TP + FP + FN) if (2 * TP + FP + FN) != 0 else 0
    auc = roc_auc_score(total_labels, total_probabilities)
    avg_inference_time = total_time / total_samples
    print(f"Average inference time per sample: {avg_inference_time:.6f} seconds")

    # return avg_test_loss, test_acc, total_predicted, total_labels, sensitivity, specificity, f1, auc
    return avg_test_loss, test_acc, sensitivity, specificity, f1, auc, all_cfeatures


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

    # 加载数据集
    train_dataloader, val_dataloader, test_dataloader, test_dataset = custom_data_loaders(args.data_dir,
                                                                                          batch_size=args.batch_size)

    # 打印数据集大小
    print("train:", len(train_dataloader.dataset))
    print("val:", len(val_dataloader.dataset))
    print("test:", len(test_dataloader.dataset))

    train_iter = iter(train_dataloader)
    first_batch = next(train_iter)
    first_data, first_label = first_batch[0][0], first_batch[1][0]
    print("First data sample shape:", first_data.shape)
    print("First label:", first_label)

    # 初始化模型
    model = DTNet_Stable(eeg_chans=args.enc_in, samples=args.seq_len, n_classes=args.out_dim).to(device)

    # 直接使用模型的两个输出特征
    model.pre_features = None  # 初始化时为 None，以便后续直接使用模型输出的特征
    model.pre_weight1 = None  # 初始化时为 None，以便后续动态调整

    # 定义损失函数和优化器
    criterion = CB_loss(beta=0.99, gamma=2.0)  # 使用交叉熵或 Focal Loss
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.6)

    # Early stopping 机制
    best_val_acc = 0.0  # 用于跟踪最佳验证集准确率
    best_val_loss = float('inf')
    best_model = None
    early_stop_counter = 0
    early_stop_patience = args.patience  # 提前停止的耐心值，根据需要调整

    # 保存训练的损失和准确度
    loss_train_array, loss_val_array = [], []
    accuracy_train_array, accuracy_val_array = [], []
    starting_time = datetime.now()
    dt_string = starting_time.strftime("%Y-%m-%d-%H-%M")
    print("Starting date and time =", dt_string)

    # 开始训练
    for epoch in range(1, args.epochs + 1):
        epoch_start_time = time.time()
        torch.cuda.empty_cache()

        # 训练模型
        train_loss, train_acc = train(model, train_dataloader, optimizer, criterion, epoch, args)
        loss_train_array.append(train_loss)
        accuracy_train_array.append(train_acc)

        # 验证模型
        val_loss, val_acc, val_allfeatures = evaluate(model, val_dataloader, criterion)
        loss_val_array.append(val_loss)
        accuracy_val_array.append(val_acc)

        # 检查是否早停
        if val_loss < best_val_loss and val_acc >= best_val_acc:
            best_val_loss = val_loss
            best_val_acc = val_acc
            best_model = model.state_dict()
            early_stop_counter = 0
        else:
            early_stop_counter += 1

        # 触发早停机制
        if early_stop_counter >= early_stop_patience:
            print(f"Early stopping triggered at epoch {epoch}.")
            break

        scheduler.step()

        elapsed = time.time() - epoch_start_time
        if epoch % args.print_freq == 0:
            print('-' * 130)
            print(f'| end of epoch {epoch:3d} | time: {elapsed:5.2f}s | '
                  f'| training loss {train_loss:5.3f} | validation loss {val_loss:5.3f} '
                  f'| training accuracy {train_acc:5.3f} | validation accuracy {val_acc:5.3f} ')
            print('-' * 130)

    # 保存最佳模型
    if best_model is not None:
        model.load_state_dict(best_model)

    model_save_relative_path = args.savemodel
    current_directory = os.getcwd()
    model_save_path = os.path.join(current_directory, model_save_relative_path)
    torch.save(model.state_dict(), model_save_path)


    # 测试模型
    test_loss, test_acc, sensitivity, specificity, f1, auc, test_cfeatures = evaluate_test(model, test_dataloader,
                                                                                         criterion)

    # 格式化并打印
    if isinstance(test_loss, list):
        # 如果是列表，只取第一个值
        test_loss = test_loss[0]

    print('=' * 89)
    print(f'| End of training | test loss {test_loss:5.3f} | '
          f'test acc {test_acc:8.4f} | sensitivity {sensitivity:8.3f} | '
          f'specificity {specificity:8.3f} | f1 score {f1:8.3f} | auc {auc:8.3f}| ')
    print('=' * 89)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train My_Model")
    parser.add_argument('--data_dir', type=str, default=r'E:\Data\chbmit\CHB-Ch-Se\Test_18ch', help='data directory')
    parser.add_argument('--batch_size', type=int, default=32, help='batch size')
    parser.add_argument('--seq_len', type=int, default=1024, help='seq length for eeg')
    parser.add_argument('--out_dim', type=int, default=2, help='classes')
    parser.add_argument('--enc_in', type=int, default=18, help='channels for eeg')
    parser.add_argument('--lr', type=float, default=1e-4, help='initial learning rate')
    parser.add_argument('--lrbl', type=float, default=1e-4, help='initial learning rate 权重学习lr')
    parser.add_argument('--weight_decay', type=float, default=1e-4, help='Weight decay for optimizer')
    parser.add_argument('--epochs', type=int, default=200, help='epochs')
    parser.add_argument('--epochp', type=int, default=0, help='epochp')
    parser.add_argument('--epochb', type=int, default=20, help='权重学习的循环次数')
    parser.add_argument('--num_f', type=int, default=5, help='Number of features after random fourier mapping 映射后的特征数量')
    parser.add_argument('--sum', type=bool, default=True, help='Sum the features after fourier mapping or not 映射后是否对特征求和')
    parser.add_argument('--decay_pow', type=float, default=2.0, help='Power for weight decay in weight regularization')
    parser.add_argument('--lambdap', type=float, default=0.5,
                        help='Weight balance for correlation loss and regularization loss')
    parser.add_argument('--lambda_decay_rate', type=float, default=0.95, help='Decay rate for lambda parameter')
    parser.add_argument('--lambda_decay_epoch', type=int, default=10,
                        help='Number of epochs after which lambda decay starts')
    parser.add_argument('--min_lambda_times', type=float, default=0.1,
                        help='Minimum value for lambda as a fraction of initial lambda')
    parser.add_argument('--first_step_cons', type=float, default=0.1,
                        help='Step constant to limit the first epoch changes')
    parser.add_argument('--seed', type=int, default=2022, help='Random seed for reproducibility')
    parser.add_argument('--print_freq', type=int, default=10, help='Print frequency of training details')
    parser.add_argument('--savemodel', type=str, default="../modelStat/final_model.pth", help='save exp_model file_name')
    parser.add_argument('--patience', type=int, default=20, help='early stop patience')
    parser.add_argument('--presave_ratio', type=float, default=0.90,
                        help='Preservation ratio for feature and weight updates')
    args = parser.parse_args()
    main(args)
