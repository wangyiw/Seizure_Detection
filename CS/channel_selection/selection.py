# Importing python Library
import argparse, os
import warnings, copy
import pandas as pd
import random
import numpy as np
from sklearn import svm
from sklearn.model_selection import KFold
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import MinMaxScaler
from CS.skfeature.utility.construct_W import construct_W
from scipy.sparse import diags

warnings.filterwarnings('ignore')

random.seed(42)
np.random.seed(42)


def fisher_score(X, y):
    """
    This function implements the fisher score feature selection, steps are as follows:
    1. Construct the affinity matrix W in fisher score way 以fisher score构造权重矩阵w
    2. For the r-th feature, we define fr = X(:,r), D = diag(W*ones), ones = [1,...,1]', L = D - W
    3. Let fr_hat = fr - (fr'*D*ones)*ones/(ones'*D*ones)
    4. Fisher score for the r-th feature is score = (fr_hat'*D*fr_hat)/(fr_hat'*L*fr_hat)-1

     计算 Fisher Score 的函数，步骤如下：
    1. 使用 Fisher Score 方法构造权重矩阵 W
    2. 对于第 r 个特征，定义 fr = X[:,r]，D = diag(W*ones)，ones = [1,...,1]'，L = D - W
    3. 令 fr_hat = fr - (fr'*D*ones)*ones/(ones'*D*ones)
    4. 第 r 个特征的 Fisher score 为 score = (fr_hat'*D*fr_hat)/(fr_hat'*L*fr_hat)-1


    Input
    -----
    X: {numpy array}, shape (n_samples, n_features) （样本，特征）
        input data
    y: {numpy array}, shape (n_samples,)
        input class labels
    Output
    ------
    score: {numpy array}, shape (n_features,)
        fisher score for each feature
    Reference
    ---------
    He, Xiaofei et al. "Laplacian Score for Feature Selection." NIPS 2005.
    Duda, Richard et al. "Pattern classification." John Wiley & Sons, 2012.
    """
    # Construct weight matrix W in a fisherScore way 构造权重矩阵W fisher score
    kwargs = {"neighbor_mode": "supervised", "fisher_score": True, 'y': y}
    W = construct_W(X, **kwargs)  # 构造权重矩阵W，W定义了样本之间的相似性，

    # build the diagonal D matrix from affinity matrix W 从权重矩阵W 构造对角线D矩阵
    D = np.array(W.sum(axis=1))  # 对角矩阵D
    L = W # 拉普拉斯矩阵
    tmp = np.dot(np.transpose(D), X)
    D = diags(np.transpose(D), [0])
    Xt = np.transpose(X)
    t1 = np.transpose(np.dot(Xt, D.todense()))
    t2 = np.transpose(np.dot(Xt, L.todense()))

    # compute the numerator of Lr 计算Lr的分子部分
    D_prime = np.sum(np.multiply(t1, X), 0) - np.multiply(tmp, tmp) / D.sum()
    # compute the denominator of Lr 分母部分计算
    L_prime = np.sum(np.multiply(t2, X), 0) - np.multiply(tmp, tmp) / D.sum()
    # avoid the denominator of Lr to be 0 避免分母为0
    D_prime[D_prime < 1e-12] = 10000
    lap_score = 1 - np.array(np.multiply(L_prime, 1 / D_prime))[0, :]
    # lap_score 越低 fisher score越高

    # compute fisher score from laplacian score, where fisher_score = 1/lap_score - 1
    # 从拉普拉斯得分计算 fisher score 公式如下
    score = 1.0 / lap_score - 1
    return np.transpose(score)


# 获取fisher score 并排序
def get_fisher_score(subBand_data, label):
    delta = np.array(subBand_data['delta'])
    theta = np.array(subBand_data['theta'])
    alpha = np.array(subBand_data['alpha'])
    beta = np.array(subBand_data['beta'])
    gamma = np.array(subBand_data['gamma'])
    label = np.array(label)

    # 计算各波段的　fisher score
    fscore_delta = fisher_score(delta, label)
    fscore_theta = fisher_score(theta, label)
    fscore_alpha = fisher_score(alpha, label)
    fscore_beta = fisher_score(beta, label)
    fscore_gamma = fisher_score(gamma, label)

    # Total Avearge F-Score (Theta, Alpha, Beta, Gamma) 取平均
    final_f_score = (fscore_delta + fscore_theta + fscore_alpha + fscore_beta + fscore_gamma) / 5
    fvalues = pd.Series(final_f_score, index=channels)
    # 按分数降序排列
    sorted_fvalues = fvalues.sort_values(ascending=False)

    # 打印 Fisher 评分通道顺序
    print("Fisher Scores for Channels:")
    print(sorted_fvalues)

    # 获取评分最高的前三个通道
    top_3_channels = list(sorted_fvalues.index[:3])
    print("Top 3 Channels: ", top_3_channels)

    sort_channel_names = list(sorted_fvalues.index)

    # 按原始顺序排列 Fisher 分数
    original_order_fvalues = pd.Series(final_f_score, index=channels)
    original_order_fvalues = original_order_fvalues.reindex(channels).fillna(0)

    print("Fisher Scores in Original Channel Order:")
    print(original_order_fvalues)

    return sort_channel_names  # 返回排序后的通道名称


# Loading the dataset
def svmclassifier(channel_name, data, labels):
    channel_names = []
    for i in range(0, len(channel_name)):
        draft = channel_name[i]
        channel_names.append(draft + "_delta")
        channel_names.append(draft + "_alpha")
        channel_names.append(draft + "_beta")
        channel_names.append(draft + "_gamma")
        channel_names.append(draft + "_theta")
    x, y = data[channel_names], np.array(labels)  # 提取特定通道的特征和标签
    # Implementing cross validation
    k = 10
    kf = KFold(n_splits=k, shuffle=True, random_state=42)
    acc_score = []
    for train_index, test_index in kf.split(x):
        x_train, x_test = x.iloc[train_index, :], x.iloc[test_index, :]
        y_train, y_test = y[train_index], y[test_index]
        model = svm.SVC(kernel='poly')  # 多项式核SVM
        model.fit(x_train, y_train)  # 训练SVM
        pred_values = model.predict(x_test)  # 预测结果
        # pred_values = exp_model.predict(x_test)
        acc = accuracy_score(pred_values, y_test)  # 计算准确度
        acc_score.append(acc)
    avg_acc_score = sum(acc_score) / k  # 计算平均准确度
    return avg_acc_score


# 　增长截断：逐步选择最佳通道子集
# def growing_phase(channel_name, data, labels):
#     global global_acc
#     cn = channel_name[0]  # 选择FISHER最高的通道
#     acc = svmclassifier([cn], data.copy(), labels)  # 使用单个通道评估分类精度
#     cn_list = []
#     cn_list.append(cn)
#     sort_cn = []
#     for i in range(1, len(channel_name)):
#         cur_cn = channel_name[i]
#         cn_list.append(cur_cn)
#         cur_acc = svmclassifier(cn_list, data.copy(), labels)  # 评估增加当前通道后的分类精度
#         if (cur_acc < acc):
#             cn_list.remove(cur_cn)  # 精度下降则移除该通道
#         else:
#             acc = cur_acc
#     print('Accuracy in Growing Phase: ', acc * 100)
#     global_acc = acc
#     print('No of selected channels in Growing Phase: ', len(cn_list))
#     print('Channels selected in Growing Phase: ', cn_list)
#     return cn_list


# 　增长 L 减少 R：逐步选择最佳通道子集
def growing_and_shrinking_phase(channel_name, data, labels):
    global global_acc
    cn = channel_name[0]  # 初始选择Fisher Score最高的通道
    acc = svmclassifier([cn], data.copy(), labels)
    cn_list = [cn]

    # 增长阶段：添加通道，设置提前终止条件
    no_improvement_count = 0
    max_no_improvement = 3  # 连续3次无显著提升则停止
    improvement_threshold = 0.005  # 准确率提升至少0.5%

    for i in range(1, len(channel_name)):
        if no_improvement_count >= max_no_improvement:
            break  # 提前终止增长阶段

        cur_cn = channel_name[i]
        temp_list = cn_list.copy()
        temp_list.append(cur_cn)
        cur_acc = svmclassifier(temp_list, data.copy(), labels)

        # 只有当准确率提升超过阈值才保留该通道
        if cur_acc > acc + improvement_threshold:
            cn_list = temp_list
            acc = cur_acc
            no_improvement_count = 0  # 重置计数器
        else:
            no_improvement_count += 1

    print('增长阶段后准确率: {:.2f}%'.format(acc * 100))
    print('增长阶段选择通道数:', len(cn_list))
    print('增长阶段选择通道:', cn_list)

    # 缩减阶段：多次迭代剔除冗余通道
    changed = True
    while changed:
        changed = False
        # 逆序检查每个通道
        for i in range(len(cn_list) - 1, -1, -1):
            temp_list = cn_list.copy()
            removed_cn = temp_list.pop(i)
            temp_acc = svmclassifier(temp_list, data.copy(), labels)

            # 如果移除后准确率不低于当前，则保留该变化
            if temp_acc >= acc:
                cn_list = temp_list
                acc = temp_acc
                changed = True  # 标记有变化，需继续检查
                break  # 跳出当前循环，重新开始检查

    print('缩减阶段后最终准确率: {:.2f}%'.format(acc * 100))
    print('最终选择通道数:', len(cn_list))
    print('最终选择通道:', cn_list)

    global_acc = acc
    return cn_list
# def growing_and_shrinking_phase(channel_name, data, labels):
#     global global_acc
#     cn = channel_name[0]  # 选择FISHER最高的通道
#     acc = svmclassifier([cn], data.copy(), labels)  # 使用单个通道评估分类精度
#     cn_list = []
#     cn_list.append(cn)
#
#     # Growth phase - 增长 L 阶段
#     for i in range(1, len(channel_name)):
#         cur_cn = channel_name[i]
#         cn_list.append(cur_cn)
#         cur_acc = svmclassifier(cn_list, data.copy(), labels)  # 评估增加当前通道后的分类精度
#         if cur_acc < acc:
#             cn_list.remove(cur_cn)  # 精度下降则移除该通道
#         else:
#             acc = cur_acc  # 更新当前最高精度
#
#     print('Accuracy after Growing Phase: ', acc * 100)
#     print('No of selected channels after Growing Phase: ', len(cn_list))
#     print('Channels selected in Growing Phase: ', cn_list)
#
#     # Shrinking phase - 减少 R 阶段
#     for i in range(len(cn_list) - 1, -1, -1):  # 从最后一个开始，逐个去除通道
#         cur_cn = cn_list[i]
#         cn_list.remove(cur_cn)  # 尝试移除当前通道
#         cur_acc = svmclassifier(cn_list, data.copy(), labels)  # 评估移除后的精度
#         if cur_acc < acc:
#             cn_list.append(cur_cn)  # 如果精度下降，则保留该通道
#         else:
#             acc = cur_acc  # 如果精度提升，则移除该通道
#     print('Accuracy after Shrinking Phase: ', acc * 100)
#     print('No of selected channels after Shrinking Phase: ', len(cn_list))
#     print('Channels selected in Shrinking Phase: ', cn_list)
#
#     global_acc = acc  # 更新全局精度
#     return cn_list  # 返回最终选择的通道子集
# def growing_and_shrinking_phase_optimized(channel_name, data, labels, max_channels=5):
#     """
#     优化的增L减R方法：通过逐步增加和减少通道来选择最优子集，限制通道数为max_channels。
#     """
#     global global_acc
#     cn = channel_name[0]  # 选择FISHER最高的通道
#     acc = svmclassifier([cn], data.copy(), labels)  # 使用单个通道评估分类精度
#     cn_list = [cn]
#
#     # Growth phase - 增长 L 阶段
#     for i in range(1, len(channel_name)):
#         if len(cn_list) >= max_channels:  # 如果已选择的通道达到最大值，停止增长
#             break
#         cur_cn = channel_name[i]
#         cn_list.append(cur_cn)
#         cur_acc = svmclassifier(cn_list, data.copy(), labels)  # 评估增加当前通道后的分类精度
#         if cur_acc > acc:  # 精度提升，保留通道
#             acc = cur_acc
#         else:  # 精度下降，移除通道
#             cn_list.remove(cur_cn)
#
#     print('Accuracy after Growing Phase: ', acc * 100)
#     print('No of selected channels after Growing Phase: ', len(cn_list))
#     print('Channels selected in Growing Phase: ', cn_list)
#
#     # Shrinking phase - 减少 R 阶段
#     for i in range(len(cn_list) - 1, -1, -1):  # 从最后一个开始，逐个去除通道
#         cur_cn = cn_list[i]
#         cn_list.remove(cur_cn)  # 尝试移除当前通道
#         cur_acc = svmclassifier(cn_list, data.copy(), labels)  # 评估移除后的精度
#         if cur_acc < acc:  # 精度下降，保留通道
#             cn_list.append(cur_cn)
#         else:  # 精度提升，移除通道
#             acc = cur_acc
#
#     print('Accuracy after Shrinking Phase: ', acc * 100)
#     print('No of selected channels after Shrinking Phase: ', len(cn_list))
#     print('Channels selected in Shrinking Phase: ', cn_list)
#
#     global_acc = acc  # 更新全局精度
#     return cn_list  # 返回最终选择的通道子集


# 根据波段划分数据
def band_wise_data(data):
    delta_feat, theta_feat, alpha_feat, beta_feat, gamma_feat = [], [], [], [], []
    for ich in channels:
        delta_feat.append(ich + '_delta')
        theta_feat.append(ich + '_theta')
        alpha_feat.append(ich + '_alpha')
        beta_feat.append(ich + '_beta')
        gamma_feat.append(ich + '_gamma')
    delta = data[delta_feat]
    theta = data[theta_feat]
    alpha = data[alpha_feat]
    beta = data[beta_feat]
    gamma = data[gamma_feat]
    subBand_data = dict(delta=delta, theta=theta, alpha=alpha, beta=beta, gamma=gamma)
    return subBand_data


def main(args):
    data_path = args.datafiles_path

    # Read the csv file
    # data = pd.read_csv(data_path + '/' + args.subject + '_valence.csv')
    data = pd.read_csv(data_path)
    # Get the class label
    labels = data['label']
    data = data.drop('label', axis=1)
    # Do Min-Max scalling　MIN_MAX 归一化
    data_col = data.columns
    scaler = MinMaxScaler()
    scaler.fit(np.array(data))
    data_arr = scaler.transform(np.array(data))
    data = pd.DataFrame(data_arr, columns=data_col)

    # Get band wise data 获取按频带划分的信号
    subBand_data = band_wise_data(data.copy())
    # Sorted channels based on fscore 按fscore排序的通道子集
    sorted_channels = get_fisher_score(subBand_data, labels)

    # 获取最佳通道
    # optimal_channels = growing_and_shrinking_phase(sorted_channels, data, labels)
    optimal_channels = growing_and_shrinking_phase(sorted_channels, data, labels)

    # optimal_channels = shrinking_phase(sorted_channels, data, labels)
    # 原始通道顺序
    original_order_optimal_channels = [ch for ch in channels if ch in optimal_channels]
    print("Original Channels in Original Order:")
    print(original_order_optimal_channels)
    # 输出按评分降序排列的通道名称
    print("Channels sorted by Fisher Scores:")
    print(sorted_channels)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # Global Variables
    # channels = ['FP1-F7', 'F7-T7', 'T7-P7', 'P7-O1', 'FP1-F3', 'F3-C3', 'C3-P3', 'P3-O1', 'FZ-CZ', 'CZ-PZ', 'FP2-F4',
    #             'F4-C4', 'C4-P4', 'P4-O2', 'FP2-F8', 'F8-T8', 'T8-P8-0', 'P8-O2']

    channels = ['FP1-F7', 'F7-T7', 'T7-P7', 'P7-O1', 'FP1-F3', 'F3-C3',
                'C3-P3', 'P3-O1', 'FP2-F4', 'F4-C4', 'C4-P4', 'P4-O2',
                'FP2-F8', 'F8-T8', 'T8-P8-0', 'P8-O2', 'FZ-CZ', 'CZ-PZ',
                'P7-T7', 'T7-FT9', 'FT9-FT10', 'FT10-T8']
    # ['F8-T8', 'F7-T7', 'P4-O2', 'F3-C3', 'C3-P3', 'FP1-F3', 'FP2-F4', 'C4-P4']

    # put the path location of datfiles folder s.t. subject wise folder should contain datafiles
    datafiles_path = r'E:\Data\chbmit\CHB-CS\chb24.csv'

    parser.add_argument("--datafiles_path", type=str, default=datafiles_path, help="Location of subject wise datafiles")
    args = parser.parse_args()
    main(args)
