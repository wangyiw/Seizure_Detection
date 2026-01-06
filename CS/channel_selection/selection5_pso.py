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
from copy import deepcopy
from deap import base, creator, tools, algorithms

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


# # 　增长截断：逐步选择最佳通道子集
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



# 定义 NSGA-II 问题
class NSGA2_Channel_Selection:
    def __init__(self, max_iter=100, pop_size=100, p_crossover=0.7, p_mutation=0.2, mu=0.02):
        self.max_iter = max_iter
        self.pop_size = pop_size
        self.p_crossover = p_crossover
        self.p_mutation = p_mutation
        self.mu = mu

    def run(self, sorted_channels, data, labels):
        # 初始化 NSGA-II 算法
        toolbox = base.Toolbox()

        # 定义单个个体的适应度 (最大化准确率，最小化通道数量)
        creator.create("FitnessMulti", base.Fitness, weights=(1.0, -1.0))  # (最大化准确率，最小化通道数量)
        creator.create("Individual", list, fitness=creator.FitnessMulti)

        # 定义个体初始化
        toolbox.register("attr_bool", np.random.randint, 0, 2)
        toolbox.register("individual", tools.initRepeat, creator.Individual, toolbox.attr_bool, n=len(sorted_channels))
        toolbox.register("population", tools.initRepeat, list, toolbox.individual)

        # 定义交叉和变异操作
        toolbox.register("mate", tools.cxTwoPoint)
        toolbox.register("mutate", tools.mutFlipBit, indpb=self.p_mutation)
        toolbox.register("select", tools.selNSGA2)
        toolbox.register("evaluate", self.evaluate_individual, sorted_channels=sorted_channels, data=data,
                         labels=labels)

        # 初始化种群
        pop = toolbox.population(n=self.pop_size)

        # 运行遗传算法
        algorithms.eaMuPlusLambda(pop, toolbox, mu=self.pop_size, lambda_=self.pop_size, cxpb=self.p_crossover,
                                  mutpb=self.mu, ngen=self.max_iter,
                                  stats=None, halloffame=None, verbose=True)

        # 获取 Pareto 前沿
        pareto_front = tools.sortNondominated(pop, len(pop), first_front_only=True)[0]

        # 返回 Pareto 前沿解集
        return [sorted_channels[i] for i in range(len(sorted_channels)) if pareto_front[0][i] == 1]

    def evaluate_individual(self, individual, sorted_channels, data, labels):
        """计算个体的适应度，即分类准确率和选择通道数量"""
        # 根据个体的二进制编码选择通道
        selected_channels = [sorted_channels[i] for i in range(len(individual)) if individual[i] == 1]

        if len(selected_channels) == 0:
            return 0.0, 9999  # 防止没有选择通道的情况

        # 使用 SVM 评估分类准确率
        accuracy = svmclassifier(selected_channels, data, labels)

        # 返回 (分类准确率, 选择的通道数量)
        return accuracy, len(selected_channels)


# 更新主程序 main 函数，调用 NSGA-II 进行通道选择
def main(args):
    data_path = args.datafiles_path

    # 读取数据
    data = pd.read_csv(data_path)
    labels = data['label']
    data = data.drop('label', axis=1)

    # 数据归一化
    data_col = data.columns
    scaler = MinMaxScaler()
    scaler.fit(np.array(data))
    data_arr = scaler.transform(np.array(data))
    data = pd.DataFrame(data_arr, columns=data_col)

    # 获取按频带划分的数据
    subBand_data = band_wise_data(data.copy())

    # Fisher Score 计算并排序通道
    sorted_channels = get_fisher_score(subBand_data, labels)

    # 使用 NSGA-II 进行通道选择
    nsga2 = NSGA2_Channel_Selection(max_iter=100, pop_size=100)
    optimal_channels = nsga2.run(sorted_channels, data, labels)

    # 输出选择的最优通道
    print("Optimal Channels selected by NSGA-II:", optimal_channels)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    channels = ['FP1-F7', 'F7-T7', 'T7-P7', 'P7-O1', 'FP1-F3', 'F3-C3',
                'C3-P3', 'P3-O1', 'FP2-F4', 'F4-C4', 'C4-P4', 'P4-O2',
                'FP2-F8', 'F8-T8', 'T8-P8-0', 'P8-O2', 'FZ-CZ', 'CZ-PZ',
                'P7-T7', 'T7-FT9', 'FT9-FT10', 'FT10-T8']
    datafiles_path = r'E:\Data\chbmit\CHB-Process\chb01-22cs\chb01\chb01_fisher_normalized.csv'

    parser.add_argument("--datafiles_path", type=str, default=datafiles_path, help="Location of subject wise datafiles")
    args = parser.parse_args()
    main(args)
