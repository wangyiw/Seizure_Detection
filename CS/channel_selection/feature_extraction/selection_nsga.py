# Importing python Library
from deap import base, creator, tools, algorithms
import random
import numpy as np
import argparse, os
import warnings, copy
import pandas as pd
from sklearn import svm
from sklearn.model_selection import KFold
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import MinMaxScaler
from code.skfeature.utility.construct_W import construct_W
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
    W = construct_W(X, **kwargs)

    # build the diagonal D matrix from affinity matrix W 从权重矩阵W 构造对角线D矩阵
    D = np.array(W.sum(axis=1))
    L = W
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

    # compute fisher score from laplacian score, where fisher_score = 1/lap_score - 1
    # 从拉普拉斯得分计算 fisher score 公式如下
    score = 1.0 / lap_score - 1
    return np.transpose(score)


# 获取fisher score 并排序
def get_fisher_score(subBand_data, label):
    theta = np.array(subBand_data['theta'])
    alpha = np.array(subBand_data['alpha'])
    beta = np.array(subBand_data['beta'])
    gamma = np.array(subBand_data['gamma'])
    label = np.array(label)

    # 计算各波段的　fisher score
    fscore_theta = fisher_score(theta, label)
    fscore_alpha = fisher_score(alpha, label)
    fscore_beta = fisher_score(beta, label)
    fscore_gamma = fisher_score(gamma, label)

    # Total Avearge F-Score (Theta, Alpha, Beta, Gamma) 取平均
    final_f_score = (fscore_theta + fscore_alpha + fscore_beta + fscore_gamma) / 4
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
    """使用SVM对指定通道集进行分类并计算准确率"""
    channel_names = []
    for ch in channel_name:
        channel_names.extend([f"{ch}_alpha", f"{ch}_beta", f"{ch}_gamma", f"{ch}_theta"])
    x, y = data[channel_names], np.array(labels)

    kf = KFold(n_splits=10, shuffle=True, random_state=42)
    acc_scores = []

    for train_index, test_index in kf.split(x):
        x_train, x_test = x.iloc[train_index, :], x.iloc[test_index, :]
        y_train, y_test = y[train_index], y[test_index]

        model = svm.SVC(kernel='poly')  # 使用多项式核的SVM
        model.fit(x_train, y_train)
        pred_values = model.predict(x_test)
        acc_scores.append(accuracy_score(y_test, pred_values))

    return np.mean(acc_scores)


def optimize_channels_nsga2(sorted_channels, data, labels):
    """使用NSGA-II优化通道选择，考虑分类准确率和通道数量"""

    creator.create("FitnessMulti", base.Fitness, weights=(1.0, -1.0))  # 最大化准确率，最小化通道数量
    creator.create("Individual", list, fitness=creator.FitnessMulti)

    def create_individual():
        # 生成一个初始个体，每个通道以0.5的概率被选中
        return creator.Individual([random.randint(0, 1) for _ in range(len(sorted_channels))])

    toolbox = base.Toolbox()
    toolbox.register("individual", create_individual)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)

    def evaluate(individual):
        selected_channels = [sorted_channels[i] for i in range(len(individual)) if individual[i] == 1]
        if not selected_channels:
            return 0.0, len(sorted_channels)  # 如果没有选择任何通道，返回最低准确率和最大通道数量

        accuracy = svmclassifier(selected_channels, data, labels)
        return accuracy, len(selected_channels)  # 返回准确率和选择的通道数量

    toolbox.register("evaluate", evaluate)
    toolbox.register("mate", tools.cxTwoPoint)
    toolbox.register("mutate", tools.mutFlipBit, indpb=0.05)
    toolbox.register("select", tools.selNSGA2)

    population = toolbox.population(n=100)
    ngen = 50
    cxpb = 0.7
    mutpb = 0.2

    algorithms.eaMuPlusLambda(population, toolbox, mu=100, lambda_=200, cxpb=cxpb, mutpb=mutpb, ngen=ngen,
                              stats=None, halloffame=None, verbose=True)

    best_individuals = tools.sortNondominated(population, len(population), first_front_only=True)[0]
    best_solution = tools.selBest(best_individuals, 1)[0]
    best_channels = [sorted_channels[i] for i in range(len(best_solution)) if best_solution[i] == 1]

    print("Best selected channels:", best_channels)
    print("Best accuracy:", best_solution.fitness.values[0])
    print("Number of channels selected:", best_solution.fitness.values[1])

    return best_channels


# 根据波段划分数据
def band_wise_data(data):
    theta_feat, alpha_feat, beta_feat, gamma_feat = [], [], [], []
    for ich in channels:
        theta_feat.append(ich + '_theta')
        alpha_feat.append(ich + '_alpha')
        beta_feat.append(ich + '_beta')
        gamma_feat.append(ich + '_gamma')

    theta = data[theta_feat]
    alpha = data[alpha_feat]
    beta = data[beta_feat]
    gamma = data[gamma_feat]
    subBand_data = dict(theta=theta, alpha=alpha, beta=beta, gamma=gamma)
    return subBand_data


# def main(args):
#     data_path = args.datafiles_path
#
#     # Read the csv file
#     # data = pd.read_csv(data_path + '/' + args.subject + '_valence.csv')
#     data = pd.read_csv(data_path)
#     # Get the class label
#     labels = data['label']
#     data = data.drop('label', axis=1)
#     # Do Min-Max scalling　MIN_MAX 归一化
#     data_col = data.columns
#     scaler = MinMaxScaler()
#     scaler.fit(np.array(data))
#     data_arr = scaler.transform(np.array(data))
#     data = pd.DataFrame(data_arr, columns=data_col)
#
#     # Get band wise data 获取按频带划分的信号
#     subBand_data = band_wise_data(data.copy())
#     # Sorted channels based on fscore 按fscore排序的通道子集
#     sorted_channels = get_fisher_score(subBand_data, labels)
#
#     # 获取最佳通道
#     optimal_channels = optimize_channels_pso(sorted_channels, data, labels)
#     # optimal_channels = shrinking_phase(sorted_channels, data, labels)
#     # 原始通道顺序
#     original_order_optimal_channels = [ch for ch in channels if ch in optimal_channels]
#     print("Original Channels in Original Order:")
#     print(original_order_optimal_channels)
#     # 输出按评分降序排列的通道名称
#     print("Channels sorted by Fisher Scores:")
#     print(sorted_channels)
#
#
# if __name__ == "__main__":
#     parser = argparse.ArgumentParser()
#     # Global Variables
#     channels = ['FP1-F7', 'F7-T7', 'T7-P7', 'P7-O1', 'FP1-F3', 'F3-C3', 'C3-P3', 'P3-O1', 'FZ-CZ', 'CZ-PZ', 'FP2-F4',
#                 'F4-C4', 'C4-P4', 'P4-O2', 'FP2-F8', 'F8-T8', 'T8-P8-0', 'P8-O2']
#
#     # put the path location of datfiles folder s.t. subject wise folder should contain datafiles
#     datafiles_path = r'E:\Data\chbmit\chb01_fisher\chb01_fisher4.csv'
#
#     parser.add_argument("--datafiles_path", type=str, default=datafiles_path, help="Location of subject wise datafiles")
#     args = parser.parse_args()
#     main(args)


def main(args):
    data_path = args.datafiles_path

    # 读取数据集
    data = pd.read_csv(data_path)
    labels = data['label']
    data = data.drop('label', axis=1)

    # 归一化数据
    scaler = MinMaxScaler()
    data = pd.DataFrame(scaler.fit_transform(data), columns=data.columns)

    # 获取按频带划分的数据
    subBand_data = band_wise_data(data)

    # 基于Fisher评分排序通道
    sorted_channels = get_fisher_score(subBand_data, labels)

    # 使用PSO优化通道选择
    optimal_channels = optimize_channels_nsga2(sorted_channels, data, labels)

    print("Optimal channels after PSO optimization:", optimal_channels)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    channels = ['FP1-F7', 'F7-T7', 'T7-P7', 'P7-O1', 'FP1-F3', 'F3-C3', 'C3-P3', 'P3-O1', 'FZ-CZ', 'CZ-PZ', 'FP2-F4',
                'F4-C4', 'C4-P4', 'P4-O2', 'FP2-F8', 'F8-T8', 'T8-P8-0', 'P8-O2']

    datafiles_path = r'E:\Data\chbmit\chb01_fisher\chb01_fisher4.csv'

    parser.add_argument("--datafiles_path", type=str, default=datafiles_path, help="Location of subject wise datafiles")
    args = parser.parse_args()
    main(args)
