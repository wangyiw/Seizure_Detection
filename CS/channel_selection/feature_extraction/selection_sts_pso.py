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
from code.skfeature.utility.construct_W import construct_W
from scipy.sparse import diags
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
    channel_names = []
    for i in range(0, len(channel_name)):
        draft = channel_name[i]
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
def growing_phase(channel_name, data, labels):
    global_acc = None
    cn = channel_name[0]  # 选择FISHER最高的通道
    acc = svmclassifier([cn], data.copy(), labels)  # 使用单个通道评估分类精度
    cn_list = []
    cn_list.append(cn)
    sort_cn = []
    for i in range(1, len(channel_name)):
        cur_cn = channel_name[i]
        cn_list.append(cur_cn)
        cur_acc = svmclassifier(cn_list, data.copy(), labels)  # 评估增加当前通道后的分类精度
        if (cur_acc < acc):
            cn_list.remove(cur_cn)  # 精度下降则移除该通道
        else:
            acc = cur_acc
    print('Accuracy in Growing Phase: ', acc * 100)
    global_acc = acc
    print('No of selected channels in Growing Phase: ', len(cn_list))
    print('Channels selected in Growing Phase: ', cn_list)
    return cn_list


# 优化通道选择pso
def pso_optimize(selected_channels, sorted_channels, data, labels):
    # 定义多目标适应度
    creator.create("FitnessMax", base.Fitness, weights=(1.0, -1.0))  # 最大化准确率，最小化通道数量
    creator.create("Particle", list, fitness=creator.FitnessMax)

    # 粒子生成方式
    def create_particle():
        particle = creator.Particle([1 if ch in selected_channels else 0 for ch in sorted_channels])
        return particle

    # 定义速度和更新规则
    def update_particle(particle, best_particle):
        for i in range(len(particle)):
            if random.random() < 0.5:
                particle[i] = best_particle[i]  # 结合最优粒子信息
            else:
                particle[i] = 1 if random.random() < 0.5 else 0  # 随机改变

    toolbox = base.Toolbox()
    toolbox.register("particle", create_particle)
    toolbox.register("population", tools.initRepeat, list, toolbox.particle)
    toolbox.register("update", update_particle)

    # 定义适应度函数
    def evaluate(particle):
        selected = [sorted_channels[i] for i in range(len(particle)) if particle[i] == 1]
        if len(selected) == 0:  # 防止空选择
            return 0, len(particle)
        acc = svmclassifier(selected, data, labels)
        return acc, len(selected)

    toolbox.register("evaluate", evaluate)
    toolbox.register("select", tools.selBest)

    # 初始化粒子群
    population = toolbox.population(n=30)
    best_particle = tools.selBest(population, 1)[0]

    # PSO 迭代
    for gen in range(10):  # 可调节迭代次数
        for particle in population:
            fitness = toolbox.evaluate(particle)
            if fitness > particle.fitness.values:
                particle.fitness.values = fitness
            if fitness > best_particle.fitness.values:
                best_particle = copy.deepcopy(particle)
        for particle in population:
            toolbox.update(particle, best_particle)
        print(
            f"Generation {gen}: Best accuracy {best_particle.fitness.values[0] * 100:.2f}%, Channels {sum(best_particle)}")

    best_channels = [sorted_channels[i] for i in range(len(best_particle)) if best_particle[i] == 1]
    return best_channels, best_particle.fitness.values[0]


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
    optimal_channels = growing_phase(sorted_channels, data, labels)
    # optimal_channels = shrinking_phase(sorted_channels, data, labels)
    # PSO 优化阶段
    if "FitnessMax" not in creator.__dict__:
        creator.create("FitnessMax", base.Fitness, weights=(1.0, -1.0))
    if "Particle" not in creator.__dict__:
        creator.create("Particle", list, fitness=creator.FitnessMax)
    final_channels, final_acc = pso_optimize(optimal_channels, sorted_channels, data, labels)
    # 原始通道顺序
    original_order_optimal_channels = [ch for ch in channels if ch in optimal_channels]
    print("Original Channels in Original Order:")
    print(original_order_optimal_channels)
    # 输出按评分降序排列的通道名称
    print("Channels sorted by Fisher Scores:")
    print(sorted_channels)
    print("Final channels after PSO optimization:", final_channels)
    print("Final accuracy after PSO optimization:", final_acc * 100)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # Global Variables
    channels = ['FP1-F7', 'F7-T7', 'T7-P7', 'P7-O1', 'FP1-F3', 'F3-C3', 'C3-P3', 'P3-O1', 'FZ-CZ', 'CZ-PZ', 'FP2-F4',
                'F4-C4', 'C4-P4', 'P4-O2', 'FP2-F8', 'F8-T8', 'T8-P8-0', 'P8-O2']

    # put the path location of datfiles folder s.t. subject wise folder should contain datafiles
    datafiles_path = r'E:\Data\chbmit\chb01_fisher\chb01_feature\chb01_fisher4.csv'

    parser.add_argument("--datafiles_path", type=str, default=datafiles_path, help="Location of subject wise datafiles")
    args = parser.parse_args()
    main(args)
