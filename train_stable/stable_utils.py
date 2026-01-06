# coding:utf-8
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
import math


def weight_learner(cfeatures, pre_features, pre_weight1, args, global_epoch=0, iter=0):
    """

    :param cfeatures: cfeaturec经过随机傅里叶映射的特征
    :param pre_features: 输入的特征，即展平后的特征
    :param pre_weight1: 初始输入特征的权重
    :param global_epoch:
    :param iter:
    :return:
    """
    softmax = nn.Softmax(0)# 初始化样本权重的概率分布
    weight = Variable(torch.ones(cfeatures.size()[0], 1).cuda())# 将权重初始化为1
    weight.requires_grad = True
    cfeaturec = Variable(torch.FloatTensor(cfeatures.size()).cuda())# cfeaturec是复制的tensor，也就是暂存的存档
    cfeaturec.data.copy_(cfeatures.data) # 创建了一个 cfeatures 形状相同的 cfeaturec 张量，并将 cfeatures 的数据复制到 cfeaturec 中
    #cfeaturecs 就是cfeaturec经过随机傅里叶映射的特征
    all_feature = torch.cat([cfeaturec, pre_features.detach()], dim=0)
    # 复制的存档f_c 和 pre_feature 在dim0拼接->新的特征all_f
    optimizerbl = torch.optim.SGD([weight], lr=args.lrbl, momentum=0.9)
    # 优化全局特征的权重（all_feature) SGD

    for epoch in range(args.epochb):
        # 调整学习率，拼接当前权重额和之前的权重，all_weight是计算损失的权重矩阵
        lr_setter(optimizerbl, epoch, args, bl=True)
        all_weight = torch.cat((weight, pre_weight1.detach()), dim=0)
        optimizerbl.zero_grad()


        # 特征重加权过程
        lossb = lossb_expect(all_feature, softmax(all_weight), args.num_f, args.sum) # 计算去相关损失，归一化全局权重后输入到损失函数lossb_expect
        lossp = softmax(weight).pow(args.decay_pow).sum() # 正则化损失，控制权重正则化的
        lambdap = args.lambdap * max((args.lambda_decay_rate ** (global_epoch // args.lambda_decay_epoch)),
                                     args.min_lambda_times)# 正则化系数 这个系数随着训练逐渐衰减
        lossg = lossb / lambdap + lossp  # 最终优化目标 lossg= lossb/lamdap+lossp：去相关损失+权重正则化项loss
        if global_epoch == 0:
            lossg = lossg * args.first_step_cons

        lossg.backward(retain_graph=True)
        optimizerbl.step()

    if global_epoch == 0 and iter < 10:
        # 迭代次数小于10或从第一个epoch开始重加权，累加平均的方式更新
        pre_features = (pre_features * iter + cfeatures) / (iter + 1)
        pre_weight1 = (pre_weight1 * iter + weight) / (iter + 1)

    elif cfeatures.size()[0] < pre_features.size()[0]:
        # 特征数量小于prefeature 加权平均更新权重和特征
        pre_features[:cfeatures.size()[0]] = pre_features[:cfeatures.size()[0]] * args.presave_ratio + cfeatures * (
                    1 - args.presave_ratio)
        pre_weight1[:cfeatures.size()[0]] = pre_weight1[:cfeatures.size()[0]] * args.presave_ratio + weight * (
                    1 - args.presave_ratio)

    else:
        pre_features = pre_features * args.presave_ratio + cfeatures * (1 - args.presave_ratio)
        pre_weight1 = pre_weight1 * args.presave_ratio + weight * (1 - args.presave_ratio)

    softmax_weight = softmax(weight) # 样本权重

    return softmax_weight, pre_features, pre_weight1


def lr_setter(optimizer, epoch, args, bl=False):
    """Sets the learning rate to the initial LR decayed by 10 every 30 epochs
    动态调整学习率
    """

    lr = args.lr
    if bl:
        lr = args.lrbl * (0.1 ** (epoch // (args.epochb * 0.5)))
    else:
        if args.cos:
            lr *= ((0.01 + math.cos(0.5 * (math.pi * epoch / args.epochs))) / 1.01)
        else:
            if epoch >= args.epochs_decay[0]:
                lr *= 0.1
            if epoch >= args.epochs_decay[1]:
                lr *= 0.1
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr

def accuracy(output, target, topk=(1,)):
    """Computes the accuracy over the k top predictions for the specified values of k"""
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)

        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))

        res = []
        for k in topk:
            correct_k = correct[:k].view(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size))
        return res


def sd(x):
    return np.std(x, axis=0, ddof=1)


def sd_gpu(x):
    return torch.std(x, dim=0)


def normalize_gpu(x):
    x = F.normalize(x, p=1, dim=1)
    return x


def normalize(x):
    mean = np.mean(x, axis=0)
    std = sd(x)
    std[std == 0] = 1
    x = (x - mean) / std
    return x


def random_fourier_features_gpu(x, w=None, b=None, num_f=None, sum=True, sigma=None, seed=None):
    if num_f is None:
        num_f = 1
    n = x.size(0)
    r = x.size(1)
    x = x.view(n, r, 1)
    c = x.size(2)
    # 获取数据输入的形状
    if sigma is None or sigma == 0:
        sigma = 1  #　初始化权重
    if w is None:
        w = 1 / sigma * (torch.randn(size=(num_f, c)))
        b = 2 * np.pi * torch.rand(size=(r, num_f))
        b = b.repeat((n, 1, 1))

    Z = torch.sqrt(torch.tensor(2.0 / num_f).cuda())

    mid = torch.matmul(x.cuda(), w.t().cuda())
    # 将输入特征通过随机权重 ，w 进行线性变换，得到映射到傅里叶特征空间的中间结果 mid。

    mid = mid + b.cuda()
    mid -= mid.min(dim=1, keepdim=True)[0]
    mid /= mid.max(dim=1, keepdim=True)[0].cuda()
    mid *= np.pi / 2.0
    # 偏置后归一化，

    if sum:
        Z = Z * (torch.cos(mid).cuda() + torch.sin(mid).cuda())
    else:
        Z = Z * torch.cat((torch.cos(mid).cuda(), torch.sin(mid).cuda()), dim=-1)
    # 计算傅里叶特征，sin+cos

    return Z


def lossc(inputs, target, weight):
    loss = nn.NLLLoss(reduce=False)
    return loss(inputs, target).view(1, -1).mm(weight).view(1)


def cov(x, w=None):
    # 计算特征的加权协方差矩阵
    if w is None:
        n = x.shape[0]
        cov = torch.matmul(x.t(), x) / n
        e = torch.mean(x, dim=0).view(-1, 1)
        res = cov - torch.matmul(e, e.t())
    else:
        w = w.view(-1, 1)
        cov = torch.matmul((w * x).t(), x)
        e = torch.sum(w * x, dim=0).view(-1, 1)
        res = cov - torch.matmul(e, e.t())

    return res


def lossb_expect(cfeaturec, weight, num_f, sum=True):
    cfeaturecs = random_fourier_features_gpu(cfeaturec, num_f=num_f, sum=sum).cuda() # cfeatruecs是原特征的高位表示
    loss = Variable(torch.FloatTensor([0]).cuda())
    weight = weight.cuda()
    for i in range(cfeaturecs.size()[-1]):
        cfeaturec = cfeaturecs[:, :, i]

        cov1 = cov(cfeaturec, weight)
        cov_matrix = cov1 * cov1
        loss += torch.sum(cov_matrix) - torch.trace(cov_matrix)# 计算协方差矩阵的frobenius范数，特征之间的去相关程度，最小化协方差矩阵的非对角元素

    return loss


def lossq(cfeatures, cfs):
    return - cfeatures.pow(2).sum(1).mean(0).view(1) / cfs


def lossn(cfeatures):
    return cfeatures.mean(0).pow(2).mean(0).view(1)

def l1_regularization(cfeatures):
    """
    L1 稀疏性正则化
    :param cfeatures: 模型的输入特征
    :return: L1 正则化项
    """
    # 计算 L1 范数作为稀疏性约束
    return torch.sum(torch.abs(cfeatures))

if __name__ == '__main__':
    pass
