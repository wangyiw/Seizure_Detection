import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.autograd as autograd
from torch.distributions.normal import Normal


class BayesianInvariancePenaltyLoss2(nn.Module):
    r"""Bayesian Invariance Penalty Loss with Variational Inference.
    Extends the IRM Loss with Bayesian uncertainty, adding variance to the scale parameter used to simulate different environments.
    """

    def __init__(self, mean=1.0, stddev=0.1, prior_mean=0.0, prior_std=1.0):
        super(BayesianInvariancePenaltyLoss2, self).__init__()
        # 定义变分分布参数和先验分布参数
        self.mean = nn.Parameter(torch.tensor(mean, dtype=torch.float32))  # 变分分布的均值
        self.stddev = nn.Parameter(torch.tensor(stddev, dtype=torch.float32))  # 变分分布的标准差
        self.prior_mean = prior_mean  # 先验分布的均值
        self.prior_std = prior_std  # 先验分布的标准差

        # 定义正态分布
        self.dist = Normal(self.mean, self.stddev)  # 变分分布

    def forward(self, y: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        # 从变分分布中采样两个不同的scale，模拟不同环境
        scale_1 = self.dist.rsample()
        scale_2 = self.dist.rsample()

        # 计算两个不同 scale 下的交叉熵损失
        loss_1 = F.cross_entropy(y[::2] * scale_1, labels[::2])
        loss_2 = F.cross_entropy(y[1::2] * scale_2, labels[1::2])

        # 计算不同 scale 对应的梯度
        grad_1 = autograd.grad(loss_1, [scale_1], create_graph=True)[0]
        grad_2 = autograd.grad(loss_2, [scale_2], create_graph=True)[0]

        # 计算梯度一致性损失
        penalty = torch.sum(grad_1 * grad_2)

        # 计算KL散度，约束变分后验分布与先验分布之间的差异
        kl_divergence = self.kl_divergence(self.mean, self.stddev)

        # 最终损失包含 IRM 惩罚项和 KL 散度
        total_loss = penalty + kl_divergence
        return total_loss

    def kl_divergence(self, mean_q, stddev_q):
        """计算变分后验分布与先验分布之间的KL散度"""
        prior = Normal(self.prior_mean, self.prior_std)  # 先验分布
        q = Normal(mean_q, stddev_q)  # 变分后验分布

        # 使用KL散度公式：KL(q || p) = E_q[log(q) - log(p)]
        kl = torch.sum(torch.log(prior.stddev) - torch.log(q.stddev) + (q.stddev ** 2 + (q.mean - prior.mean) ** 2) / (
                    2 * prior.stddev ** 2) - 0.5)
        return kl

    def re_init(self):
        # 重置变分参数
        self.mean.data = torch.randn_like(self.mean.data)
        self.stddev.data = torch.randn_like(self.stddev.data)
