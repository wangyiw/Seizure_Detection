import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.autograd as autograd
from torch.distributions.normal import Normal


class BayesianInvariancePenaltyLoss(nn.Module):
    r"""Bayesian Invariance Penalty Loss.
    Extends the IRM Loss with Bayesian uncertainty, adding variance to the scale parameter used to simulate different environments.
    """

    def __init__(self, mean=1.0, stddev=0.1):
        super(BayesianInvariancePenaltyLoss, self).__init__()
        # 设置均值和标准差，作为 scale 的初始分布
        # self.mean = torch.tensor(mean, requires_grad=True)
        # self.stddev = torch.tensor(stddev, requires_grad=True)
        self.mean = nn.Parameter(torch.tensor(mean, requires_grad=True))
        self.stddev = nn.Parameter(torch.tensor(stddev, requires_grad=True))
        # 定义正态分布
        self.dist = Normal(self.mean, self.stddev)

    def forward(self, y: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        # 从贝叶斯分布中采样两个不同的scale，模拟不同环境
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

        # 加入KL散度惩罚，确保采样的scale参数在一定范围内波动
        kl_divergence = 0.5 * (self.stddev**2 + self.mean**2 - torch.log(self.stddev) - 1)

        # 最终损失包含 IRM 惩罚项和 KL 散度
        total_loss = penalty + kl_divergence
        return total_loss
