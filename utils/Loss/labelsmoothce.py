import torch
import torch.nn as nn
import torch.nn.functional as F

class LabelSmoothingCrossEntropy(nn.Module):
    def __init__(self, epsilon=0.1):
        """
        标签平滑的交叉熵损失。
        :param epsilon: 标签平滑参数，0 <= epsilon <= 1
        """
        super(LabelSmoothingCrossEntropy, self).__init__()
        self.epsilon = epsilon

    def forward(self, logits, labels):
        """
        前向传播计算损失。
        :param logits: 模型预测的输出 (batch_size, num_classes)
        :param labels: 实际的类别标签 (batch_size)
        """
        num_classes = logits.size(1)  # 类别数量
        device = logits.device  # 获取设备

        # 将标签转换为 one-hot 编码，并应用标签平滑
        labels_one_hot = torch.zeros_like(logits).scatter_(1, labels.unsqueeze(1), 1)
        labels_smooth = (1 - self.epsilon) * labels_one_hot + self.epsilon / num_classes

        # 计算 softmax 交叉熵损失
        log_probs = F.log_softmax(logits, dim=1)
        loss = -torch.sum(labels_smooth * log_probs, dim=1)

        return loss.mean()  # 返回平均损失
