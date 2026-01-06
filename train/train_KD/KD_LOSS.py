import torch
from torch import nn


def distillation_loss(student_outputs, teacher_outputs, labels, alpha=0.5, T=2.0):
    """
    计算知识蒸馏损失.
    :param student_outputs: 学生模型的输出
    :param teacher_outputs: 教师模型的输出
    :param labels: 真实标签
    :param alpha: 蒸馏损失与标签损失的权重
    :param T: 蒸馏温度
    """
    # 交叉熵损失，使用学生模型的输出和真实标签
    ce_loss = nn.CrossEntropyLoss()(student_outputs, labels)

    # 蒸馏损失，使用KL散度来度量学生模型和教师模型输出的软目标差异
    soft_teacher_outputs = torch.softmax(teacher_outputs / T, dim=1)
    soft_student_outputs = torch.log_softmax(student_outputs / T, dim=1)
    distillation_loss = nn.KLDivLoss()(soft_student_outputs, soft_teacher_outputs) * (T * T)

    # 返回加权后的总损失
    return alpha * ce_loss + (1 - alpha) * distillation_loss