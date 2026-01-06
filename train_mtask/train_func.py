import random

import numpy as np
import torch
from train_mtask.lossFunction.irm import InvariancePenaltyLoss as IRM_loss
from train_mtask.lossFunction.scl import SupConLoss as SCL_Loss
from train_mtask.lossFunction.coral import CorrelationAlignmentLoss as CORAL_loss

def train_ce(model, train_dataloader, optimizer, criterion):
    """
    仅CE_loss的过程
    """
    model.train()
    running_loss = 0.0
    correct_predictions = 0
    total_predictions = 0
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for inputs, labels in train_dataloader:
        inputs, labels = inputs.to(device).float(), labels.to(device).long()

        optimizer.zero_grad()
        outputs, _, _ = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = torch.max(outputs, 1)
        total_predictions += labels.size(0)
        correct_predictions += (predicted == labels).sum().item()

    epoch_loss = running_loss / len(train_dataloader)
    epoch_accuracy = correct_predictions / total_predictions

    return epoch_loss, epoch_accuracy


def train_scl(model, train_dataloader, optimizer, criterion, trade_off_scl):
    """
    监督对比损失
    :param model:
    :param train_dataloader:
    :param optimizer:
    :param criterion:
    :param scl_loss_fn:
    :param trade_scl:
    :return:
    """
    scl_loss_fn = SCL_Loss()
    model.train()
    running_loss = 0.0
    correct_predictions = 0
    total_predictions = 0
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for inputs, labels in train_dataloader:
        inputs, labels = inputs.to(device).float(), labels.to(device).long()

        optimizer.zero_grad()
        outputs, _, proj = model(inputs)
        loss_ce = criterion(outputs, labels)
        # SCL 损失的处理
        with torch.no_grad():
            sorted_labels, indices = torch.sort(labels)
            sorted_proj = proj[indices]
            intervals = []
            prev_label = sorted_labels[0]
            for idx, label in enumerate(sorted_labels):
                if label != prev_label:
                    intervals.append(idx)
                    prev_label = label
            intervals.append(len(labels))

        # 随机混合投影特征
        batch_size = labels.size(0)
        lam = np.random.uniform(0.9, 1.0)
        mix1 = torch.zeros_like(sorted_proj)
        mix2 = torch.zeros_like(sorted_proj)
        ex = 0
        for end in intervals:
            shuffle_indices1 = torch.randperm(end - ex) + ex
            shuffle_indices2 = torch.randperm(end - ex) + ex
            mix1[ex:end] = sorted_proj[shuffle_indices1]
            mix2[ex:end] = sorted_proj[shuffle_indices2]
            ex = end

        # 生成混合投影对
        p1 = lam * sorted_proj + (1 - lam) * mix1
        p2 = lam * sorted_proj + (1 - lam) * mix2
        paired_proj = torch.cat([p1.unsqueeze(1), p2.unsqueeze(1)], dim=1)  # 组合正负样本对

        # 计算 SCL 损失
        scl_loss = scl_loss_fn(paired_proj, labels)

        # 总损失
        loss = loss_ce + trade_off_scl * scl_loss
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = torch.max(outputs, 1)
        total_predictions += labels.size(0)
        correct_predictions += (predicted == labels).sum().item()

    epoch_loss = running_loss / len(train_dataloader)
    epoch_accuracy = correct_predictions / total_predictions

    return epoch_loss, epoch_accuracy


def train_irm(model, train_dataloader, optimizer, criterion, trade_off_irm, ndomain):
    """
    使用IRM损失的训练函数
    参数:
        exp_model: 待训练的模型
        train_dataloader: 数据加载器
        optimizer: 优化器
        criterion: 交叉熵损失函数
        trade_off: IRM损失的权重系数
        ndomain: 将每个批次划分的子域数
    返回:
        epoch_loss: 平均损失
        epoch_accuracy: 准确率
    """
    irm_loss = IRM_loss()
    model.train()
    running_loss = 0.0
    correct_predictions = 0
    total_predictions = 0
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for inputs, labels in train_dataloader:
        inputs, labels = inputs.to(device).float(), labels.to(device).long()

        optimizer.zero_grad()
        outputs, feature, _ = model(inputs)  # 获得输出的概率和特征
        loss_ce = criterion(outputs, labels)

        # 初始化IRM损失
        loss_penalty = 0

        # 将输出和标签按照域划分成多个子批次
        outputs_chunked = outputs.chunk(ndomain, dim=0)
        labels_chunked = labels.chunk(ndomain, dim=0)

        # 遍历每个子域，计算IRM损失并累加
        for y_per_domain, labels_per_domain in zip(outputs_chunked, labels_chunked):
            # IRM penalty loss, normalized by域数
            loss_penalty += irm_loss(y_per_domain, labels_per_domain) / ndomain

        # 计算总损失（交叉熵损失 + 加权IRM损失）
        loss = loss_ce + trade_off_irm * loss_penalty

        # 反向传播和优化
        loss.backward()
        optimizer.step()

        # 累加损失和准确性统计
        running_loss += loss.item()
        _, predicted = torch.max(outputs, 1)
        total_predictions += labels.size(0)
        correct_predictions += (predicted == labels).sum().item()

    # 计算平均损失和准确率
    epoch_loss = running_loss / len(train_dataloader)
    epoch_accuracy = correct_predictions / total_predictions

    return epoch_loss, epoch_accuracy


def train_mtask(model, train_dataloader, optimizer, criterion, trade_off_irm, trade_off_scl, ndomain=2):
    """
    使用IRM损失的训练函数
    参数:
        exp_model: 待训练的模型
        train_dataloader: 数据加载器
        optimizer: 优化器
        criterion: 交叉熵损失函数
        trade_off: 损失的权重系数
        ndomain: 将每个批次划分的子域数
    返回:
        epoch_loss: 平均损失
        epoch_accuracy: 准确率
    """
    irm_Loss_fn = IRM_loss()
    scl_Loss_fn = SCL_Loss()
    model.train()
    running_loss = 0.0
    correct_predictions = 0
    total_predictions = 0
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for inputs, labels in train_dataloader:
        inputs, labels = inputs.to(device).float(), labels.to(device).long()

        optimizer.zero_grad()
        outputs, feature, proj = model(inputs)  # 获得输出的概率和特征
        loss_ce = criterion(outputs, labels)

        # 初始化IRM损失
        loss_penalty = 0
        # 将输出和标签按照域划分成多个子批次
        outputs_chunked = outputs.chunk(ndomain, dim=0)
        labels_chunked = labels.chunk(ndomain, dim=0)

        # 遍历每个子域，计算IRM损失并累加
        for y_per_domain, labels_per_domain in zip(outputs_chunked, labels_chunked):
            # IRM penalty loss, normalized by域数
            loss_penalty += irm_Loss_fn(y_per_domain, labels_per_domain) / ndomain

        # 初始化 SCL 损失
        lam = np.random.uniform(0.9, 1.0)
        sorted_labels, indices = torch.sort(labels)
        sorted_proj = proj[indices]

        # 生成 SCL 的正负样本对
        intervals = []
        prev_label = sorted_labels[0]
        for idx, label in enumerate(sorted_labels):
            if label != prev_label:
                intervals.append(idx)
                prev_label = label
        intervals.append(len(labels))

        # 随机混合投影特征 shuffle
        mix1 = torch.zeros_like(sorted_proj)
        mix2 = torch.zeros_like(sorted_proj)
        ex = 0
        for end in intervals:
            shuffle_indices1 = torch.randperm(end - ex) + ex
            shuffle_indices2 = torch.randperm(end - ex) + ex
            mix1[ex:end] = sorted_proj[shuffle_indices1]
            mix2[ex:end] = sorted_proj[shuffle_indices2]
            ex = end

        # 混合投影特征
        p1 = lam * sorted_proj + (1 - lam) * mix1
        p2 = lam * sorted_proj + (1 - lam) * mix2
        paired_projections = torch.cat([p1.unsqueeze(1), p2.unsqueeze(1)], dim=1)

        # 计算 SCL 损失
        scl_loss = scl_Loss_fn(paired_projections, labels)

        # 计算总损失（交叉熵损失 + 加权IRM损失）
        loss = loss_ce + trade_off_irm * loss_penalty + trade_off_scl * scl_loss

        # 反向传播和优化
        loss.backward()
        optimizer.step()

        # 累加损失和准确性统计
        running_loss += loss.item()
        _, predicted = torch.max(outputs, 1)
        total_predictions += labels.size(0)
        correct_predictions += (predicted == labels).sum().item()

    # 计算平均损失和准确率
    epoch_loss = running_loss / len(train_dataloader)
    epoch_accuracy = correct_predictions / total_predictions

    return epoch_loss, epoch_accuracy



def train_multi_task(model, train_dataloader, optimizer, criterion, trade_off_coral, trade_off_scl, ndomain, num_selected_domains):
    """
    多任务训练，结合CE, CORAL 和 SCL 损失
    """
    model.train()
    coral_loss_fn = CORAL_loss()
    scl_loss_fn = SCL_Loss()
    running_loss = 0.0
    correct_predictions = 0
    total_predictions = 0
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for inputs, labels in train_dataloader:
        inputs, labels = inputs.to(device).float(), labels.to(device).long()

        optimizer.zero_grad()
        outputs, feats, proj = model(inputs)  # 获取模型的输出、特征和投影
        loss_ce = criterion(outputs, labels)  # CE损失

        # CORAL损失计算
        feats = feats.chunk(ndomain, dim=0)
        selected_domains = random.sample(range(ndomain), num_selected_domains)
        loss_coral = 0
        for i in range(len(selected_domains)):
            for j in range(i + 1, len(selected_domains)):
                f_i = feats[selected_domains[i]]
                f_j = feats[selected_domains[j]]
                loss_coral += coral_loss_fn(f_i, f_j)
        loss_coral /= len(selected_domains) * (len(selected_domains) - 1) / 2  # 平均CORAL损失

        # SCL损失计算
        with torch.no_grad():
            sorted_labels, indices = torch.sort(labels)
            sorted_proj = proj[indices]
            intervals = []
            prev_label = sorted_labels[0]
            for idx, label in enumerate(sorted_labels):
                if label != prev_label:
                    intervals.append(idx)
                    prev_label = label
            intervals.append(len(labels))

        lam = random.uniform(0.9, 1.0)
        mix1 = torch.zeros_like(proj)
        mix2 = torch.zeros_like(proj)
        ex = 0
        for end in intervals:
            shuffle_indices1 = torch.randperm(end - ex) + ex
            shuffle_indices2 = torch.randperm(end - ex) + ex
            mix1[ex:end] = proj[shuffle_indices1]
            mix2[ex:end] = proj[shuffle_indices2]
            ex = end

        p1 = lam * proj + (1 - lam) * mix1
        p2 = lam * proj + (1 - lam) * mix2
        paired_proj = torch.cat([p1.unsqueeze(1), p2.unsqueeze(1)], dim=1)
        loss_scl = scl_loss_fn(paired_proj, labels)  # SCL损失

        # 总损失
        loss = loss_ce + trade_off_coral * loss_coral + trade_off_scl * loss_scl
        loss.backward()
        optimizer.step()

        # 累加损失和准确率
        running_loss += loss.item()
        _, predicted = torch.max(outputs, 1)
        total_predictions += labels.size(0)
        correct_predictions += (predicted == labels).sum().item()

    epoch_loss = running_loss / len(train_dataloader)
    epoch_accuracy = correct_predictions / total_predictions

    return epoch_loss, epoch_accuracy