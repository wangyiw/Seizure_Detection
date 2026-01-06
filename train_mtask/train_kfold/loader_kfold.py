import numpy as np
import torch
import os
from torch.utils.data import Dataset, DataLoader, Subset
from sklearn.model_selection import train_test_split
import random

"""
留一法，训练集的后百分之20作为验证集 train:val = 8:2 test
"""

def setup_seed(seed):
    """ 设置随机种子 """
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = True

class EEGDataset_k(Dataset):
    def __init__(self, root_dir):
        self.root_dir = root_dir
        self.classes = ['Normal', 'Seizure']
        self.data = []
        self.labels = []
        self.session_map = {}  # 记录每个发作次的数据索引

        # 遍历每个发作次
        for session_index in os.listdir(root_dir):
            session_dir = os.path.join(root_dir, session_index)
            if os.path.isdir(session_dir):  # 确保是文件夹
                session_indices = []
                for class_index, class_name in enumerate(self.classes):
                    class_dir = os.path.join(session_dir, class_name)
                    if os.path.isdir(class_dir):
                        for file_name in os.listdir(class_dir):
                            if file_name.endswith('.npy'):
                                file_path = os.path.join(class_dir, file_name)
                                data = np.load(file_path)
                                self.data.append(data)
                                self.labels.append(class_index)
                                session_indices.append(len(self.data) - 1)

                self.session_map[session_index] = session_indices

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        data = self.data[idx]
        label = self.labels[idx]
        if not torch.is_tensor(data):
            data = torch.tensor(data)
        data = data.float()
        return data, label

    def get_file_names(self, indices):
        """ 获取指定索引对应的文件名 """
        return [self.file_names[i] for i in indices]

    def hloocv_data_loaders(self, batch_size, seed):
        all_sessions = list(self.session_map.keys())
        setup_seed(seed)

        # Ensure the sessions are iterated in order (no random shuffling)
        for fold_num, test_session in enumerate(all_sessions, start=1):
            test_indices = self.session_map[test_session]

            # 获取剩余的发作次数据索引
            remaining_sessions = [s for s in all_sessions if s != test_session]
            remaining_indices = []
            for session in remaining_sessions:
                remaining_indices.extend(self.session_map[session])

            # 创建训练集数据集
            train_dataset = Subset(self, remaining_indices)
            test_dataset = Subset(self, test_indices)

            # 获取剩余数据的正负样本
            remaining_labels = [self.labels[i] for i in remaining_indices]

            # 按照 8:2 比例划分训练集和验证集，保持正负样本的比例一致
            train_indices, val_indices = train_test_split(
                remaining_indices, test_size=0.2, stratify=remaining_labels
            )

            # 创建 DataLoader
            train_dataloader = DataLoader(Subset(self, train_indices), batch_size=batch_size, shuffle=True)
            val_dataloader = DataLoader(Subset(self, val_indices), batch_size=batch_size, shuffle=False)
            test_dataloader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

            # # 统计样本数量信息（可选）
            # train_positive_samples = sum(self.labels[i] == 1 for i in train_indices)
            # train_negative_samples = sum(self.labels[i] == 0 for i in train_indices)
            # val_positive_samples = sum(self.labels[i] == 1 for i in val_indices)
            # val_negative_samples = sum(self.labels[i] == 0 for i in val_indices)
            # test_positive_samples = sum(self.labels[i] == 1 for i in test_indices)
            # test_negative_samples = sum(self.labels[i] == 0 for i in test_indices)

            # # 打印样本数量信息
            # print(f"Test Session: {test_session}")
            # print(f"Train Dataset: {len(train_dataloader.dataset)} samples (Positive: {train_positive_samples}, Negative: {train_negative_samples})")
            # print(f"Validation Dataset: {len(val_dataloader.dataset)} samples (Positive: {val_positive_samples}, Negative: {val_negative_samples})")
            # print(f"Test Dataset: {len(test_dataloader.dataset)} samples (Positive: {test_positive_samples}, Negative: {test_negative_samples})")
            # print("-" * 50)

            yield train_dataloader, val_dataloader, test_dataloader


def test_data_loaders(root_dir, batch_size, seed):
    dataset = EEGDataset_k(root_dir)
    for train_dataloader, val_dataloader, test_dataloader in dataset.hloocv_data_loaders(batch_size, seed):
        pass  # 不需要再进行循环内的输出


# 示例用法
root_dir = r"E:\Data\chbmit\CHB-chans\chb01_22_selected"  # 替换为你的数据集路径
batch_size = 64
seed = 42

test_data_loaders(root_dir, batch_size, seed)
