import numpy as np
import torch
import os
from torch.utils.data import Dataset, DataLoader, Subset
import random

"""
留一法验证的加载器
"""


def setup_seed(seed):
    """
    设置随机种子 42 3407 114514 23051215 20000411
    """
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = True


class EEGDataset_looc(Dataset):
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

    def loocv_data_loaders(self, batch_size, seed):
        all_sessions = list(self.session_map.keys())
        setup_seed(seed)

        for test_session in all_sessions:
            test_indices = self.session_map[test_session]

            # 获取剩余的发作次数据索引
            remaining_sessions = [s for s in all_sessions if s != test_session]
            remaining_indices = []
            for session in remaining_sessions:
                remaining_indices.extend(self.session_map[session])

            train_dataset = Subset(self, remaining_indices)
            test_dataset = Subset(self, test_indices)

            # 统计正负样本数量
            train_positive_samples = sum(self.labels[i] == 1 for i in remaining_indices)
            train_negative_samples = sum(self.labels[i] == 0 for i in remaining_indices)
            test_positive_samples = sum(self.labels[i] == 1 for i in test_indices)
            test_negative_samples = sum(self.labels[i] == 0 for i in test_indices)

            print(f"Test Session: {test_session}")
            print(
                f"Train Dataset: {len(train_dataset)} samples (Positive: {train_positive_samples}, Negative: {train_negative_samples})")
            print(
                f"Test Dataset: {len(test_dataset)} samples (Positive: {test_positive_samples}, Negative: {test_negative_samples})")

            train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
            test_dataloader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

            print(f"Test Session: {test_session}")
            print(f"Train Dataset: {len(train_dataloader.dataset)} samples")
            print(f"Test Dataset: {len(test_dataloader.dataset)} samples")
            first_train_data, first_train_label = next(iter(train_dataloader))
            print(f"Train batch - Data shape: {first_train_data[0].shape}, Labels: {first_train_label[0]}")
            print("-" * 50)

            yield train_dataloader, test_dataloader


def test_data_loaders(root_dir, batch_size, seed):
    dataset = EEGDataset_looc(root_dir)
    for train_dataloader, test_dataloader in dataset.loocv_data_loaders(batch_size, seed):
        pass  # 不需要再进行循环内的输出


# 测试数据加载器
root_dir = r"E:\Data\siena\SIENA_seizure"
batch_size = 64
seed = 42

test_data_loaders(root_dir, batch_size, seed)

