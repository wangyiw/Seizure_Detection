import numpy as np
import torch
import os
from torch.utils.data import Dataset, DataLoader, Subset, random_split
import random

"""
留一法，训练集的后百分之20作为验证集 train:val = 8:2 test
"""


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = True


class EEGDataset_hlooc(Dataset):
    def __init__(self, root_dir):
        self.root_dir = root_dir
        self.classes = ['Normal', 'Seizure']
        self.data = []
        self.labels = []
        self.session_map = {}

        for session_index in os.listdir(root_dir):
            session_dir = os.path.join(root_dir, session_index)
            if os.path.isdir(session_dir):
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

    def hloocv_data_loaders(self, batch_size, seed):
        all_sessions = list(self.session_map.keys())
        setup_seed(seed)

        for test_session in all_sessions:
            test_indices = self.session_map[test_session]

            remaining_sessions = [s for s in all_sessions if s != test_session]
            remaining_indices = []
            for session in remaining_sessions:
                remaining_indices.extend(self.session_map[session])

            train_dataset = Subset(self, remaining_indices)
            test_dataset = Subset(self, test_indices)

            # 将训练集的后20%作为验证集
            train_size = int(0.8 * len(train_dataset))
            val_size = len(train_dataset) - train_size
            train_subset, val_subset = random_split(train_dataset, [train_size, val_size])

            train_dataloader = DataLoader(train_subset, batch_size=batch_size, shuffle=True)
            val_dataloader = DataLoader(val_subset, batch_size=batch_size, shuffle=False)
            test_dataloader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

            train_positive_samples = sum(self.labels[i] == 1 for i in remaining_indices[:train_size])
            train_negative_samples = sum(self.labels[i] == 0 for i in remaining_indices[:train_size])
            val_positive_samples = sum(self.labels[i] == 1 for i in remaining_indices[train_size:])
            val_negative_samples = sum(self.labels[i] == 0 for i in remaining_indices[train_size:])
            test_positive_samples = sum(self.labels[i] == 1 for i in test_indices)
            test_negative_samples = sum(self.labels[i] == 0 for i in test_indices)
            # 打印样本数量信息（可选）
            print(f"Test Session: {test_session}")
            print(
                f"Train Dataset: {len(train_dataloader)} samples (Positive: {train_positive_samples}, Negative: {train_negative_samples})")
            print(
                f"Validation Dataset: {len(val_dataloader)} samples (Positive: {val_positive_samples}, Negative: {val_negative_samples})")
            print(
                f"Test Dataset: {len(test_dataset)} samples (Positive: {test_positive_samples}, Negative: {test_negative_samples})")
            print(f"Test Session: {test_session}")
            print(f"Train Dataset: {len(train_dataloader.dataset)} samples")
            print(f"Val Dataset: {len(val_dataloader.dataset)} samples")
            print(f"Test Dataset: {len(test_dataloader.dataset)} samples")
            first_train_data, first_train_label = next(iter(train_dataloader))
            print(f"Train batch - Data shape: {first_train_data[0].shape}, Labels: {first_train_label[0]}")
            print("-" * 50)

            yield train_dataloader, val_dataloader, test_dataloader

def test_data_loaders(root_dir, batch_size, num_folds, seed):
    dataset = EEGDataset_hlooc(root_dir)
    for train_dataloader, val_dataloader, test_dataloader in dataset.hloocv_data_loaders(batch_size, seed):
        pass  # 不需要再进行循环内的输出


# 测试数据加载器
root_dir = r"E:\Data\chbmit\CHB-Process\mixed"
batch_size = 64
num_folds = 5
seed = 42

test_data_loaders(root_dir, batch_size, num_folds, seed)
