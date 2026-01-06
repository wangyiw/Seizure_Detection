import numpy as np
import torch
import os
from torch.utils.data import Dataset, DataLoader, Subset
from sklearn.model_selection import train_test_split
import random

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
        self.session_map = {}  # 记录每个会话的索引
        self.file_names = []  # 用于存储文件名

        # 遍历每个会话的文件夹并加载数据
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
                                self.file_names.append(file_name)  # 保存文件名
                                session_indices.append(len(self.data) - 1)

                self.session_map[session_index] = session_indices  # 记录每个会话的数据索引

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

        # 确保按顺序划分测试集（不打乱顺序）
        for fold_num, test_session in enumerate(all_sessions, start=1):
            test_indices = self.session_map[test_session]

            # 获取剩余的会话数据索引
            remaining_sessions = [s for s in all_sessions if s != test_session]
            remaining_indices = []
            for session in remaining_sessions:
                remaining_indices.extend(self.session_map[session])

            # 创建训练集数据集
            train_dataset = Subset(self, remaining_indices)
            test_dataset = Subset(self, test_indices)

            # 获取剩余数据的正负样本
            remaining_labels = [self.labels[i] for i in remaining_indices]

            # 按照 8:2 比例划分训练集和验证集，保持正负样本比例一致
            train_indices, val_indices = train_test_split(
                remaining_indices, test_size=0.2, stratify=remaining_labels
            )

            # 创建 DataLoader
            train_dataloader = DataLoader(Subset(self, train_indices), batch_size=batch_size, shuffle=True)
            val_dataloader = DataLoader(Subset(self, val_indices), batch_size=batch_size, shuffle=False)
            test_dataloader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

            # 获取当前折的测试集的文件夹名称
            test_folders = [test_session] * len(test_indices)  # 将文件夹名与测试数据对应

            yield train_dataloader, val_dataloader, test_dataloader, test_folders

# 示例用法
root_dir = r"E:\Data\chbmit\CHB-Process\10fold"
batch_size = 64
seed = 42

# 创建数据加载器实例
dataset = EEGDataset_k(root_dir)

# 使用自定义的交叉验证数据加载器
for train_dataloader, val_dataloader, test_dataloader, test_folders in dataset.hloocv_data_loaders(batch_size, seed):
    # 在这里可以对每一折进行训练，验证，测试
    print(f"Test Folders for this fold: {test_folders}")
    print(f"Train size: {len(train_dataloader.dataset)}")
    print(f"Validation size: {len(val_dataloader.dataset)}")
    print(f"Test size: {len(test_dataloader.dataset)}")
    print("-" * 50)
