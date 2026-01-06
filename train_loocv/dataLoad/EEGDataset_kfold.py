import numpy as np
import torch
import os
from torch.utils.data import Dataset, DataLoader, Subset
from sklearn.model_selection import KFold, StratifiedKFold
import random

"""
K折交叉验证的加载器，加载的文件夹格式是xx/normal(seizure) ，训练和测试，设置需要的训练折数量，用于单患者检测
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


class EEGDataset_k(Dataset):
    def __init__(self, root_dir):
        self.root_dir = root_dir
        self.classes = ['Normal', 'Seizure']
        self.data = []
        self.labels = []

        # 使用 os.walk 遍历
        for path, names, filenames in os.walk(root_dir):
            # 检查是否包含 Normal 和 Seizure 子文件夹
            if 'Normal' in names and 'Seizure' in names:
                # 遍历 Normal 和 Seizure 文件夹中的 .npy 文件
                for class_index, class_name in enumerate(self.classes):
                    class_dir = os.path.join(path, class_name)
                    for file_name in os.listdir(class_dir):
                        if file_name.endswith('.npy'):
                            file_path = os.path.join(class_dir, file_name)
                            data = np.load(file_path)
                            self.data.append(data)
                            self.labels.append(class_index)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        data = self.data[idx]
        label = self.labels[idx]
        if not torch.is_tensor(data):
            data = torch.tensor(data)
        data = data.float()
        return data, label

    def custom_data_loaders(self, batch_size, num_folds, seed):
        setup_seed(seed)
        indices = np.arange(len(self.data))

        # 使用KFold进行数据划分
        skf = StratifiedKFold(n_splits=num_folds, shuffle=True, random_state=seed)
        for fold_num, (train_indices, val_indices) in enumerate(skf.split(indices, self.labels), start=1):
            train_dataset = Subset(self, train_indices)
            val_dataset = Subset(self, val_indices)

            train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
            val_dataloader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
            #
            # # 打印样本统计信息
            # train_positive_samples = sum(self.labels[i] == 1 for i in train_indices)
            # train_negative_samples = sum(self.labels[i] == 0 for i in train_indices)
            # val_positive_samples = sum(self.labels[i] == 1 for i in val_indices)
            # val_negative_samples = sum(self.labels[i] == 0 for i in val_indices)
            #
            # print(f"Fold {fold_num}/{num_folds}")
            # print(f"Train Dataset: {len(train_dataset)} samples (Positive: {train_positive_samples}, Negative: {train_negative_samples})")
            # print(f"Val Dataset: {len(val_dataset)} samples (Positive: {val_positive_samples}, Negative: {val_negative_samples})")
            # print("-" * 50)

            yield train_dataloader, val_dataloader
#
#
# def test_data_loaders(root_dir, batch_size, num_folds, seed):
#     dataset = EEGDataset_k(root_dir)
#     for train_dataloader, val_dataloader in dataset.custom_data_loaders(batch_size, num_folds, seed):
#         pass  # 不需要再进行循环内的输出


# # 测试数据加载器
# root_dir = r"E:\Data\chbmit\CHB-chans\chb01_22_selected"
# batch_size = 64
# num_folds = 5
# seed = 42
#
# test_data_loaders(root_dir, batch_size, num_folds, seed)
