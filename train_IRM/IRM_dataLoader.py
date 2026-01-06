import numpy as np
import torch
import os
from torch.utils.data import Dataset, DataLoader, Subset
import random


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


class EEGDatasetIRM(Dataset):
    def __init__(self, root_dir):
        self.root_dir = root_dir
        self.classes = ['Normal', 'Seizure']
        self.data = []
        self.labels = []
        self.env_ids = []  # 用于记录环境 ID
        self.patient_map = {}  # 记录每个患者（环境）的数据索引

        # 遍历每个患者
        for patient_index in os.listdir(root_dir):
            patient_dir = os.path.join(root_dir, patient_index)
            if os.path.isdir(patient_dir):  # 确保是文件夹
                patient_indices = []
                for class_index, class_name in enumerate(self.classes):
                    class_dir = os.path.join(patient_dir, class_name)
                    if os.path.isdir(class_dir):
                        for file_name in os.listdir(class_dir):
                            if file_name.endswith('.npy'):
                                file_path = os.path.join(class_dir, file_name)
                                data = np.load(file_path)
                                self.data.append(data)
                                self.labels.append(class_index)
                                self.env_ids.append(patient_index)  # 标记患者（环境）
                                patient_indices.append(len(self.data) - 1)

                self.patient_map[patient_index] = patient_indices  # 存储患者的数据索引

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        data = self.data[idx]
        label = self.labels[idx]
        env_id = self.env_ids[idx]
        if not torch.is_tensor(data):
            data = torch.tensor(data)
        data = data.float()
        return data, label, env_id

    def irm_data_loaders(self, batch_size, seed):
        all_patients = list(self.patient_map.keys())
        setup_seed(seed)

        for patient in all_patients:
            patient_indices = self.patient_map[patient]

            # 获取其余患者数据索引
            remaining_patients = [p for p in all_patients if p != patient]
            remaining_indices = []
            for remaining_patient in remaining_patients:
                remaining_indices.extend(self.patient_map[remaining_patient])

            train_dataset = Subset(self, remaining_indices)
            test_dataset = Subset(self, patient_indices)

            train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
            test_dataloader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

            yield train_dataloader, test_dataloader


# 修改后的测试代码，加载多个患者数据
if __name__ == "__main__":
    root_dir = r"E:\Data\chbmit\CHBall_kfold"
    batch_size = 64
    seed = 42

    dataset = EEGDatasetIRM(root_dir)

    for train_dataloader, test_dataloader in dataset.irm_data_loaders(batch_size, seed):
        for batch in train_dataloader:
            data, labels, env_ids = batch  # 每个 batch 中的数据、标签和环境 ID
            print(f"Data shape: {data.shape}, Labels: {labels}, Environment IDs: {env_ids}")
            break
