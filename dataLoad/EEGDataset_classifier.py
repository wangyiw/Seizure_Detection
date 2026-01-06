import random

import numpy as np
import torch
import os
from torch.utils.data import Dataset, DataLoader


class EEGDatasetClassifier(Dataset):
    def __init__(self, root_dir):
        self.root_dir = root_dir
        # self.classes = ['BCKG', 'CFSZ', 'CTSZ', 'GNSZ']  # 这里可以根据实际情况修改
        self.classes = ['bckg','seizure']
        self.data = []
        self.labels = []

        for class_index, class_name in enumerate(self.classes):
            class_dir = os.path.join(root_dir, class_name)
            print(f"Loading class directory: {class_dir}")
            if os.path.isdir(class_dir):  # 确保是文件夹
                for file_name in os.listdir(class_dir):
                    if file_name.endswith('.npy'):
                        file_path = os.path.join(class_dir, file_name)
                        data = np.load(file_path)  # 加载数据
                        self.data.append((data, class_index))
                        print(f"Loaded file: {file_path}, shape: {data.shape}")  # Debug info
                        # if mix_sample:
                        #     for sample in data:  # sample 形状为 (22, 1000)
                        #         self.data.append(sample)  # 添加每个切片
                        #         self.labels.append(class_index)  # 添加对应的标签
                        # else:
                        #     self.labels.append(class_index)  # 单个样本存储直接添加label
                        #     # 遍历数据的每个切片，添加到 data 和 labels 列表
        print(f"Total samples loaded: {len(self.data)}")  # Check total samples

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        data = self.data[idx]
        label = self.labels[idx]
        if not torch.is_tensor(data):
            data = torch.tensor(data)
        data = data.float()  # 确保数据为 float 类型
        return data, label


def classifier_data_loaders(root_dir, batch_size):
    train_dir = os.path.join(root_dir, 'train')
    val_dir = os.path.join(root_dir, 'val')
    test_dir = os.path.join(root_dir, 'test')

    train_dataset = EEGDatasetClassifier(train_dir)
    val_dataset = EEGDatasetClassifier(val_dir)
    test_dataset = EEGDatasetClassifier(test_dir)

    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_dataloader = DataLoader(val_dataset, batch_size=batch_size, shuffle=True)
    test_dataloader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_dataloader, val_dataloader, test_dataloader, test_dataset


def main(data_dir, batch_size):
    # Load data loaders
    train_loader, val_loader, test_loader, test_dataset = classifier_data_loaders(data_dir, batch_size)

    # Check sample counts
    print(f"Training samples: {len(train_loader.dataset)}")
    print(f"Validation samples: {len(val_loader.dataset)}")
    print(f"Test samples: {len(test_loader.dataset)}")

    # Check unique labels in the datasets
    train_labels = set(train_loader.dataset.labels)
    val_labels = set(val_loader.dataset.labels)
    test_labels = set(test_loader.dataset.labels)

    print(f"Unique labels in training set: {train_labels}")
    print(f"Unique labels in validation set: {val_labels}")
    print(f"Unique labels in test set: {test_labels}")

    # Randomly select 10 samples from the training dataset
    sample_indices = random.sample(range(len(train_loader.dataset)), 10)
    for idx in sample_indices:
        sample_data, sample_label = train_loader.dataset[idx]
        # Convert label index to class name
        label_name = train_loader.dataset.classes[sample_label]
        print(f"Sample data shape: {sample_data.shape}, Sample name: {label_name},sample_label: {sample_label}")


if __name__ == "__main__":
    data_directory = r"E:\Data\TUSZ\TUSZ_test_all"  # Replace with your actual data directory
    batch_size = 64  # Set your desired batch size
    main(data_directory, batch_size)
