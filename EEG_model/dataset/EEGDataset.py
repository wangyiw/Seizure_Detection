import numpy as np
import torch

import os
from torch.utils.data import Dataset, DataLoader
class EEGDataset(Dataset):
    def __init__(self, root_dir, sequence_length=1024):
        self.root_dir = root_dir
        self.sequence_length = sequence_length
        self.classes = ['Normal', 'Seizure']
        self.data = []
        for class_index, class_name in enumerate(self.classes):
            class_dir = os.path.join(root_dir, class_name)
            if os.path.isdir(class_dir):  # 确保是文件夹
                for file_name in os.listdir(class_dir):
                    if file_name.endswith('.npy'):
                        file_path = os.path.join(class_dir, file_name)
                        data = np.load(file_path)
                        # data = np.expand_dims(data, axis=0)
                        self.data.append((data, class_index))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        data, label = self.data[idx]
        if not torch.is_tensor(data):
            data = torch.tensor(data)
        data = data.float()
        return data, label


batch_size = 32


def custom_data_loaders(root_dir, batch_size):
    train_dir = os.path.join(root_dir, 'train')
    val_dir = os.path.join(root_dir, 'val')
    test_dir = os.path.join(root_dir, 'test')

    train_dataset = EEGDataset(train_dir)
    val_dataset = EEGDataset(val_dir)
    test_dataset = EEGDataset(test_dir)

    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_dataloader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_dataloader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_dataloader, val_dataloader, test_dataloader, test_dataset



