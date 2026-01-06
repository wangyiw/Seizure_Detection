# 划分文件夹（train val test)
import os
import shutil
import random

def split_dataset(input_folder, output_folder, train_ratio=0.7, val_ratio=0.1, seed=None):
    """
    按照给定比例将文件划分为训练集、验证集和测试集。

    参数：
    - input_folder: 输入文件夹路径
    - output_folder: 输出文件夹路径，分为 train/val/test
    - train_ratio: 训练集比例
    - val_ratio: 验证集比例
    - seed: 随机种子，确保划分的一致性
    """
    # 设置随机种子，确保可复现性
    if seed is not None:
        random.seed(seed)

    # 创建训练集、验证集和测试集文件夹
    train_folder = os.path.join(output_folder, "train")
    val_folder = os.path.join(output_folder, "val")
    test_folder = os.path.join(output_folder, "test")
    os.makedirs(train_folder, exist_ok=True)
    os.makedirs(val_folder, exist_ok=True)
    os.makedirs(test_folder, exist_ok=True)

    # 遍历输入文件夹下的子文件夹
    for subfolder in os.listdir(input_folder):
        subfolder_path = os.path.join(input_folder, subfolder)
        if os.path.isdir(subfolder_path):
            # 创建训练集、验证集和测试集中的子文件夹
            train_subfolder = os.path.join(train_folder, subfolder)
            val_subfolder = os.path.join(val_folder, subfolder)
            test_subfolder = os.path.join(test_folder, subfolder)
            os.makedirs(train_subfolder, exist_ok=True)
            os.makedirs(val_subfolder, exist_ok=True)
            os.makedirs(test_subfolder, exist_ok=True)

            # 获取子文件夹中的所有文件列表
            files = sorted([file for file in os.listdir(subfolder_path) if os.path.isfile(os.path.join(subfolder_path, file))])

            # 随机打乱文件顺序
            random.shuffle(files)

            # 计算用于训练集、验证集和测试集的文件数量
            num_files = len(files)
            num_train_files = int(num_files * train_ratio)
            num_val_files = int(num_files * val_ratio)
            num_test_files = num_files - num_train_files - num_val_files  # 确保总数正确

            # 划分文件
            train_files = files[:num_train_files]
            val_files = files[num_train_files:num_train_files + num_val_files]
            test_files = files[num_train_files + num_val_files:]

            # 复制文件到训练集
            for file in train_files:
                src_path = os.path.join(subfolder_path, file)
                dst_path = os.path.join(train_subfolder, file)
                shutil.copy(src_path, dst_path)
                print(f"Copied {src_path} to {dst_path}")

            # 复制文件到验证集
            for file in val_files:
                src_path = os.path.join(subfolder_path, file)
                dst_path = os.path.join(val_subfolder, file)
                shutil.copy(src_path, dst_path)
                print(f"Copied {src_path} to {dst_path}")

            # 复制文件到测试集
            for file in test_files:
                src_path = os.path.join(subfolder_path, file)
                dst_path = os.path.join(test_subfolder, file)
                shutil.copy(src_path, dst_path)
                print(f"Copied {src_path} to {dst_path}")

            # 检查是否测试集为空，如果为空则删除测试集文件夹
            if len(os.listdir(test_subfolder)) == 0:
                shutil.rmtree(test_subfolder)
                print(f"Deleted empty test folder: {test_subfolder}")


if __name__ == '__main__':
    input_folder = r"E:\Data\chbmit\chb13"
    output_folder = r"E:\Data\chbmit\chb13\chb13s"
    split_dataset(input_folder, output_folder, train_ratio=0.6, val_ratio=0.2, seed=None)
