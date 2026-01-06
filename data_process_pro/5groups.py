# 分层k折
import os
import shutil
import math
from pathlib import Path

# 设置原始数据路径和目标数据路径
source_dir = r"E:\Data\chbmit\mixed_13"  # 原始数据文件夹路径，包含Normal和Seizure子文件夹
target_base_dir = r"E:\Data\chbmit\chb_exp\groups_13"  # 目标文件夹的父路径

# 设置分块数目
num_splits = 5

# 创建目标文件夹及子文件夹
for i in range(num_splits):
    split_dir = os.path.join(target_base_dir, f"split_{i+1}")
    os.makedirs(os.path.join(split_dir, "Normal"), exist_ok=True)
    os.makedirs(os.path.join(split_dir, "Seizure"), exist_ok=True)

# 定义一个函数用于将文件平均分配到多个文件夹中
def distribute_files(class_folder, class_name):
    files = sorted(os.listdir(class_folder))
    num_files = len(files)
    files_per_split = math.ceil(num_files / num_splits)  # 每个文件夹的文件数

    for i in range(num_splits):
        split_dir = os.path.join(target_base_dir, f"split_{i+1}", class_name)
        split_files = files[i * files_per_split:(i + 1) * files_per_split]

        for file in split_files:
            source_file = os.path.join(class_folder, file)
            target_file = os.path.join(split_dir, file)
            shutil.copy(source_file, target_file)

# 将Normal和Seizure文件夹的文件平均分到5个文件夹中
distribute_files(os.path.join(source_dir, "Normal"), "Normal")
distribute_files(os.path.join(source_dir, "Seizure"), "Seizure")

print("文件已成功分成5份，并分配到目标文件夹中。")
