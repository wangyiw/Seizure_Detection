# import os
# import numpy as np
# import matplotlib.pyplot as plt
# import random
#
# """
#  随机选择一组样本绘制波形对比
# """
#
#
# def load_sample(file_path):
#     data = np.load(file_path)
#     return data
#
#
# def find_corresponding_normal_file(seizure_file, normal_folder):
#     seizure_filename = os.path.basename(seizure_file)
#     for file in os.listdir(normal_folder):
#         if file.endswith('.npy') and file == seizure_filename:
#             return os.path.join(normal_folder, file)
#     return None
#
#
# def plot_comparison(data1, data2, file1, file2):
#     num_channels = data1.shape[1]  # 假设两个样本的通道数相同
#     num_plots = min(num_channels, 18)  # 确保不超过22个子图
#     plt.figure(figsize=(18, 10))
#     for i in range(num_plots):
#         plt.subplot(5, 5, i + 1)
#         plt.plot(data1[:, i], label='Seizure Sample')
#         plt.plot(data2[:, i], label='Normal Sample')
#         plt.title(f'Channel {i + 1}')
#         plt.xlabel('Time')
#         plt.ylabel('Amplitude')
#         plt.legend()
#     plt.suptitle(f'Selected Files: {file1} (Seizure) vs {file2} (Normal)', fontsize=14)
#     plt.tight_layout()
#     plt.show()
#
#
# # 文件夹路径
# data_folder = r"E:\Data\chbmit\CHB-new\chb01_22s\train"  # 根文件夹路径
#
# # 随机选择一个发作样本文件
# seizure_folder = os.path.join(data_folder, "Seizure")  # 发作样本文件夹路径
# normal_folder = os.path.join(data_folder, "Normal")  # 未发作样本文件夹路径
#
# # 获取所有发作样本文件和未发作样本文件
# seizure_files = [os.path.join(seizure_folder, file) for file in os.listdir(seizure_folder) if file.endswith('.npy')]
# normal_files = [os.path.join(normal_folder, file) for file in os.listdir(normal_folder) if file.endswith('.npy')]
#
# # 随机选择一个发作样本文件和一个相应的未发作样本文件
# seizure_file = random.choice(seizure_files)
# seizure_filename = os.path.basename(seizure_file)
# normal_file = os.path.join(normal_folder, seizure_filename)
#
# if not os.path.exists(normal_file):
#     print(f"No corresponding normal sample found for {seizure_file}")
# else:
#     # 加载样本数据
#     seizure_sample = load_sample(seizure_file)
#     normal_sample = load_sample(normal_file)
#
#     # 绘制信号波形进行对比
#     plot_comparison(seizure_sample, normal_sample, seizure_filename, os.path.basename(normal_file))
import os
import numpy as np
import matplotlib.pyplot as plt
import random

"""
 随机选择一组样本绘制波形对比
"""


def load_sample(file_path):
    data = np.load(file_path)
    return data


def plot_comparison(data1, data2, file1, file2):
    num_channels = data1.shape[1]  # 假设两个样本的通道数相同
    num_plots = min(num_channels,29 )  # 确保不超过18个子图
    plt.figure(figsize=(18, 10))
    for i in range(num_plots):
        plt.subplot(6, 5, i + 1)
        plt.plot(data1[:, i], label='Seizure Sample')
        plt.plot(data2[:, i], label='Normal Sample')
        plt.title(f'Channel {i + 1}')
        plt.xlabel('Time')
        plt.ylabel('Amplitude')
        plt.legend()
    plt.suptitle(f'Selected Files: {file1} (Seizure) vs {file2} (Normal)', fontsize=14)
    plt.tight_layout()
    plt.show()


# 文件夹路径
data_folder = r"E:\Data\siena\SIENA_seizure\PN09"  # 根文件夹路径

# 发作和未发作样本文件夹路径
seizure_folder = os.path.join(data_folder, "Seizure")  # 发作样本文件夹路径
normal_folder = os.path.join(data_folder, "Normal")  # 未发作样本文件夹路径

# 获取所有发作样本文件和未发作样本文件
seizure_files = [os.path.join(seizure_folder, file) for file in os.listdir(seizure_folder) if file.endswith('.npy')]
normal_files = [os.path.join(normal_folder, file) for file in os.listdir(normal_folder) if file.endswith('.npy')]

# 随机选择一个发作样本文件和一个未发作样本文件
seizure_file = random.choice(seizure_files)
normal_file = random.choice(normal_files)

# 加载样本数据
seizure_sample = load_sample(seizure_file)
normal_sample = load_sample(normal_file)

# 绘制信号波形进行对比
plot_comparison(seizure_sample, normal_sample, os.path.basename(seizure_file), os.path.basename(normal_file))
