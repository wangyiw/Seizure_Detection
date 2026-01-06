import os
import random


def remove_random_normal_segments(root_folder, num_to_remove):
    """
    递归遍历 root_folder，查找名为 Normal 的文件夹，并从中随机删除指定数量的片段。

    参数:
    - root_folder: 根文件夹路径，会递归搜索其中的 Normal 文件夹
    - num_to_remove: 每个 Normal 文件夹要删除的文件数量
    """
    # 遍历所有子文件夹，查找名为 Normal 的文件夹
    for dirpath, dirnames, filenames in os.walk(root_folder):
        # 如果当前文件夹名为 Normal
        if os.path.basename(dirpath) == "Normal":
            # 获取 Normal 文件夹中所有的 .npy 文件
            normal_files = [file for file in filenames if file.endswith('.npy')]

            # 如果 Normal 文件夹中没有足够的文件可供删除，输出警告信息并跳过
            if len(normal_files) < num_to_remove:
                print(f"Warning: 文件夹 {dirpath} 中只有 {len(normal_files)} 个片段，无法删除 {num_to_remove} 个片段")
                continue

            # 随机选择要删除的文件
            files_to_remove = random.sample(normal_files, num_to_remove)

            # 删除文件
            for file in files_to_remove:
                file_path = os.path.join(dirpath, file)
                os.remove(file_path)
                print(f"Deleted: {file_path}")


# 示例调用
root_folder_path = r"E:\Data\chbmit\CHB-Process\5_fold_val\chb_userspilt4_n\Seizure"  # 根文件夹路径，可能包含多个子文件夹
num_files_to_remove = 542  # 要删除的片段数量

remove_random_normal_segments(root_folder_path, num_files_to_remove)
