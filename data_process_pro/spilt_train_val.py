import os
import shutil
import random


def merge_and_split_dataset(input_folder, output_folder_split, train_ratio=0.7, val_ratio=0.1, save_combined=False):
    """
    将所有患者的 Seizure 和 Normal 数据合并，然后按比例划分为 train, val, test 文件夹。
    如果 save_combined 为 True，保存合并后的 Seizure 和 Normal 数据文件夹。

    :param input_folder: 受试者数据所在的根文件夹，每个受试者文件夹下有 Seizure 和 Normal 数据
    :param output_folder_split: 用于存放划分后的 train, val, test 数据的根文件夹
    :param train_ratio: 训练集的比例
    :param val_ratio: 验证集的比例
    :param save_combined: 是否保存合并后的 Seizure 和 Normal 文件夹
    """

    # 如果需要保存合并后的文件，则创建合并后的文件夹路径
    if save_combined:
        combined_seizure_folder = os.path.join(output_folder_split, "combined", "Seizure")
        combined_normal_folder = os.path.join(output_folder_split, "combined", "Normal")
        os.makedirs(combined_seizure_folder, exist_ok=True)
        os.makedirs(combined_normal_folder, exist_ok=True)
    else:
        combined_seizure_folder = os.path.join(output_folder_split, "temp", "Seizure")
        combined_normal_folder = os.path.join(output_folder_split, "temp", "Normal")
        os.makedirs(combined_seizure_folder, exist_ok=True)
        os.makedirs(combined_normal_folder, exist_ok=True)

    # 遍历每个患者的文件夹，将 Seizure 和 Normal 数据合并到全局文件夹中
    for patient_folder in os.listdir(input_folder):
        patient_path = os.path.join(input_folder, patient_folder)
        if not os.path.isdir(patient_path):
            continue

        for label in ["Seizure", "Normal"]:
            label_folder = os.path.join(patient_path, label)
            if os.path.exists(label_folder):
                for file in os.listdir(label_folder):
                    src_file = os.path.join(label_folder, file)
                    # 直接保存文件名而不添加患者名称前缀
                    dst_file = os.path.join(combined_seizure_folder if label == "Seizure" else combined_normal_folder,
                                            file)
                    shutil.copy(src_file, dst_file)
                    print(f"Copied {src_file} to {dst_file}")

    # 对合并的 Seizure 和 Normal 数据进行划分
    split_combined_data(combined_seizure_folder, os.path.join(output_folder_split, "train", "Seizure"),
                        os.path.join(output_folder_split, "val", "Seizure"),
                        os.path.join(output_folder_split, "test", "Seizure"), train_ratio, val_ratio)

    split_combined_data(combined_normal_folder, os.path.join(output_folder_split, "train", "Normal"),
                        os.path.join(output_folder_split, "val", "Normal"),
                        os.path.join(output_folder_split, "test", "Normal"), train_ratio, val_ratio)

    # 如果不保存合并的文件，删除临时合并的文件夹
    if not save_combined:
        shutil.rmtree(os.path.join(output_folder_split, "temp"))
        print("Temporary combined data removed.")


def split_combined_data(input_folder, train_folder, val_folder, test_folder, train_ratio=0.7, val_ratio=0.1):
    """
    将数据按比例划分为 train, val, test 文件夹。

    :param input_folder: 数据所在文件夹（Seizure 或 Normal）
    :param train_folder: 训练集目标文件夹
    :param val_folder: 验证集目标文件夹
    :param test_folder: 测试集目标文件夹
    :param train_ratio: 训练集比例
    :param val_ratio: 验证集比例
    """

    # 创建目标文件夹
    os.makedirs(train_folder, exist_ok=True)
    os.makedirs(val_folder, exist_ok=True)
    os.makedirs(test_folder, exist_ok=True)

    # 获取所有文件列表并打乱顺序
    files = sorted(os.listdir(input_folder))
    random.shuffle(files)

    # 计算训练集、验证集和测试集的数量
    num_files = len(files)
    num_train_files = int(num_files * train_ratio)
    num_val_files = int(num_files * val_ratio)
    num_test_files = num_files - num_train_files - num_val_files

    # 将文件复制到训练集、验证集和测试集中
    for i, file in enumerate(files):
        src_file = os.path.join(input_folder, file)
        if i < num_train_files:
            dst_file = os.path.join(train_folder, file)
        elif i < num_train_files + num_val_files:
            dst_file = os.path.join(val_folder, file)
        else:
            dst_file = os.path.join(test_folder, file)

        shutil.copy(src_file, dst_file)
        print(f"Copied {src_file} to {dst_file}")


if __name__ == '__main__':
    # 输入文件夹是受试者的根文件夹，每个患者文件夹下有 Seizure 和 Normal 数据
    input_folder = r"E:\Data\chbmit\chb_exp\groups_13"

    # 输出文件夹是用于存放划分后的 train, val, test 数据的文件夹
    output_folder_split = r"E:\Data\chbmit\chb_exp\exp_5fold_13\userspilt1"

    # 执行合并并划分数据集，设置是否保存合并的文件夹
    merge_and_split_dataset(input_folder, output_folder_split, train_ratio=0.8, val_ratio=0.2, save_combined=False)

    print("Data merging and splitting complete.")

