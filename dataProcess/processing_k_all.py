import os
import numpy as np
import pandas as pd
from mne.io import read_raw_edf
import argparse

"""
整合版本，命令行处理全部文件和单个受试文件，使用受试者/发作次划分
"""


# 处理全部文件
def process_edf_allfiles(path_time, file_dir, path_save, channels, window_size, stride, clean_data=True,
                         target_shape=(22, 1024)):
    # 选择共有的通道
    ch = channels

    # 读取患者发作起止时间表
    time = pd.read_csv(path_time, names=['File', 'Start', 'End'])

    # 滑动窗口采样
    def segment_data(data, window_size, stride):
        num_samples = data.shape[1]
        windows = []
        for i in range(0, num_samples - window_size + 1, stride):
            window = data[:, i:i + window_size]
            windows.append(window)
        return windows

    # 处理EDF文件并进行滑动窗口切片
    def process_edf_file(file_path, save_path, label, start, end):
        raw = read_raw_edf(file_path, preload=True, verbose=False)
        raw.pick_channels(ch, ordered=False)
        # raw.filter(1, 50., method='iir')
        iir_params = dict(order=4, ftype='butter')
        raw.filter(0.1, 50., method='iir', iir_params=iir_params)

        data = raw.get_data(start=start, stop=end)
        windows = segment_data(data, window_size, stride)

        labels = []
        for i, window_data in enumerate(windows):
            output_file = os.path.join(save_path, f"{os.path.splitext(os.path.basename(file_path))[0]}_window_{i}.npy")
            np.save(output_file, window_data * 1e6)
            print(f"Saved {output_file}")
            labels.append(label)
        return labels

    # 遍历文件目录并处理每个EDF文件
    all_labels = []
    for folder in os.listdir(file_dir):
        folder_path = os.path.join(file_dir, folder)
        if not os.path.isdir(folder_path):
            continue

        # 创建受试者文件夹
        subject_save_path = os.path.join(path_save, folder)
        seizure_path = os.path.join(subject_save_path, "Seizure")
        non_seizure_path = os.path.join(subject_save_path, "Normal")
        os.makedirs(seizure_path, exist_ok=True)
        os.makedirs(non_seizure_path, exist_ok=True)

        files = sorted(os.listdir(folder_path))
        for file in files:
            f_str, ext = os.path.splitext(file)
            if ext == '.edf':
                file_path = os.path.join(folder_path, file)
                if f_str in time['File'].values:
                    raw = read_raw_edf(file_path, preload=True, verbose=False)
                    sfreq = raw.info['sfreq']
                    start = int(float(time.loc[time['File'] == f_str, 'Start'].iloc[0]) * sfreq)
                    end = int(float(time.loc[time['File'] == f_str, 'End'].iloc[0]) * sfreq)

                    # 处理发作数据
                    seizure_labels = process_edf_file(file_path, seizure_path, label=1, start=start, end=end)
                    all_labels.extend(seizure_labels)

                    # 提取发作时间片段长度
                    seizure_length = end - start

                    # 提取发作开始时间之前的相同时间片段作为Normal样本并保存到Normal文件夹
                    normal_start = max(start - seizure_length, 0)
                    normal_labels = process_edf_file(file_path, non_seizure_path, label=0, start=normal_start,
                                                     end=start)
                    all_labels.extend(normal_labels)
                else:
                    print(f"Skipping {file} as it is not listed in the seizure time table.")
            else:
                print(f"Skipping {file} as it is not an EDF file.")

    if clean_data:
        clean_dataset(path_save, target_shape)


# 处理单个患者的文件,按发作次数划分
def process_edf_kfiles(path_time, file_dir, path_save, channels, window_size, stride, clean_data=True,
                       target_shape=(22, 1024)):
    # 选择共有的通道
    ch = channels

    # 读取患者发作起止时间表
    time = pd.read_csv(path_time, names=['File', 'Start', 'End'])

    # 创建保存目录
    os.makedirs(path_save, exist_ok=True)

    # 滑动窗口采样
    def segment_data(data, window_size, stride):
        num_samples = data.shape[1]
        windows = []
        for i in range(0, num_samples - window_size + 1, stride):
            window = data[:, i:i + window_size]
            windows.append(window)
        return windows

    # 处理EDF文件并进行滑动窗口切片
    def process_edf_file(file_path, save_path, label, start, end, episode_id, is_seizure=True):
        raw = read_raw_edf(file_path, preload=True, verbose=False)
        raw.pick_channels(ch, ordered=False)
        raw.filter(1, 50., method='iir')

        data = raw.get_data(start=start, stop=end)
        windows = segment_data(data, window_size, stride)

        # 创建每个发作片段的子文件夹
        episode_folder = os.path.join(save_path, f"{os.path.splitext(os.path.basename(file_path))[0]}_{episode_id}")
        # episode_folder = os.path.join(save_path, f"{episode_id}")
        os.makedirs(episode_folder, exist_ok=True)

        # 创建发作和非发作数据的子文件夹
        seizure_folder = os.path.join(episode_folder, "Seizure")
        normal_folder = os.path.join(episode_folder, "Normal")
        os.makedirs(seizure_folder, exist_ok=True)
        os.makedirs(normal_folder, exist_ok=True)

        # save_path = []
        # labels = []
        # 保存每个数据窗口
        for i, window_data in enumerate(windows):
            output_file = os.path.join(seizure_folder if is_seizure else normal_folder, f"window_{i}.npy")
            # 根据 is_seizure 标志来决定将数据保存到 Seizure 还是 Normal 文件夹
            np.save(output_file, window_data * 1e6)
            print(f"Saved {output_file}")
        #     save_path.append(output_file)
        #     labels.append(label)
        # return save_path, labels

    # 遍历文件目录并处理每个EDF文件
    episode_id = 1
    # 为每个发作片段生成唯一的子文件夹名称。每个发作片段和其对应的未发作片段都存在于这个唯一的子文件夹
    for folder in os.listdir(file_dir):
        folder_path = os.path.join(file_dir, folder)
        if not os.path.isdir(folder_path):
            continue

        files = sorted(os.listdir(folder_path))
        for file in files:
            f_str, ext = os.path.splitext(file)
            if ext == '.edf':
                file_path = os.path.join(folder_path, file)
                if f_str in time['File'].values:
                    raw = read_raw_edf(file_path, preload=True, verbose=False)
                    sfreq = raw.info['sfreq']
                    start = int(float(time.loc[time['File'] == f_str, 'Start'].iloc[0]) * sfreq)
                    end = int(float(time.loc[time['File'] == f_str, 'End'].iloc[0]) * sfreq)

                    # 处理发作数据
                    process_edf_file(file_path, path_save, label=1, start=start, end=end,
                                     episode_id=episode_id, is_seizure=True)

                    # 提取发作时间片段长度
                    seizure_length = end - start

                    # 提取发作开始时间之前的相同时间片段作为Normal样本并保存到Normal文件夹
                    normal_start = max(start - seizure_length, 0)
                    process_edf_file(file_path, path_save, label=0, start=normal_start, end=start,
                                     episode_id=episode_id, is_seizure=False)

                    # 增加发作片段ID
                    episode_id += 1
                else:
                    print(f"Skipping {file} as it is not listed in the seizure time table.")
            else:
                print(f"Skipping {file} as it is not an EDF file.")

    if clean_data:
        clean_dataset(path_save, target_shape)


def clean_dataset(root_dataset_folder, target_shape):
    def process_folder(folder_path):
        """
        递归处理文件夹及其子文件夹中的.npy文件
        """
        for item in os.listdir(folder_path):
            item_path = os.path.join(folder_path, item)
            if os.path.isdir(item_path):  # 如果是文件夹
                process_folder(item_path)  # 递归处理子文件夹
            elif item_path.endswith('.npy'):  # 如果是.npy文件
                data = np.load(item_path)
                if data.shape != target_shape:
                    # 删除维度不符合要求的数据
                    print(f"删除的数据：{item_path}")
                    os.remove(item_path)

    # 调用递归函数处理根数据集文件夹
    process_folder(root_dataset_folder)


def main(args):
    if args.method == 'allfiles':
        process_edf_allfiles(
            path_time=args.path_time,
            file_dir=args.file_dir,
            path_save=args.path_save,
            channels=args.channels,
            window_size=args.window_size,
            stride=args.stride,
            clean_data=args.clean_data,
            target_shape=args.target_shape
        )
        print("Data processing complete.")
        print(f"Data saved in: {args.path_save}")

    elif args.method == 'kfiles':
        process_edf_kfiles(
            path_time=args.path_time,
            file_dir=args.file_dir,
            path_save=args.path_save,
            channels=args.channels,
            window_size=args.window_size,
            stride=args.stride,
            clean_data=args.clean_data,
            target_shape=args.target_shape
        )
        print("Data processing complete.")
        print(f"K-FOLD data saved in: {args.path_save}")

    else:
        print("Invalid method selected. Choose either 'allfiles' or 'kfiles'.")


if __name__ == '__main__':
    # 命令行参数
    parser = argparse.ArgumentParser(description="Choose the data processing method")
    parser.add_argument('--method', type=str, default='allfiles', choices=['allfiles', 'kfiles'],
                        help="Choose the processing method: 'allfiles' or 'kfiles'")
    parser.add_argument('--path_time', type=str, default="E:/Data/chbmit/chb_seizure_delete12-16.csv",
                        help="Path to the seizure time table CSV file")
    parser.add_argument('--file_dir', type=str, default="E:/Data/chbmit/CHB-MIT",
                        help="Directory containing the EDF files")
    parser.add_argument('--path_save', type=str, default=r"E:\Data\chbmit\CHB-Process\CHBall_kfold",
                        help="Directory to save the processed data")
    parser.add_argument('--channels', nargs='+', default=['FP1-F7', 'F7-T7', 'T7-P7', 'P7-O1', 'FP1-F3', 'F3-C3',
                                                          'C3-P3', 'P3-O1', 'FZ-CZ', 'CZ-PZ', 'FP2-F4', 'F4-C4',
                                                          'C4-P4', 'P4-O2', 'FP2-F8', 'F8-T8', 'T8-P8-0', 'P8-O2'],
                        help="List of EEG channels to select")
    parser.add_argument('--window_size', type=int, default=4 * 256, help="Size of the sliding window in samples")
    parser.add_argument('--stride', type=int, default=int(4 * 256 * 1), help="Stride for the sliding window")
    parser.add_argument('--clean_data', type=bool, default=True, help="Whether to clean the dataset")
    parser.add_argument('--target_shape', type=tuple, default=(18, 1024), help="Target shape for the cleaned data")

    args = parser.parse_args()
    main(args)
