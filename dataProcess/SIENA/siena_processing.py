import os
import numpy as np
import pandas as pd
from mne.io import read_raw_edf

"""
注意通道名称大小写的问题,处理发作前相同的时间段
"""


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
        raw.filter(1, 50., method='iir')

        # 重采样到256Hz
        raw.resample(256, npad="auto")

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


if __name__ == '__main__':
    # root_path
    path_save = r"E:\Data\siena\SIENA_seizure\siena_all_seizures"

    # CHBMIT data preprocess
    process_edf_allfiles(
        path_time=r"E:\Data\siena\siena_all_seizures.csv",
        file_dir=r"E:\Data\siena\siena-scalp-eeg",
        path_save=path_save,
        channels=['EEG Fp1', 'EEG F3', 'EEG C3', 'EEG P3', 'EEG O1', 'EEG F7', 'EEG T3', 'EEG T5', 'EEG Fc1',
                  'EEG Fc5', 'EEG Cp1', 'EEG Cp5', 'EEG F9', 'EEG Fz', 'EEG Cz', 'EEG Pz', 'EEG Fp2', 'EEG F4',
                  'EEG C4', 'EEG P4', 'EEG O2', 'EEG F8', 'EEG T4', 'EEG T6', 'EEG Fc2', 'EEG Fc6', 'EEG Cp2',
                  'EEG Cp6', 'EEG F10'],
        window_size=4 * 256,  # 4秒窗口，采样率为256Hz
        stride=4 * 256,  # 无重叠滑动窗口
        clean_data=True,
        target_shape=(29, 1024)  # 通道数29，时间步长1024
    )

    print("Data processing complete.")
    print(f"siena data saved in: {path_save}")
