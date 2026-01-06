import os
import shutil
import numpy as np
import pandas as pd
from mne.io import read_raw_edf
from scipy import signal

"""
处理并提取患者的 EDF 文件中的癫痫发作数据和发作前的数据，支持单患者文件夹。
"""


def process_edf_files(path_time, file_dir, path_save_unspilit, path_save_spilit, window_size, normal_stride, seizure_stride,
                      train_ratio=0.7, val_ratio=0.1, split_data=True, clean_data=True, normal_duration=120,
                      target_shape=(22, 1024)):

    # 读取患者发作起止时间表
    try:
        time = pd.read_csv(path_time, names=['File', 'Start', 'End'])
        print(f"Seizure timing data loaded successfully from {path_time}.")
    except Exception as e:
        print(f"Failed to load seizure time data: {e}")
        return

    # 滑动窗口采样
    def segment_data(data, window_size, stride):
        num_samples = data.shape[1]
        windows = []
        for i in range(0, num_samples - window_size + 1, stride):
            window = data[:, i:i + window_size]
            windows.append(window)
        return windows

    # 处理EDF文件并进行滑动窗口切片
    def process_edf_file(file_path, save_path, stride, label, start, end):
        try:
            raw = read_raw_edf(file_path, preload=True, verbose=False)
            print(f"Processing file: {file_path}")
            print(f"Available channels: {raw.info['ch_names']}")
        except Exception as e:
            print(f"Failed to read {file_path}: {e}")
            return

        raw.pick_channels(channels, ordered=False)

        # 4-Butterworth filter
        low_cutoff = 0.1  # 低截止频率
        high_cutoff = 50.0  # 高截止频率
        nyquist = 0.5 * raw.info['sfreq']
        low = low_cutoff / nyquist
        high = high_cutoff / nyquist
        try:
            b, a = signal.butter(4, [low, high], btype='band')  # 4阶带通滤波器
            data = signal.filtfilt(b, a, raw.get_data(start=start, stop=end))
        except Exception as e:
            print(f"Failed to filter data from {file_path}: {e}")
            return
        # # 重采样到256Hz
        # if raw.info['sfreq'] != 256:
        #     print(f"Resampling from {raw.info['sfreq']} Hz to 256 Hz")
        #     raw.resample(256, npad="auto")  # 重采样到256Hz
        #     print(f"Resampled frequency: {raw.info['sfreq']} Hz")
        # else:
        #     print(f"Data is already at 256 Hz, skipping resampling.")
        windows = segment_data(data, window_size, stride)

        for i, window_data in enumerate(windows):
            output_file = os.path.join(save_path, f"{os.path.splitext(os.path.basename(file_path))[0]}_window_{i}.npy")
            np.save(output_file, window_data * 1e6)
            print(f"Saved window {i} to {output_file}")
            # save_data = np.load(output_file)
            # print(save_data.shape)

    # 遍历文件目录并处理每个EDF文件
    for folder in os.listdir(file_dir):
        folder_path = os.path.join(file_dir, folder)
        if not os.path.isdir(folder_path):
            continue
        # seizure id for channels selection
        if folder in ['PN03', 'PN05', 'PN06', 'PN07', 'PN09', 'PN12', 'PN13']:
            channels = ['EEG Fp1', 'EEG F3', 'EEG C3', 'EEG P3', 'EEG 01', 'EEG F7', 'EEG T3', 'EEG T5', 'EEG Fc1',
                        'EEG Fc5', 'EEG Cp1', 'EEG Cp5', 'EEG F9', 'EEG Fz', 'EEG Cz', 'EEG Pz', 'EEG FP2', 'EEG F4',
                        'EEG C4', 'EEG P4', 'EEG O2', 'EEG F8', 'EEG T4', 'EEG T6', 'EEG Fc2', 'EEG Fc6', 'EEG Cp2',
                        'EEG Cp6', 'EEG F10']
        elif folder in ['PN16', 'PN17', 'PN14']:
            channels = ['EEG Fp1', 'EEG F3', 'EEG C3', 'EEG P3', 'EEG O1', 'EEG F7', 'EEG T3', 'EEG T5', 'EEG Fc1',
                        'EEG Fc5', 'EEG Cp1', 'EEG Cp5', 'EEG F9', 'EEG Fz', 'EEG CZ', 'EEG Pz', 'EEG FP2', 'EEG F4',
                        'EEG C4', 'EEG P4', 'EEG O2', 'EEG F8', 'EEG T4', 'EEG T6', 'EEG Fc2', 'EEG Fc6', 'EEG Cp2',
                        'EEG Cp6', 'EEG F10']
        else:
            channels = ['EEG Fp1', 'EEG F3', 'EEG C3', 'EEG P3', 'EEG O1', 'EEG F7', 'EEG T3', 'EEG T5', 'EEG Fc1',
                        'EEG Fc5', 'EEG Cp1', 'EEG Cp5', 'EEG F9', 'EEG Fz', 'EEG Cz', 'EEG Pz', 'EEG Fp2', 'EEG F4',
                        'EEG C4', 'EEG P4', 'EEG O2', 'EEG F8', 'EEG T4', 'EEG T6', 'EEG Fc2', 'EEG Fc6', 'EEG Cp2',
                        'EEG Cp6', 'EEG F10']

        # create seizure-id folders
        seizure_path = os.path.join(path_save_unspilit, folder, "Seizure")
        non_seizure_path = os.path.join(path_save_unspilit, folder, "Normal")
        os.makedirs(seizure_path, exist_ok=True)
        os.makedirs(non_seizure_path, exist_ok=True)

        for file in sorted(os.listdir(folder_path)):
            f_str, ext = os.path.splitext(file)
            if ext == '.edf':
                file_path = os.path.join(folder_path, file)
                if f_str in time['File'].values:
                    raw = read_raw_edf(file_path, preload=True, verbose=False)
                    # resampling
                    # if raw.info['sfreq'] != 256:
                    #     print(f"Resampling from {raw.info['sfreq']} Hz to 256 Hz")
                    #     raw.resample(256, npad="auto")  # 重采样到256Hz
                    #     print(f"Resampled frequency: {raw.info['sfreq']} Hz")
                    # else:
                    #     print(f"Data is already at 256 Hz, skipping resampling.")

                    sfreq = raw.info['sfreq']
                    print(f"Processing EDF file: {file_path}")
                    print(f"resample frequency: {sfreq} Hz")

                    # 处理多个发作记录
                    for _, row in time[time['File'] == f_str].iterrows():
                        try:
                            print(sfreq)
                            start = int(float(row['Start']) * sfreq)
                            end = int(float(row['End']) * sfreq)

                            # process itcal
                            process_edf_file(file_path, seizure_path, seizure_stride, label=1, start=start, end=end)

                            # preitcal: 提取发作前一小时的指定长度数据作为Normal样本
                            normal_end = max(start - int(3600 * sfreq), 0)  # 发作前一小时
                            normal_start = max(normal_end - int(normal_duration * sfreq), 0)  # 提取指定时长（如120秒）
                            process_edf_file(file_path, non_seizure_path, normal_stride, label=0, start=normal_start, end=normal_end)
                        except Exception as e:
                            print(f"Failed to process seizure entry in {file}: {e}")
                else:
                    print(f"Skipping {file} as it is not listed in the seizure time table.")
            else:
                print(f"Skipping {file} as it is not an EDF file.")

    if clean_data:
        clean_dataset(path_save_unspilit, target_shape)

    if split_data:
        split_dataset(path_save_unspilit, path_save_spilit, train_ratio, val_ratio)


def split_dataset(input_folder, output_folder, train_ratio=0.7, val_ratio=0.1):
    # 创建训练集、验证集和测试集文件夹
    train_folder = os.path.join(output_folder, "train")
    val_folder = os.path.join(output_folder, "val")
    test_folder = os.path.join(output_folder, "test")
    os.makedirs(train_folder, exist_ok=True)
    os.makedirs(val_folder, exist_ok=True)
    os.makedirs(test_folder, exist_ok=True)

    # 分别处理 Seizure 和 Normal 数据
    for category in ['Seizure', 'Normal']:
        category_path = os.path.join(input_folder, category)
        if os.path.exists(category_path):
            files = sorted(os.listdir(category_path))  # 确保按顺序排列

            # 计算用于训练集、验证集和测试集的文件数量
            num_files = len(files)
            num_train_files = int(num_files * train_ratio)
            num_val_files = int(num_files * val_ratio)
            num_test_files = num_files - num_train_files - num_val_files  # 确保总数正确

            # 将文件复制到对应的训练集、验证集和测试集子文件夹中
            for i, file in enumerate(files):
                src_path = os.path.join(category_path, file)
                if i < num_train_files:
                    dst_folder = os.path.join(train_folder, category)
                elif i < num_train_files + num_val_files:
                    dst_folder = os.path.join(val_folder, category)
                else:
                    dst_folder = os.path.join(test_folder, category)

                os.makedirs(dst_folder, exist_ok=True)
                dst_path = os.path.join(dst_folder, file)
                shutil.copy(src_path, dst_path)
                print(f"Copied {src_path} to {dst_path}")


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
                    print(f"Deleting: {item_path}")
                    os.remove(item_path)

    # 调用递归函数处理根数据集文件夹
    process_folder(root_dataset_folder)


if __name__ == '__main__':
    # 未划分数据保存路径
    path_save_unspilit = r"E:\Data\siena\SIENA_all"

    # 划分后数据保存路径
    path_save_spilit = r"E:\Data\siena\SIENA_all"

    # 处理 EDF 数据并划分
    process_edf_files(
        path_time=r"E:\Data\siena\siena_all_seizures.csv",
        file_dir=r"E:\Data\siena\siena-scalp-eeg",  # 单患者文件夹，包含多个EDF文件
        path_save_unspilit=path_save_unspilit,
        path_save_spilit=path_save_spilit,
        # channels=['EEG Fp1', 'EEG F3', 'EEG C3', 'EEG P3', 'EEG O1', 'EEG F7', 'EEG T3', 'EEG T5', 'EEG Fc1',
        #           'EEG Fc5', 'EEG Cp1', 'EEG Cp5', 'EEG F9', 'EEG Fz', 'EEG Cz', 'EEG Pz', 'EEG FP2', 'EEG F4',
        #           'EEG C4', 'EEG P4', 'EEG O2', 'EEG F8', 'EEG T4', 'EEG T6', 'EEG Fc2', 'EEG Fc6', 'EEG Cp2',
        #           'EEG Cp6', 'EEG F10'],
        # channels=['EEG Fp1', 'EEG F3', 'EEG C3', 'EEG P3', 'EEG O1', 'EEG F7', 'EEG T3', 'EEG T5', 'EEG Fc1',
        #           'EEG Fc5', 'EEG Cp1', 'EEG Cp5', 'EEG F9', 'EEG Fz', 'EEG Cz', 'EEG Pz', 'EEG Fp2', 'EEG F4',
        #           'EEG C4', 'EEG P4', 'EEG O2', 'EEG F8', 'EEG T4', 'EEG T6', 'EEG Fc2', 'EEG Fc6', 'EEG Cp2',
        #           'EEG Cp6', 'EEG F10'],
        window_size=2 * 512,  # 4秒窗口，采样率为256Hz
        seizure_stride=int(2 * 512 * 0.25),  # 使用 25% 的窗口大小作为发作数据的 stride
        normal_stride=int(2 * 512 * 1),  # 使用不重叠的滑动窗口
        normal_duration=300,  # 提取发作前的120秒数据
        clean_data=True,
        split_data=False,  # 是否划分数据集
        target_shape=(29, 1024),  # 通道数29，时间步长1024
        train_ratio=0.6,  # 训练集比例
        val_ratio=0.2  # 验证集比例
    )

    print("Data processing complete.")

