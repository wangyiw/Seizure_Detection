import os
import numpy as np
import pandas as pd
from mne.io import read_raw_edf
import shutil
from scipy import signal

"""
留一法处理所有被试，900s Preitcal
"""
def process_edf_allfiles(path_time, file_dir, path_save, channels, window_size, seizure_stride, normal_stride, clean_data=True,
                         target_shape=(22, 1024), pretical_time=900):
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
    def process_edf_file(file_path, save_path, label, start, end, stride):
        raw = read_raw_edf(file_path, preload=True, verbose=False)
        raw.pick_channels(ch, ordered=False)
        # iir_params = dict(order=4, ftype='butter')
        # raw.filter(0.1, 50., method='iir', iir_params=iir_params)
        # 设计并应用4阶带通滤波器
        sfreq = raw.info['sfreq']  # 获取采样频率
        low_cutoff = 0.1  # 低截止频率
        high_cutoff = 50.0  # 高截止频率
        nyquist = 0.5 * sfreq
        low = low_cutoff / nyquist
        high = high_cutoff / nyquist
        b, a = signal.butter(4, [low, high], btype='band')  # 4阶带通滤波器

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

                    # 处理发作数据，使用 seizure_stride
                    seizure_labels = process_edf_file(file_path, seizure_path, label=1, start=start, end=end, stride=seizure_stride)
                    all_labels.extend(seizure_labels)

                    # 提取发作前600秒（10分钟）的数据作为正常样本，使用 normal_stride
                    normal_end = int(start)  # 正常样本结束时间就是发作开始时间
                    normal_start = int(max(start - int(pretical_time) * sfreq, 0))  # 开始时间为发作前 600s/900s!!!

                    normal_labels = process_edf_file(file_path, non_seizure_path, label=0,
                                                     start=normal_start, end=normal_end, stride=normal_stride)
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
    # 保存路径
    path_save = r"E:\Data\chbmit\CHB-Loocv\CHBall_900s"

    # CHBMIT data preprocess
    process_edf_allfiles(
        path_time="E:/Data/chbmit/chb_seizure_delete12-16.csv",
        file_dir="E:/Data/chbmit/CHB-MIT",
        path_save=path_save,
        pretical_time=600,
        # channels=['FP1-F7', 'F7-T7', 'T7-P7', 'P7-O1', 'FP1-F3', 'F3-C3',
        #           'C3-P3', 'P3-O1', 'FZ-CZ', 'CZ-PZ', 'FP2-F4', 'F4-C4',
        #           'C4-P4', 'P4-O2', 'FP2-F8', 'F8-T8', 'T8-P8-0', 'P8-O2'],
        channels=['FP1-F7', 'F7-T7', 'T7-P7', 'P7-O1', 'FP1-F3', 'F3-C3',
                  'C3-P3', 'P3-O1', 'FP2-F4', 'F4-C4', 'C4-P4', 'P4-O2',
                  'FP2-F8', 'F8-T8', 'T8-P8-0', 'P8-O2', 'FZ-CZ', 'CZ-PZ',
                  'P7-T7', 'T7-FT9', 'FT9-FT10', 'FT10-T8'],
        window_size=4 * 256,
        seizure_stride=int(4 * 256 * 0.25),  # 这里定义发作片段的 stride
        normal_stride=int(4 * 256 * 1),  # 这里定义未发作片段的 stride
        clean_data=True,
        target_shape=(22, 1024)
    )

    print("Data processing complete.")
    print(f"Data saved in: {path_save}")
