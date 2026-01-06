import os
import numpy as np
import pandas as pd
from mne.io import read_raw_edf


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
        # raw.filter(1, 50., method='fir', verbose=False)
        iir_params = dict(order=4, ftype='butter')
        raw.filter(0.1, 50., method='iir', iir_params=iir_params)

        data = raw.get_data(start=start, stop=end)
        # 在这里添加去除眼电伪迹的操作
        # data = remove_eye_artifacts(data, channels, raw.info['sfreq'])  # 去除眼电伪迹
        # assert data.shape == (len(channels), end - start), "Processed data shape mismatch"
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


if __name__ == '__main__':
    # root_path
    path_save = r"D:\Code\pycode\DTNet-master\data\CHBMIT\chb01test2"

    # CHBMIT data preprocess
    process_edf_kfiles(
        path_time="E:\Data\chbmit\chb_seizure_csv\chb_seizure_chb01.csv",
        file_dir="E:/Data/chbmit/CHB-MIT",
        path_save=path_save,
        channels=['FP1-F7', 'F7-T7', 'T7-P7', 'P7-O1', 'FP1-F3', 'F3-C3',
                  'C3-P3', 'P3-O1', 'FZ-CZ', 'CZ-PZ', 'FP2-F4', 'F4-C4',
                  'C4-P4', 'P4-O2', 'FP2-F8', 'F8-T8', 'T8-P8-0', 'P8-O2'],
        window_size=4 * 256,
        stride=int(4 * 256 * 1),
        clean_data=True,
        target_shape=(18, 1024)

    )

    print("Data processing complete.")
    print(f"K-FOLD data saved in: {path_save}")
