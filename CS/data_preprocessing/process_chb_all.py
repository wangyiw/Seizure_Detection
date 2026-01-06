import os
import numpy as np
import pandas as pd
from mne.io import read_raw_edf
import shutil
from mne.preprocessing import ICA
import mne

"""
1.去除眼电伪迹和共同平均参考都是可调节的parme
2.按被试划分
BUG:无法划分
"""


def remove_eye_artifacts(eeg_rawdata, channels, sfreq):
    '''
    eeg_rawdata: numpy array with the shape of (n_channels, n_samples)
    channels: list of channel names
    sfreq: sampling frequency

    return: filtered EEG raw data with eye artifacts removed
    '''
    assert eeg_rawdata.shape[0] == len(channels)

    # Create MNE raw object
    info = mne.create_info(ch_names=channels, ch_types=['eeg'] * len(channels), sfreq=sfreq, verbose=False)
    raw_data = mne.io.RawArray(eeg_rawdata, info, verbose=False)

    # Bandpass filter of 4 Hz to 48 Hz
    raw_data.load_data(verbose=False).filter(l_freq=0.1, h_freq=50, method='fir', verbose=False)

    # Perform ICA to remove eye artifacts
    ica = ICA(n_components=None, random_state=97, verbose=False)
    ica.fit(raw_data)

    # Find EOG artifacts
    eog_indices, eog_scores = ica.find_bads_eog(raw_data.copy(), ch_name='FP1-F7', verbose=None)
    a = abs(eog_scores).tolist()

    # Exclude components based on maximum scores
    dropping_components = 'one'
    if dropping_components == 'one':
        ica.exclude = [a.index(max(a))]
    else:
        a_2 = a.copy()
        a.sort(reverse=True)
        exclude_index = []
        for i in range(2):
            for j in range(len(a_2)):
                if a[i] == a_2[j]:
                    exclude_index.append(j)
        ica.exclude = exclude_index

    # Apply ICA to remove artifacts
    ica.apply(raw_data, verbose=False)

    # Get filtered data
    filtered_eeg_rawdata = np.array(raw_data.get_data())
    return filtered_eeg_rawdata


def process_edf_files(path_time, file_dir, path_save_unspilit, path_save_spilit, channels, window_size, seizure_stride, normal_stride,
                      train_ratio=0.7, val_ratio=0.1, split_data=True, clean_data=True,
                      remove_eog_artifacts=True, apply_common_avg_ref=True, target_shape=(22, 1024),
                      preitical_time=900):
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
        data = raw.get_data(start=start, stop=end)

        # 可选的去除眼电伪迹
        if remove_eog_artifacts:
            data = remove_eye_artifacts(data, channels, raw.info['sfreq'])

        # 可选的共同平均参考
        if apply_common_avg_ref:
            raw_data = mne.io.RawArray(data, raw.info, verbose=False)
            raw_data.set_eeg_reference('average', ch_type='eeg')
            data = raw_data.get_data()

        assert data.shape == (len(channels), end - start), "Processed data shape mismatch"
        windows = segment_data(data, window_size, stride)

        labels = []
        for i, window_data in enumerate(windows):
            output_file = os.path.join(save_path, f"{os.path.splitext(os.path.basename(file_path))[0]}_window_{i}.npy")
            np.save(output_file, window_data * 1e6)
            print(f"Saved {output_file}")
            labels.append(label)
        return labels

    # 遍历文件目录并处理每个患者的EDF文件
    all_labels = []
    for folder in os.listdir(file_dir):
        folder_path = os.path.join(file_dir, folder)
        if not os.path.isdir(folder_path):
            continue

        # 为每个患者创建单独的文件夹，并在其中创建 Seizure 和 Normal 文件夹
        patient_seizure_path = os.path.join(path_save_unspilit, folder, "Seizure")
        patient_normal_path = os.path.join(path_save_unspilit, folder, "Normal")
        os.makedirs(patient_seizure_path, exist_ok=True)
        os.makedirs(patient_normal_path, exist_ok=True)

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

                    # 处理发作数据（使用 seizure_stride）
                    seizure_labels = process_edf_file(file_path, patient_seizure_path, label=1, start=start, end=end, stride=seizure_stride)
                    all_labels.extend(seizure_labels)

                    # # 提取发作时间片段长度
                    # seizure_length = end - start
                    #
                    # # 提取发作开始时间之前的相同时间片段作为Normal样本并保存到Normal文件夹（使用 normal_stride）
                    # normal_start = max(start - seizure_length, 0)
                    normal_end = int(start)  # 正常样本结束时间就是发作开始时间
                    normal_start = int(
                        max(start - int(preitical_time) * sfreq, 0))  # 开始时间为发作前 600s/900s!!! ,不足将直接从开始获取normal
                    normal_labels = process_edf_file(file_path, patient_normal_path, label=0, start=normal_start, end=normal_end, stride=normal_stride)
                    all_labels.extend(normal_labels)
                else:
                    print(f"Skipping {file} as it is not listed in the seizure time table.")
            else:
                print(f"Skipping {file} as it is not an EDF file.")

    if clean_data:
        clean_dataset(path_save_unspilit, target_shape)

    if split_data:
        split_dataset(path_save_unspilit, path_save_spilit, train_ratio, val_ratio)


# 以下内容保持不变
def split_dataset(input_folder, output_folder, train_ratio=0.7, val_ratio=0.1):
    train_folder = os.path.join(output_folder, "train")
    val_folder = os.path.join(output_folder, "val")
    test_folder = os.path.join(output_folder, "test")
    os.makedirs(train_folder, exist_ok=True)
    os.makedirs(val_folder, exist_ok=True)
    os.makedirs(test_folder, exist_ok=True)

    for subfolder in os.listdir(input_folder):
        subfolder_path = os.path.join(input_folder, subfolder)
        if os.path.isdir(subfolder_path):
            train_subfolder = os.path.join(train_folder, subfolder)
            val_subfolder = os.path.join(val_folder, subfolder)
            test_subfolder = os.path.join(test_folder, subfolder)
            os.makedirs(train_subfolder, exist_ok=True)
            os.makedirs(val_subfolder, exist_ok=True)
            os.makedirs(test_subfolder, exist_ok=True)

            files = sorted(os.listdir(subfolder_path))

            num_files = len(files)
            num_train_files = int(num_files * train_ratio)
            num_val_files = int(num_files * val_ratio)
            num_test_files = num_files - num_train_files - num_val_files

            for i, file in enumerate(files):
                src_path = os.path.join(subfolder_path, file)
                if i < num_train_files:
                    dst_path = os.path.join(train_subfolder, file)
                elif i < num_train_files + num_val_files:
                    dst_path = os.path.join(val_subfolder, file)
                else:
                    dst_path = os.path.join(test_subfolder, file)
                shutil.copy(src_path, dst_path)
                print(f"Copied {src_path} to {dst_path}")


def clean_dataset(root_dataset_folder, target_shape):
    def process_folder(folder_path):
        for item in os.listdir(folder_path):
            item_path = os.path.join(folder_path, item)
            if os.path.isdir(item_path):
                process_folder(item_path)
            elif item_path.endswith('.npy'):
                data = np.load(item_path)
                if data.shape != target_shape:
                    print(f"删除的数据：{item_path}")
                    os.remove(item_path)

    process_folder(root_dataset_folder)


if __name__ == '__main__':
    # root_path
    path_save_unspilit = r"E:\Data\chbmit\CHB-Process/chb01-22-9cs"
    path_save_spilit = r"E:\Data\chbmit\CHB-Process/cbb01-22-9css"

    # CHBMIT data preprocess
    process_edf_files(
        path_time="E:/Data/chbmit/chb_seizure_csv/chb_seizure_chb01.csv",
        file_dir="E:/Data/chbmit/CHB-MIT",
        path_save_unspilit=path_save_unspilit,
        path_save_spilit=path_save_spilit,
        # channels=['FP1-F7', 'F7-T7', 'T7-P7', 'P7-O1', 'FP1-F3', 'F3-C3',
        #           'C3-P3', 'P3-O1', 'FZ-CZ', 'CZ-PZ', 'FP2-F4', 'F4-C4',
        #           'C4-P4', 'P4-O2', 'FP2-F8', 'F8-T8', 'T8-P8-0', 'P8-O2'],
        channels=['FP1-F7', 'F7-T7', 'T7-P7', 'P7-O1', 'FP1-F3', 'F3-C3',
                  'C3-P3', 'P3-O1', 'FP2-F4', 'F4-C4', 'C4-P4', 'P4-O2',
                  'FP2-F8', 'F8-T8', 'T8-P8-0', 'P8-O2', 'FZ-CZ', 'CZ-PZ',
                  'P7-T7', 'T7-FT9', 'FT9-FT10', 'FT10-T8'],
        # channels=['F7-T7', 'FP1-F3', 'F3-C3', 'C3-P3', 'FP2-F4', 'C4-P4', 'P4-O2', 'F8-T8', 'CZ-PZ'],
        window_size=4 * 256,
        seizure_stride=int(4 * 256 * 0.25),  # seizure stride
        normal_stride=int(4 * 256 * 1),  # normal stride
        preitical_time=900,
        train_ratio=0.6,
        val_ratio=0.2,
        split_data=True,
        clean_data=True,
        target_shape=(22, 1024),
        remove_eog_artifacts=True,
        apply_common_avg_ref=True
    )

    print("Data processing complete.")
    print(f"Unspilit data saved in: {path_save_unspilit}")
