import os
import mne
import numpy as np
import pandas as pd
from mne.io import read_raw_edf
import shutil
from mne.preprocessing import ICA
from scipy import signal

"""
处理Normal为未发做的间期 十分钟后的60s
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
    raw_data.load_data(verbose=False).filter(l_freq=0.1, h_freq=50, method='iir', verbose=False)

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


def process_edf_files(path_time, file_dir, path_save_unspilit, path_save_spilit, channels, window_size,
                      seizure_stride, normal_stride, overlap=True, train_ratio=0.7, val_ratio=0.1,
                      split_data=True, clean_data=True, target_shape=(22, 1024), pretical_time=600, normal_time=60,
                      remove_eog_artifacts=True, apply_common_avg_ref=True):
    # 选择共有的通道
    ch = channels

    # 读取患者发作起止时间表
    time = pd.read_csv(path_time, names=['File', 'Start', 'End'])

    # 创建保存目录
    seizure_path_unprocessed = os.path.join(path_save_unspilit, "Seizure")
    non_seizure_path_unprocessed = os.path.join(path_save_unspilit, "Normal")
    os.makedirs(seizure_path_unprocessed, exist_ok=True)
    os.makedirs(non_seizure_path_unprocessed, exist_ok=True)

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
        start = int(start)
        end = int(end)
        raw = read_raw_edf(file_path, preload=True, verbose=False)
        raw.pick_channels(ch, ordered=False)

        # # 设计并应用4阶带通滤波器
        # sfreq = raw.info['sfreq']  # 获取采样频率
        # low_cutoff = 0.1  # 低截止频率
        # high_cutoff = 50.0  # 高截止频率
        # nyquist = 0.5 * sfreq
        # low = low_cutoff / nyquist
        # high = high_cutoff / nyquist
        # b, a = signal.butter(4, [low, high], btype='band')  # 4阶带通滤波器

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

    # 遍历文件目录并处理每个EDF文件
    all_labels = []
    edf_files = []

    # 只处理目标患者的文件夹
    folder_path = os.path.join(file_dir)
    if os.path.isdir(folder_path):
        files = sorted(os.listdir(str(folder_path)))
        for file in files:
            f_str, ext = os.path.splitext(file)
            if ext == '.edf':
                edf_files.append(os.path.join(str(folder_path), file))  # 记录目标患者的所有 EDF 文件路径

    # 遍历每个文件处理发作段落
    for file_path in edf_files:
        f_str, ext = os.path.splitext(os.path.basename(file_path))
        if f_str in time['File'].values:  # 处理发作段
            raw = read_raw_edf(file_path, preload=True, verbose=False)
            sfreq = raw.info['sfreq']
            start = int(float(time.loc[time['File'] == f_str, 'Start'].iloc[0]) * sfreq)
            end = int(float(time.loc[time['File'] == f_str, 'End'].iloc[0]) * sfreq)

            # 处理发作数据，使用seizure_stride
            seizure_labels = process_edf_file(file_path, seizure_path_unprocessed, label=1,
                                              start=start, end=end, stride=seizure_stride)
            all_labels.extend(seizure_labels)

    # 提取不包含发作的文件来生成正常片段
    for file_path in edf_files:
        f_str, ext = os.path.splitext(os.path.basename(file_path))
        if f_str not in time['File'].values:  # 从不包含发作的文件提取
            raw = read_raw_edf(file_path, preload=True, verbose=False)
            sfreq = raw.info['sfreq']
            total_time = raw.n_times / sfreq
            if total_time > pretical_time:  # 确保文件长度足够
                start = int(pretical_time * sfreq)  # 开始时间是10分钟后
                end = start + normal_time * sfreq  # 60秒的窗口

                normal_labels = process_edf_file(file_path, non_seizure_path_unprocessed, label=0,
                                                 start=start, end=end, stride=normal_stride)
                all_labels.extend(normal_labels)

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

    # 遍历输入文件夹下的子文件夹
    for subfolder in os.listdir(input_folder):
        subfolder_path = os.path.join(input_folder, subfolder)
        if os.path.isdir(subfolder_path):
            # 创建训练集、验证集和测试集中的子文件夹
            train_subfolder = os.path.join(train_folder, subfolder)
            val_subfolder = os.path.join(val_folder, subfolder)
            test_subfolder = os.path.join(test_folder, subfolder)
            os.makedirs(train_subfolder, exist_ok=True)
            os.makedirs(val_subfolder, exist_ok=True)
            os.makedirs(test_subfolder, exist_ok=True)

            # 获取子文件夹中的所有文件列表
            files = sorted(os.listdir(subfolder_path))  # 确保按顺序排列

            # 计算用于训练集、验证集和测试集的文件数量
            num_files = len(files)
            num_train_files = int(num_files * train_ratio)
            num_val_files = int(num_files * val_ratio)
            num_test_files = num_files - num_train_files - num_val_files  # 确保总数正确

            # 将文件复制到对应的训练集、验证集和测试集子文件夹中
            for i, file in enumerate(files):
                src_path = os.path.join(subfolder_path, file)
                if i < num_train_files:
                    dst_path = os.path.join(train_subfolder, file)
                elif i < num_train_files + num_val_files:
                    dst_path = os.path.join(val_subfolder, file)
                else:
                    dst_path = os.path.join(test_subfolder, file)
                # 添加检查，避免源文件和目标文件路径相同
                if src_path != dst_path:
                    shutil.copy(src_path, dst_path)
                    print(f"Copied {src_path} to {dst_path}")
                else:
                    print(f"Skipped copying {src_path} as the source and destination are the same")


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
                    print(f"delete data：{item_path}")
                    os.remove(item_path)

    # 调用递归函数处理根数据集文件夹
    process_folder(root_dataset_folder)


if __name__ == '__main__':
    # root_path
    path_save_unspilit = r"E:\Data\chbmit\CHB-cs\chb24_22"
    path_save_spilit = r"E:\Data\chbmit\CHB-cs\chb24_22s"

    # CHBMIT data preprocess
    process_edf_files(
        path_time="E:/Data/chbmit/chb_seizure_csv/chb_seizure_chb24.csv",
        file_dir="E:/Data/chbmit/CHB-MIT/chb24",  # 指定单个患者的文件夹
        path_save_unspilit=path_save_unspilit,
        path_save_spilit=path_save_spilit,
        channels=['FP1-F7', 'F7-T7', 'T7-P7', 'P7-O1', 'FP1-F3', 'F3-C3',
                  'C3-P3', 'P3-O1', 'FP2-F4', 'F4-C4', 'C4-P4', 'P4-O2',
                  'FP2-F8', 'F8-T8', 'T8-P8-0', 'P8-O2', 'FZ-CZ', 'CZ-PZ',
                  'P7-T7', 'T7-FT9', 'FT9-FT10', 'FT10-T8'],
        window_size=4 * 256,
        pretical_time=600,
        normal_time=200,
        seizure_stride=int(4 * 256 * 0.25),  # 使用 25% 的窗口大小作为发作数据的 stride
        normal_stride=int(4 * 256 * 1),  # 使用不重叠的切片作为正常数据的 stride
        overlap=True,  # 是否启用重叠切片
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
    print(f"Spilit data saved in:{path_save_spilit}")
