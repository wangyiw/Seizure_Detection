import os
import numpy as np
import pandas as pd
from mne.io import read_raw_edf


def process_edf_kfiles(path_time, file_dir, path_save, channels, window_size, stride, clean_data=True,
                       target_shape=(22, 1024)):
    ch = channels
    time = pd.read_csv(path_time, names=['File', 'Start', 'End'])
    os.makedirs(path_save, exist_ok=True)

    def segment_data(data, window_size, stride):
        num_samples = data.shape[1]
        windows = []
        for i in range(0, num_samples - window_size + 1, stride):
            window = data[:, i:i + window_size]
            windows.append(window)
        return windows

    def process_edf_file(file_path, save_path, label, start, end, episode_id, is_seizure=True):
        raw = read_raw_edf(file_path, preload=True, verbose=False)
        print(f"Available channels: {raw.info['ch_names']}")

        raw.pick(ch)
        raw.filter(1, 50., method='iir')

        # 重采样到256Hz
        raw.resample(256, npad="auto")

        data = raw.get_data(start=start, stop=end)
        windows = segment_data(data, window_size, stride)

        episode_folder = os.path.join(save_path, f"{os.path.splitext(os.path.basename(file_path))[0]}_{episode_id}")
        os.makedirs(episode_folder, exist_ok=True)

        seizure_folder = os.path.join(episode_folder, "Seizure")
        normal_folder = os.path.join(episode_folder, "Normal")
        os.makedirs(seizure_folder, exist_ok=True)
        os.makedirs(normal_folder, exist_ok=True)

        for i, window_data in enumerate(windows):
            output_file = os.path.join(seizure_folder if is_seizure else normal_folder, f"window_{i}.npy")
            np.save(output_file, window_data * 1e6)
            print(f"Saved {output_file}")

    episode_id = 1
    for folder in os.listdir(file_dir):
        folder_path = os.path.join(file_dir, folder)
        if not os.path.isdir(folder_path):
            continue

        files = sorted(os.listdir(folder_path))
        for file in files:
            f_str, ext = os.path.splitext(file)
            if ext == '.edf':
                file_path = os.path.join(folder_path, file)
                print(f"Processing file: {file_path}")
                if f_str in time['File'].values:
                    raw = read_raw_edf(file_path, preload=True, verbose=False)
                    sfreq = raw.info['sfreq']
                    start = int(float(time.loc[time['File'] == f_str, 'Start'].iloc[0]) * sfreq)
                    end = int(float(time.loc[time['File'] == f_str, 'End'].iloc[0]) * sfreq)

                    process_edf_file(file_path, path_save, label=1, start=start, end=end, episode_id=episode_id,
                                     is_seizure=True)

                    seizure_length = end - start
                    normal_start = max(start - seizure_length, 0)
                    process_edf_file(file_path, path_save, label=0, start=normal_start, end=start,
                                     episode_id=episode_id, is_seizure=False)

                    episode_id += 1
                else:
                    print(f"Skipping {file} as it is not listed in the seizure time table.")
            else:
                print(f"Skipping {file} as it is not an EDF file.")

    if clean_data:
        clean_dataset(path_save, target_shape)


def clean_dataset(root_dataset_folder, target_shape):
    def process_folder(folder_path):
        for item in os.listdir(folder_path):
            item_path = os.path.join(folder_path, item)
            if os.path.isdir(item_path):
                process_folder(item_path)
            elif item_path.endswith('.npy'):
                data = np.load(item_path)
                if data.shape != target_shape:
                    print(f"Deleting: {item_path}")
                    os.remove(item_path)

    process_folder(root_dataset_folder)


if __name__ == '__main__':
    # root_path
    path_save = r"E:\Data\siena\SIENA_seizure\PN00"

    # CHBMIT data preprocess
    process_edf_kfiles(
        path_time=r"E:\Data\siena\siena_seizure_list\PN00_seizure_info.csv",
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
    print(f"K-FOLD data saved in: {path_save}")
