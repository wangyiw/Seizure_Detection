import os
import numpy as np
import pandas as pd
from scipy.signal import welch
from tqdm import tqdm  # For progress bar

"""
五个频带的特征
"""
# Define frequency bands
delta_band_range = (1, 4)
theta_band_range = (4, 8)
alpha_band_range = (8, 13)
beta_band_range = (14, 30)
gamma_band_range = (31, 49)

# Sampling frequency
sf = 256
# Channel names
# channel_names = ['FP1-F7', 'F7-T7', 'T7-P7', 'P7-O1', 'FP1-F3', 'F3-C3',
#                  'C3-P3', 'P3-O1', 'FZ-CZ', 'CZ-PZ', 'FP2-F4', 'F4-C4',
#                  'C4-P4', 'P4-O2', 'FP2-F8', 'F8-T8', 'T8-P8-0', 'P8-O2']

channel_names = ['FP1-F7', 'F7-T7', 'T7-P7', 'P7-O1', 'FP1-F3', 'F3-C3',
                 'C3-P3', 'P3-O1', 'FP2-F4', 'F4-C4', 'C4-P4', 'P4-O2',
                 'FP2-F8', 'F8-T8', 'T8-P8-0', 'P8-O2', 'FZ-CZ', 'CZ-PZ',
                 'P7-T7', 'T7-FT9', 'FT9-FT10', 'FT10-T8']  # 22个通道集合


# 计算psd
def bandpower(input_data, band, sf):
    # 对数据进行标准化
    input_data = (input_data - np.mean(input_data)) / np.std(input_data)
    band = np.asarray(band)
    low, high = band
    nperseg = min(len(input_data), int(2 * sf / low))
    freqs, psd = welch(input_data, sf, nperseg=nperseg)
    idx_band = np.logical_and(freqs >= low, freqs <= high)
    return np.mean(psd[idx_band])


def seizure_label(label_type):
    if label_type == 'Seizure':
        return 1
    elif label_type == 'Normal':
        return 0
    else:
        raise ValueError("Invalid label_type")


def process_files(datafiles_path):
    subfolders = ['Seizure', 'Normal']
    all_data = []

    for subfolder in subfolders:
        folder_path = os.path.join(datafiles_path, subfolder)
        if not os.path.exists(folder_path):
            print(f"Folder {folder_path} does not exist.")
            continue

        for filename in os.listdir(folder_path):
            file_path = os.path.join(folder_path, filename)

            try:
                filter_data = np.load(file_path)
                print(f"Loaded {file_path} with shape {filter_data.shape}")
            except Exception as e:
                print(f"Error loading file {file_path}: {e}")
                continue

            if filter_data.shape != (22, 1024):
                print(f"Data for file {file_path} has incorrect shape: {filter_data.shape}")
                continue

            num_channels = filter_data.shape[0]
            if num_channels != len(channel_names):
                print(
                    f"Channel count mismatch for file {file_path}. Expected {len(channel_names)}, got {num_channels}.")
                continue

            # 每个频带
            sample_data = {}
            for band, band_range in zip(['delta', 'theta', 'alpha', 'beta', 'gamma'],
                                        [delta_band_range, theta_band_range, alpha_band_range, beta_band_range,
                                         gamma_band_range]):
                band_data = []
                # 对每个通道使用bandpower
                for channel_no in range(num_channels):
                    temp = filter_data[channel_no, :]
                    if temp.ndim == 1:
                        band_data.append(bandpower(temp, band_range, sf))
                    else:
                        print(f"Data for file {file_path} has incorrect shape for channel {channel_no}.")
                        band_data.append(np.nan)  # Handle shape errors
                sample_data.update({f'{channel}_{band}': band_data[channel_no] for channel, channel_no in
                                    zip(channel_names, range(num_channels))})

            sample_data['label'] = seizure_label(subfolder)
            all_data.append(sample_data)

    # Create a DataFrame from the collected data
    df = pd.DataFrame(all_data)

    # Save the DataFrame to CSV
    csv_path = os.path.join(csvfiles_path, 'chb24.csv')
    df.to_csv(csv_path, index=False, encoding='utf-8-sig')
    print(f"Saved combined data to {csv_path}")


# Example usage
csvfiles_path = r'E:\Data\chbmit\CHB-CS'
datafiles_path = r'E:\Data\chbmit\CHB-icacs\chb24_22'  # Update with your data folder path
process_files(datafiles_path)
