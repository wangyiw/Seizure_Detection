import os
import numpy as np
import pandas as pd
from scipy.signal import welch
from tqdm import tqdm  # For progress bar

# Define frequency bands
theta_band_range = (4, 8)
alpha_band_range = (8, 14)
beta_band_range = (14, 31)
gamma_band_range = (31, 49)

# Sampling frequency
sf = 256
# Channel names
channel_names = ['FP1-F7', 'F7-T7', 'T7-P7', 'P7-O1', 'FP1-F3', 'F3-C3',
                 'C3-P3', 'P3-O1', 'FZ-CZ', 'CZ-PZ', 'FP2-F4', 'F4-C4',
                 'C4-P4', 'P4-O2', 'FP2-F8', 'F8-T8', 'T8-P8-0', 'P8-O2']


# 计算psd
def bandpower(input_data, band, sf):

    # # 对数据进行归一化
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

            if filter_data.shape != (18, 2560):
                print(f"Data for file {file_path} has incorrect shape: {filter_data.shape}")
                continue

            num_channels = filter_data.shape[0]
            if num_channels != len(channel_names):
                print(
                    f"Channel count mismatch for file {file_path}. Expected {len(channel_names)}, got {num_channels}.")
                continue

            sample_data = {}
            for band, band_range in zip(['theta', 'alpha', 'beta', 'gamma'],
                                        [theta_band_range, alpha_band_range, beta_band_range,
                                         gamma_band_range]):
                band_data = []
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
    csv_path = os.path.join(datafiles_path, 'chb01_fisher4.csv')
    df.to_csv(csv_path, index=False, encoding='utf-8-sig')
    print(f"Saved combined data to {csv_path}")


# Example usage
datafiles_path = r'E:\Data\chbmit\chb01_fisher'  # Update with your data folder path
process_files(datafiles_path)

