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

# Sampling frequency (need to be set correctly)
sf = 256


def bandpower(input_data, band, sf):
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
    for subfolder in subfolders:
        folder_path = os.path.join(datafiles_path, subfolder)
        if not os.path.exists(folder_path):
            print(f"Folder {folder_path} does not exist.")
            continue

        all_theta, all_alpha, all_beta, all_gamma = [], [], [], []
        all_labels = []

        for filename in os.listdir(folder_path):
            file_path = os.path.join(folder_path, filename)

            try:
                filter_data = np.load(file_path)
                print(f"Loaded {file_path} with shape {filter_data.shape}")
            except Exception as e:
                print(f"Error loading file {file_path}: {e}")
                continue

            if filter_data.shape != (18, 1024):
                print(f"Data for file {file_path} has incorrect shape: {filter_data.shape}")
                continue

            num_channels = filter_data.shape[0]
            for channel_no in range(num_channels):
                temp = filter_data[channel_no, :]

                # Ensure that temp is a 1D array
                if temp.ndim == 1:
                    theta = bandpower(temp, theta_band_range, sf)
                    alpha = bandpower(temp, alpha_band_range, sf)
                    beta = bandpower(temp, beta_band_range, sf)
                    gamma = bandpower(temp, gamma_band_range, sf)

                    all_theta.append(theta)
                    all_alpha.append(alpha)
                    all_beta.append(beta)
                    all_gamma.append(gamma)
                    all_labels.append(seizure_label(subfolder))
                else:
                    print(f"Data for file {file_path} has incorrect shape for channel {channel_no}.")

        print(f"Processed {len(all_theta)} samples from folder {folder_path}.")

        # Convert lists to DataFrame
        num_samples = len(all_theta)
        channels = [f'Channel_{i}' for i in range(num_channels)]

        df = pd.DataFrame({
            **{f'{channel}_theta': all_theta[i * num_channels + j] for i, channel in enumerate(channels) for j in
               range(num_samples // num_channels)},
            **{f'{channel}_alpha': all_alpha[i * num_channels + j] for i, channel in enumerate(channels) for j in
               range(num_samples // num_channels)},
            **{f'{channel}_beta': all_beta[i * num_channels + j] for i, channel in enumerate(channels) for j in
               range(num_samples // num_channels)},
            **{f'{channel}_gamma': all_gamma[i * num_channels + j] for i, channel in enumerate(channels) for j in
               range(num_samples // num_channels)},
            'label': all_labels
        })

        # Save to CSV
        csv_path = os.path.join(datafiles_path, f'{subfolder}.csv')
        df.to_csv(csv_path, index=False, encoding='utf-8-sig')
        print(f"Saved data to {csv_path}")


# Example usage
datafiles_path = r'E:\Data\chbmit\chb01_ICA'  # Update with your data folder path
process_files(datafiles_path)
