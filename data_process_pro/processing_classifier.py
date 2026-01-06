import os
import mne
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter,iirnotch, lfilter, filtfilt, resample
from scipy.fft import rfft, rfftfreq
import scipy.io as sio
from scipy import fftpack
# import h5py
import random
import shutil


# def get_all_TUH_EEG_session_paths(rootPath):
#     session_paths = []
#     all_patients = []
#     prefixes = os.listdir(rootPath)
#     for prefix in prefixes:
#         patients = os.listdir(os.path.join(rootPath, prefix))
#         for patient in patients:
#             if patient not in all_patients:
#                 all_patients.append(patient)
#             dates = os.listdir(os.path.join(rootPath, prefix, patient))
#             for date in dates:
#                 files = os.listdir(os.path.join(rootPath, prefix, patient, date))
#                 sessions = []
#                 for file in files:
#                     if file.endswith('.edf'):
#                         sessions.append(file.split('.')[0])
#
#                 for session in sessions:
#                     session_paths.append(os.path.join(rootPath, prefix, patient, date, session + '.edf'))
#
#     return session_paths, all_patients
def get_all_TUH_EEG_session_paths(rootPath):
    session_paths = []
    all_patients = set()  # 使用集合避免重复
    for dirpath, dirnames, filenames in os.walk(rootPath):
        for file in filenames:
            if file.endswith('.edf'):
                session_path = os.path.join(dirpath, file)
                session_paths.append(session_path)
                # 提取患者信息
                patient = dirpath.split(os.path.sep)[-1]  # 假设患者文件夹在路径中是倒数第一个
                all_patients.add(patient)

    return session_paths, list(all_patients)

def get_channels_from_raw(raw):
    montage_list_1 = ["EEG FP1-REF", "EEG F7-REF", "EEG T3-REF", "EEG T5-REF",
                      "EEG FP2-REF", "EEG F8-REF", "EEG T4-REF", "EEG T6-REF",
                      "EEG A1-REF", "EEG T3-REF", "EEG C3-REF", "EEG CZ-REF",
                      "EEG C4-REF", "EEG T4-REF", "EEG FP1-REF", "EEG F3-REF",
                      "EEG C3-REF", "EEG P3-REF", "EEG FP2-REF", "EEG F4-REF",
                      "EEG C4-REF", "EEG P4-REF"]

    montage_list_2 = ["EEG F7-REF", "EEG T3-REF", "EEG T5-REF", "EEG O1-REF",
                      "EEG F8-REF", "EEG T4-REF", "EEG T6-REF", "EEG O2-REF",
                      "EEG T3-REF", "EEG C3-REF", "EEG CZ-REF", "EEG C4-REF",
                      "EEG T4-REF", "EEG A2-REF", "EEG F3-REF", "EEG C3-REF",
                      "EEG P3-REF", "EEG O1-REF", "EEG F4-REF", "EEG C4-REF",
                      "EEG P4-REF", "EEG O2-REF"]

    montage_indices_1 = [raw.ch_names.index(ch) for ch in montage_list_1]
    montage_indices_2 = [raw.ch_names.index(ch) for ch in montage_list_2]

    try:
        signals_1 = raw.get_data(picks=montage_indices_1)
        signals_2 = raw.get_data(picks=montage_indices_2)
    except:
        print('Something is wrong when reading channels of the raw EEG signal')
        flag_wrong = True
        return flag_wrong, 0
    else:
        flag_wrong = False

    return flag_wrong, signals_1 - signals_2

def butter_bandpass(lowcut, highcut, fs, order=3):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return b, a

def butter_bandpass_filter(data, lowcut, highcut, fs, order=3):
    b, a = butter_bandpass(lowcut, highcut, fs, order=order)
    y = filtfilt(b, a, data)
    return y


# 将信号切片为二进制段，用于癫痫检测。
def slice_signals_into_binary_segments(signals, thisFS, labels, segment_interval, seizure_types,
                                       seizure_overlapping_ratio):

    # This "segments" variable is to store seizure segments according to each seizure class

    # This "segments" variable is to store seizure segments according to each seizure class
    segments = [[] for i in range(len(seizure_types))]

    for this_label in labels:
        if this_label[2] == 'bckg':
            label_index = 0
        else:
            label_index = 1
        # 如果为二分类，标签变量为0和1
        # This "seg" variable is to all segments of one line of labels
        seg = []
        for i in range(this_label[0] * thisFS, this_label[1] * thisFS,
                       int(segment_interval * (1 - seizure_overlapping_ratio[label_index]) * thisFS)):

            if i + segment_interval * thisFS > this_label[1] * thisFS:
                break

            one_window = []
            noise_flag = False
            incomplete_flag = False
            for j in range(len(signals)):
                this_channel = signals[j][i:i + segment_interval * thisFS]
                # print(len(this_channel))
                if len(this_channel) < segment_interval * thisFS:
                    incomplete_flag = True
                    break
                # print(max(abs(this_channel)))
                if max(abs(this_channel)) > 500 / 10 ** 6:
                    noise_flag = True
                    break
                one_window.append(this_channel)

            # seg.append(np.array(one_window))
            if incomplete_flag == False and noise_flag == False and one_window and len(
                    one_window[0]) == thisFS * segment_interval:
                seg.append(np.array(one_window))

        # if this_label[2] in seizure_types:
        #     this_index = seizure_types.index(this_label[2])
        segments[label_index].append(seg)

    return segments


# 将信号切片为多类段，用于多类别癫痫检测。
def slice_signals_into_multiclass_segments(signals, thisFS, labels, segment_interval, seizure_types,
                                           seizure_overlapping_ratio):
    # 初始化一个空列表，用于存储不同癫痫类型的片段
    segments = [[] for i in range(len(seizure_types))]

    # 遍历每个标签
    for this_label in labels:
        # 如果标签中的事件类型不在预定义的癫痫类型列表中，则打印提示信息并跳过该标签
        if this_label[2] not in seizure_types:
            print('Seizure type not included: ', this_label[2])
            continue
        # 获取当前标签的癫痫类型在预定义列表中的索引
        label_index = seizure_types.index(this_label[2])

        # 初始化一个空列表，用于存储当前标签对应的所有段
        seg = []
        # 从标签的开始时间到结束时间，每隔一定时间间隔切割出一个段
        for i in range(this_label[0] * thisFS, this_label[1] * thisFS,
                       int(segment_interval * (1 - seizure_overlapping_ratio[label_index]) * thisFS)):

            # 如果当前切割位置加上段长度超出了标签的结束时间，则跳出循环
            if i + segment_interval * thisFS > this_label[1] * thisFS:
                break

            # 初始化一个空列表，用于存储当前段的所有通道数据
            one_window = []
            noise_flag = False
            incomplete_flag = False
            # 遍历每个通道，将每个通道在当前段内的数据存储到列表中
            for j in range(len(signals)):
                this_channel = signals[j][i:i + segment_interval * thisFS]
                # 如果当前通道的数据长度小于一个段的长度，则标记为不完整
                if len(this_channel) < segment_interval * thisFS:
                    incomplete_flag = True
                    break
                # 如果当前通道的数据中存在异常值（超出阈值），则标记为噪声
                if max(abs(this_channel)) > 500 / 10 ** 6:
                    noise_flag = True
                    break
                one_window.append(this_channel)

            # 如果当前段不是不完整的、不是噪声的、并且至少有一个通道有数据，则将当前段加入到当前标签对应的段列表中
            if incomplete_flag == False and noise_flag == False and one_window and len(
                    one_window[0]) == thisFS * segment_interval:
                seg.append(np.array(one_window))

        # 将当前标签对应的段列表加入到对应癫痫类型的段列表中
        segments[label_index].append(seg)

    return segments


# 重采样
# 对每个通道的数据进行重采样，以匹配新的采样率。
def resample_data_in_each_channel(signals, thisFS, resampleFS):
    sigResampled = []
    # num = int(len(signals[0])/thisFS*resampleFS)
    for sig in signals:
        if type(sig) == np.ndarray:
            num = int(sig.shape[0] / thisFS * resampleFS)
        else:
            num = int(len(sig) / thisFS * resampleFS)
        y = resample(sig, num)
        sigResampled.append(y)

    return sigResampled

# 绘制信号在频率域的频谱图，参数原始信号 signal、经过滤波处理后的信号 filtered_signal ，采样率 sample_rate
# 将信号及其滤波后的频谱绘制出来，用于频域分析。
def plot_signal_in_frequency(signal, filtered_signal, sample_rate):
    # Suppose `signal` is your signal data, `filtered_signal` is the filtered data
    # signal = ...
    # filtered_signal = ...

    # Compute the frequency representation of the signals
    fft_orig = rfft(signal)
    fft_filtered = rfft(filtered_signal)

    # Compute the frequencies corresponding to the FFT output elements
    freqs = rfftfreq(len(signal), 1/sample_rate)

    # Plot the original signal in frequency domain
    plt.figure(figsize=(12, 6))
    plt.subplot(1, 2, 1)
    plt.plot(freqs, np.abs(fft_orig))
    plt.title('Original Signal')
    plt.xlabel('Frequency (Hz)')
    plt.ylabel('Magnitude')

    # Plot the filtered signal in frequency domain
    plt.subplot(1, 2, 2)
    plt.plot(freqs, np.abs(fft_filtered))
    plt.title('Filtered Signal')
    plt.xlabel('Frequency (Hz)')
    plt.ylabel('Magnitude')

    plt.tight_layout()
    plt.show()
    # 将信号及其滤波后的频谱绘制出来，用于频域分析。


if __name__ == '__main__':
    ########### Constants
    # Define bandpass filter constants
    lowcut = 0.5
    highcut = 50
    fs = 1024
    resampleFS = 250

    # Create the notch filter
    notch_1_b, notch_1_a = iirnotch(1, Q=30, fs=resampleFS)
    notch_60_b, notch_60_a = iirnotch(60, Q=30, fs=resampleFS)
    # notch_100_b, notch_100_a = iirnotch(100, Q=30, fs=250)

    # Define segment interval length in sec
    segment_interval = 4
    print('Segment Interval: ', segment_interval)

    # Seizure types

    binary_classifier_flag = True
    spilt = False
    mixed_sample = False

    # seizure_types = ['fnsz', 'gnsz', 'cpsz', 'absz', 'tnsz', 'tcsz', 'bckg']
    if binary_classifier_flag:
        seizure_types = ['bckg', 'seizure']
        seizure_session_downsampling_ratio = [1, 1]
        seizure_overlapping_ratio = [0, 0.50]
    else:
        seizure_types = ['fnsz', 'gnsz', 'cpsz', 'spsz', 'tcsz', 'tnsz','absz']
        seizure_session_downsampling_ratio = [1, 1, 1, 1, 1, 1, 1]
        seizure_overlapping_ratio = [0.75, 0.75, 0.75, 0.75, 0.75, 0.75, 0.75]

    ########## Data path

    # Data path 数据路径
    # 训练集和验证集根路径
    train_val_root = r"E:\Data\TUSZ\TUSZ\edf\train\01_tcp_ar"
    print(train_val_root)

    # 测试集根路径
    test_root = r"E:\Data\TUSZ\TUSZ\edf\test"
    # test_root = r"E:\datadrive\TUSZ\edf\eval\01_tcp_ar"

    if binary_classifier_flag:
        save_root = r"E:\Data\TUSZ\TUSZ_detection_low"
    else:
        save_root = r"E:\Data\TUSZ\TUSZ_classifier"

    print(save_root)

    if not os.path.exists(save_root):
        os.mkdir(save_root)  # 或者使用 os.makedirs(save_root) 递归地创建多级目录

    # 数据模式选择
    # data_mode = 'small'
    # data_mode = 'large'
    # data_mode = 'tiny'
    # data_mode = 'full'  # 数据模式（可选值：'small', 'large', 'tiny', 'full'）

    ## To delete previous data repo when running a new experiment
    ## This is to avoid concatenating duplicate data to the existing .npy files
    if not os.path.exists(os.path.join(save_root, 'segment_interval_' + str(segment_interval) + '_sec')):
        os.mkdir(os.path.join(save_root, 'segment_interval_' + str(segment_interval) + '_sec'))
    else:
        for filename in os.listdir(os.path.join(save_root, 'segment_interval_' + str(segment_interval) + '_sec')):
            file_path = os.path.join(save_root, 'segment_interval_' + str(segment_interval) + '_sec', filename)
            try:
                if os.path.isfile(file_path) or os.path.islink(file_path):
                    os.unlink(file_path)
                elif os.path.isdir(file_path):
                    shutil.rmtree(file_path)
            except Exception as e:
                print(f"Failed to delete {file_path}. Reason: {e}")
    # 获取训练和验证集的所有会话路径、患者列表和参考类型计数。
    # 打印训练和验证集的总会话数和患者数。
    # 获取测试集的所有会话路径、患者列表和参考类型计数。
    # 打印测试集的总会话数和患者数。
    # 将训练、验证和测试集的所有会话路径合并成一个列表，并打印总会话数。
    # 初始化训练、验证和测试数据列表。
    # 将训练验证集患者列表随机打乱，并按80% - 20%的比例划分为训练和验证集的患者列表。

    train_val_paths, train_val_patients = get_all_TUH_EEG_session_paths(train_val_root)
    print('Total sessions: ', len(train_val_paths))
    print('Train and val patients: ', len(train_val_patients))

    test_paths, test_patients = get_all_TUH_EEG_session_paths(test_root)
    print('Test sessions: ', len(test_paths))
    print('Test patients: ', len(test_patients))

    all_paths = train_val_paths + test_paths
    print('All sessions: ', len(all_paths))

    training_data = [[] for i in range(len(seizure_types))]
    validation_data = [[] for i in range(len(seizure_types))]
    testing_data = [[] for i in range(len(seizure_types))]

    random.seed(42)
    random.shuffle(train_val_patients)
    train_patients = train_val_patients[:int(len(train_val_patients) * 0.8)]
    val_patients = train_val_patients[int(len(train_val_patients) * 0.8):]
    print('Train patients: ', len(train_patients))
    print('Val patients: ', len(val_patients))

    for session_paths in [train_val_paths[:], test_paths[:]]:

        count_session = 0

        for data_path in session_paths:

            patient = data_path.split('01_tcp_ar')[1][5:13]
            patient_session_token = patient + '_' + data_path.split('01_tcp_ar')[1][14:18] + '_' + data_path[-8:-4]
            if patient in train_patients:
                # continue
                flag_train_val_test = 'train'
            elif patient in val_patients:
                # continue
                flag_train_val_test = 'val'
            elif patient in test_patients:
                flag_train_val_test = 'test'

            count_session += 1

            ### Read the raw signals
            raw = mne.io.read_raw_edf(data_path, verbose='warning', preload=True)
            # print(raw.info)
            thisFS = int(raw.info['sfreq'])

            flag_wrong, signals = get_channels_from_raw(raw)
            if flag_wrong:
                continue

            # make_a_sample_plot_from_array(signals, thisFS)

            # make_a_frequency_plot_from_array(signals, thisFS)

            ### Butter bandpass filter
            filtered_signals = []
            for i in range(signals.shape[0]):
                bandpass_filtered_signal = butter_bandpass_filter(signals[i, :], lowcut, highcut, fs, order=3)
                filtered_1_signal = lfilter(notch_1_b, notch_1_a, bandpass_filtered_signal)
                filtered_60_signal = lfilter(notch_60_b, notch_60_a, filtered_1_signal)
                filtered_signals.append(filtered_60_signal)

            # make_a_filtered_plot_for_comparison(signals, filtered_signals, thisFS)
            # plot_signal_in_frequency(signals[0], filtered_signals[0], thisFS)
            # # print('Sampling Frequency is: ', thisFS)

            # break
            ### Resampling
            # resampled_signals = []
            if thisFS == resampleFS:
                resampled_signals = filtered_signals[:]
            else:
                resampled_signals = resample_data_in_each_channel(filtered_signals, thisFS, resampleFS)
                # print(thisFS)
                # make_a_resampled_plot_for_comparison(filtered_signals, resampled_signals, thisFS, resampleFS)

            ### Read tse labels
            # 将标签以列表的形式存储在 labels 变量中。根据 event_type 字段来进行判断发作或未发做
            labels = []
            if binary_classifier_flag:
                tseFile = data_path[:-4] + '.tse_bi'
            else:
                tseFile = data_path[:-4] + '.tse'
            with open(tseFile, 'r') as tseReader:
                rawText = tseReader.readlines()[2:]
                # seizPeriods = []
                for item in rawText:
                    labels.append(
                        [int(item.split()[0].split('.')[0]), int(item.split()[1].split('.')[0]), item.split()[2]])

            # print(labels)
            # break

            ### Slice signal into segments, and assign proper labels
            if binary_classifier_flag:
                # segments = slice_signals_into_binary_segments(filtered_signals, thisFS, labels, segment_interval, seizure_types, seizure_overlapping_ratio)
                segments = slice_signals_into_binary_segments(resampled_signals, resampleFS, labels, segment_interval,
                                                              seizure_types, seizure_overlapping_ratio)
            else:
                # segments = slice_signals_into_multiclass_segments(filtered_signals, thisFS, labels, segment_interval, seizure_types, seizure_overlapping_ratio)
                segments = slice_signals_into_multiclass_segments(resampled_signals, resampleFS, labels,
                                                                  segment_interval,
                                                                  seizure_types, seizure_overlapping_ratio)

            # segments[:]: list for different seizure labels
            # segments[0][:]: list for different annotation lines within the same annotation file (.tse)
            # segments[0][0][:]: list for different windows of EEG signals
            # segments[0][0][0]: a numpy array of the shape (22, FS*segment_interval)

            # if segments[0]:
            #     break
            if mixed_sample:
                for i in range(len(segments)):
                    if segments[i] and segments[i][0]:
                        this_array = []
                        this_labels = seizure_types[i]
                        for j in range(len(segments[i])):
                            if not segments[i][j]:
                                continue
                            for k in range(len(segments[i][j])):
                                this_array.append(segments[i][j][k])

                        if not os.path.exists(
                                os.path.join(save_root, 'segment_interval_' + str(segment_interval) + '_sec')):
                            os.mkdir(os.path.join(save_root, 'segment_interval_' + str(segment_interval) + '_sec'))
                        if not os.path.exists(
                                os.path.join(save_root, 'segment_interval_' + str(segment_interval) + '_sec',
                                             flag_train_val_test)):
                            os.mkdir(os.path.join(save_root, 'segment_interval_' + str(segment_interval) + '_sec',
                                                  flag_train_val_test))
                        # save_folder = os.path.join(save_root, 'segment_interval_' + str(segment_interval) + '_sec',
                        #                            flag_train_val_test, this_labels)
                        # 是否划分文件
                        if spilt:
                            save_folder = os.path.join(save_root,'segment_interval_' + str(segment_interval) + '_sec',flag_train_val_test, this_labels)
                        else:
                            save_folder = os.path.join(save_root,'segment_interval_' + str(segment_interval) + '_sec',this_labels)
                        if not os.path.exists(save_folder):
                            os.mkdir(save_folder)
                        save_file = os.path.join(save_folder, patient_session_token + '.npy')
                        if os.path.isfile(save_file):
                            # If the file exists, load the existing data
                            existing_data = np.load(save_file, allow_pickle=True)
                            # Append the new data to the existing data
                            new_data = np.concatenate((existing_data, np.array(this_array)))
                            # Save the combined data to the file
                            np.save(save_file, new_data)
                            print(new_data.shape)
                        else:
                            print(np.array(this_array).shape)
                            np.save(save_file, np.array(this_array))

            else:
                for i in range(len(segments)):
                    if segments[i] and segments[i][0]:
                        this_labels = seizure_types[i]
                        for j in range(len(segments[i])):
                            if not segments[i][j]:
                                continue
                            for k in range(len(segments[i][j])):
                                this_segment = segments[i][j][k]

                                # 创建保存文件的路径
                                if spilt:
                                    save_folder = os.path.join(save_root,
                                                               'segment_interval_' + str(segment_interval) + '_sec',
                                                               flag_train_val_test, this_labels)
                                else:
                                    save_folder = os.path.join(save_root,
                                                               'segment_interval_' + str(segment_interval) + '_sec',
                                                               this_labels)
                                if not os.path.exists(save_folder):
                                    os.makedirs(save_folder)  # 创建文件夹（包括中间目录）

                                # 生成文件名，可以包含患者会话信息和切片索引
                                save_file = os.path.join(save_folder, f"{patient_session_token}_segment_{j}_{k}.npy")

                                # 保存切片为独立的文件
                                np.save(save_file, this_segment)

                                print(f"Saved segment for {this_labels}: {save_file}")
            # if data_mode == 'small':
            #     if count_session >= 1500:
            #         break
                #         elif data_mode == 'tiny':
    #             if count_session >= 100:
    #                 break
    #         elif data_mode == 'large':
    #             if count_session >= 2500:
    #                 break

