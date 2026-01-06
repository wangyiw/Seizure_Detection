import os
import csv
import re
from datetime import datetime, timedelta


# 整体csv文件的采集，需要将时间信息转换成与文件开始时间的差值，start=发作开始时间-文件开始时间 end=发作结束时间-文件开始时间
def time_to_seconds(time_str):
    """将时间格式 HH.MM.SS 或 HH:MM:SS 转换为秒数"""
    if '.' in time_str:
        time_obj = datetime.strptime(time_str, "%H.%M.%S")
    else:
        time_obj = datetime.strptime(time_str, "%H:%M:%S")
    total_seconds = time_obj.hour * 3600 + time_obj.minute * 60 + time_obj.second
    return total_seconds


def extract_seizure_info(txt_file):
    """
    从给定的文本文件中提取发作信息
    """
    seizure_info = []
    with open(txt_file, 'r', encoding='utf-8') as file:
        lines = [line.strip() for line in file if line.strip()]  # 去除空行和首尾空格
        current_file_name = ""
        registration_start_seconds = 0
        day_offset = 0  # 用于处理跨天的情况
        start_time_seconds = None
        for line in lines:
            if line.startswith('File name'):
                current_file_name = line.split(':', 1)[1].strip().replace('.edf', '')
            elif 'Registration start time' in line:
                registration_start_time = line.split(':', 1)[1].strip()
                registration_start_seconds = time_to_seconds(registration_start_time)
            elif 'Seizure n' in line:
                day_offset = 0  # 重置day_offset
                start_time_seconds = None
            elif 'Seizure start time' in line or 'Start time' in line:
                start_time_str = line.split(':', 1)[1].strip()
                start_time_seconds = time_to_seconds(start_time_str)

                # 处理跨天情况
                if start_time_seconds < registration_start_seconds:
                    day_offset = 24 * 3600  # 跨天处理，加上一天的秒数

                start_seconds = start_time_seconds + day_offset - registration_start_seconds
            elif 'Seizure end time' in line or 'End time' in line:
                end_time_str = line.split(':', 1)[1].strip()
                end_time_seconds = time_to_seconds(end_time_str)

                # 处理结束时间跨天的情况
                if end_time_seconds < start_time_seconds:
                    if day_offset == 0:
                        day_offset = 24 * 3600
                    else:
                        day_offset += 24 * 3600
                end_seconds = end_time_seconds + day_offset - registration_start_seconds

                seizure_info.append((current_file_name, start_seconds, end_seconds))
    return seizure_info


def process_folder(folder_path, output_folder):
    """
    处理一个文件夹中的所有发作信息文件，并将结果写入一个CSV文件
    """
    patient_id = os.path.basename(folder_path.rstrip(os.sep))
    csv_file = os.path.join(output_folder, f'{patient_id}_seizure_info.csv')

    all_seizure_info = []

    # 使用os.walk遍历文件夹
    for root, dirs, files in os.walk(folder_path):
        for file in files:
            if file.endswith('.txt'):
                txt_file_path = os.path.join(root, file)
                seizure_info = extract_seizure_info(txt_file_path)
                all_seizure_info.extend(seizure_info)

    # 将信息写入CSV文件
    if all_seizure_info:
        with open(csv_file, 'w', newline='', encoding='utf-8') as csvfile:
            csv_writer = csv.writer(csvfile)
            csv_writer.writerow(['File', 'Start', 'End'])  # 写入CSV头部
            for file_name, start_time, end_time in all_seizure_info:
                csv_writer.writerow([file_name, start_time, end_time])

        print(f"发作信息已写入 {csv_file}")
    else:
        print(f"在 {folder_path} 中未找到发作信息。")


def main():
    # 设置根文件夹路径，包含所有患者的子文件夹
    root_folder_path = r'E:\Data\siena\siena-scalp-eeg'
    # 设置存放csv文件的文件夹路径
    output_folder = r'E:\Data\siena\siena_seizure_list'
    os.makedirs(output_folder, exist_ok=True)

    # 遍历所有患者的子文件夹
    for patient_folder in os.listdir(root_folder_path):
        patient_folder_path = os.path.join(root_folder_path, patient_folder)
        if os.path.isdir(patient_folder_path):
            process_folder(patient_folder_path, output_folder)


if __name__ == "__main__":
    main()

# 单个被试的采集发作时间
# import os
# import csv
# from datetime import datetime
#
# def time_to_seconds(time_str):
#     """将时间格式 HH.MM.SS 转换为秒数"""
#     time_obj = datetime.strptime(time_str, "%H.%M.%S")
#     total_seconds = time_obj.hour * 3600 + time_obj.minute * 60 + time_obj.second
#     return total_seconds
#
# def extract_seizure_info(txt_file):
#     """
#     从给定的文本文件中提取发作信息
#     """
#     seizure_info = []
#     with open(txt_file, 'r', encoding='utf-8') as file:
#         content = file.readlines()
#         current_file_name = ""
#         registration_start_seconds = 0
#         for line in content:
#             if line.startswith('File name'):
#                 current_file_name = line.split(': ')[1].strip().replace('.edf', '')  # 去掉 .edf
#             elif 'Registration start time' in line:
#                 registration_start_time = line.split(': ')[1].strip()
#                 registration_start_seconds = time_to_seconds(registration_start_time)
#             elif 'Seizure start time' in line:
#                 seizure_start_time = line.split(': ')[1].strip()
#                 seizure_start_seconds = time_to_seconds(seizure_start_time)
#                 start_seconds = seizure_start_seconds - registration_start_seconds
#             elif 'Seizure end time' in line:
#                 seizure_end_time = line.split(': ')[1].strip()
#                 seizure_end_seconds = time_to_seconds(seizure_end_time)
#                 end_seconds = seizure_end_seconds - registration_start_seconds
#                 seizure_info.append((current_file_name, start_seconds, end_seconds))
#     return seizure_info
#
# def main():
#     # 设置存放txt文件的文件夹路径
#     folder_path = r'E:\Data\siena\siena-scalp-eeg\PN00\Seizures-list-PN00.txt'
#     # 设置存放csv文件的路径和文件名
#     csv_file = r'E:\Data\siena\siena-seizure-list\siena_PN00.csv'
#     os.makedirs(os.path.dirname(csv_file), exist_ok=True)
#
#     # 提取发作信息
#     seizure_info = extract_seizure_info(folder_path)
#
#     # 将信息写入CSV文件
#     with open(csv_file, 'w', newline='', encoding='utf-8') as csvfile:
#         csv_writer = csv.writer(csvfile)
#         csv_writer.writerow(['File', 'Start', 'End'])  # 写入CSV头部
#         for file_name, start_time, end_time in seizure_info:
#             csv_writer.writerow([file_name, start_time, end_time])
#
#     print(f"发作信息已写入 {csv_file}")
#
# if __name__ == "__main__":
#     main()
