# 用于提取全部的发作片段并写入csv文件
import os
import csv


def extract_seizure_info(txt_file):
    """
    extract seizure info from summary.txt,but a bug inside if it has not only one seizure,the def just extract one
    seizure in these types
    param txt_file:
    return:
    """
    seizure_info = {}
    with open(txt_file, 'r', encoding='utf-8') as file:
        content = file.readlines()
        for line in content:
            if line.startswith('File Name'):
                file_name = line.split(': ')[1].strip()
                seizure_info[file_name] = {}
            elif 'Number of Seizures' in line:
                num_seizures = int(line.split(': ')[1].strip())
                if num_seizures > 0:
                    seizure_info[file_name]['Number of Seizures'] = num_seizures
            elif 'Seizure' in line and 'Start Time' in line:
                start_time = int(line.split(': ')[1].split()[0])
                seizure_info[file_name]['Start Time'] = start_time
            elif 'Seizure' in line and 'End Time' in line:
                end_time = int(line.split(': ')[1].split()[0])
                seizure_info[file_name]['End Time'] = end_time
    return seizure_info


def main():
    # 设置存放txt文件的文件夹路径
    # 通过修改文件夹路径提取对应的患者
    folder_path = 'E:\Data\chbmit\CHB-MIT\chb02'
    # 设置存放csv文件的路径和文件名
    csv_file = 'E:\Data\chbmit\chb_seizure02.csv'

    seizure_info = {}
    # 遍历文件夹及其子文件夹中的所有txt文件
    for root, dirs, files in os.walk(folder_path):
        for file_name in files:
            if file_name.endswith('.txt'):
                txt_file_path = os.path.join(root, file_name)
                seizure_info.update(extract_seizure_info(txt_file_path))

    # 将提取到的信息写入csv文件
    with open(csv_file, 'w', newline='', encoding='utf-8') as csvfile:
        csv_writer = csv.writer(csvfile)
        csv_writer.writerow(['chb', 'start', 'end'])  # 写入csv文件头部
        for file_name, info in seizure_info.items():
            num_seizures = info.get('Number of Seizures', 0)
            if num_seizures > 0:
                start_time = info.get('Start Time', 'N/A')
                end_time = info.get('End Time', 'N/A')
                csv_writer.writerow([file_name[:-4], start_time, end_time])


if __name__ == "__main__":
    main()

# def process_subfolder(subfolder_path, output_folder):
#     """
#     Process a single subfolder to extract seizure information and save to a CSV file.
#     """
#     seizure_info = {}
#     for root, dirs, files in os.walk(subfolder_path):
#         for file_name in files:
#             if file_name.endswith('.txt'):
#                 txt_file_path = os.path.join(root, file_name)
#                 seizure_info.update(extract_seizure_info(txt_file_path))
#
#     # Get the ID from the subfolder name
#     subfolder_name = os.path.basename(subfolder_path)
#     csv_file = os.path.join(output_folder, f'chb_seizure_{subfolder_name}.csv')
#
#     # Write the extracted information to a CSV file
#     with open(csv_file, 'w', newline='', encoding='utf-8') as csvfile:
#         csv_writer = csv.writer(csvfile)
#         csv_writer.writerow(['chb', 'start', 'end'])  # Write CSV header
#         for file_name, info in seizure_info.items():
#             num_seizures = info.get('Number of Seizures', 0)
#             if num_seizures > 0:
#                 start_time = info.get('Start Time', 'N/A')
#                 end_time = info.get('End Time', 'N/A')
#                 csv_writer.writerow([file_name[:-4], start_time, end_time])
#
# def main():
#     # Set the folder containing the txt files
#     folder_path = 'E:\\Data\\chbmit\\CHB-MIT'
#     # Set the folder where the CSV files will be saved
#     output_folder = r'E:\Data\chbmit\chb_seizure_csv'
#
#     # Ensure the output folder exists
#     os.makedirs(output_folder, exist_ok=True)
#
#     # Process each subfolder (each patient) in the folder
#     for subfolder in os.listdir(folder_path):
#         subfolder_path = os.path.join(folder_path, subfolder)
#         if os.path.isdir(subfolder_path):
#             process_subfolder(subfolder_path, output_folder)
#
# if __name__ == "__main__":
#     main()