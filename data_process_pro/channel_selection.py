import numpy as np
import os


def select_channels_from_npy(npy_file_path, target_channels, channel_mapping):
    """
    增强版通道选择函数
    :param channel_mapping: 字典类型 {通道名: 原始数据中的索引}
    """
    data = np.load(npy_file_path)

    # 验证通道映射
    if len(channel_mapping) != data.shape[0]:
        raise ValueError(f"通道数量不匹配！数据包含{data.shape[0]}个通道，通道映射表有{len(channel_mapping)}项")

    # 获取有效索引
    valid_indices = []
    missing_channels = []
    for ch in target_channels:
        if ch in channel_mapping:
            valid_indices.append(channel_mapping[ch])
        else:
            missing_channels.append(ch)

    if missing_channels:
        raise ValueError(f"以下通道不存在: {missing_channels}")

    # 选择数据
    selected_data = data[valid_indices, :]

    print(f"[成功] 文件 {os.path.basename(npy_file_path)}")
    print(f"选中通道索引: {valid_indices}")
    return selected_data


def process_all_npy_files(input_folder, output_folder, target_channels, full_channel_list):
    """
    增强版批处理函数
    :param full_channel_list: 完整的22个通道名称列表（按实际顺序）
    """
    # 创建通道映射表
    channel_mapping = {name: idx for idx, name in enumerate(full_channel_list)}

    # 检查目标通道是否存在
    missing = [ch for ch in target_channels if ch not in channel_mapping]
    if missing:
        raise ValueError(f"目标通道不存在: {missing}")

    # 处理目录结构（保持不变）
    os.makedirs(output_folder, exist_ok=True)
    for subfolder in ['Normal', 'Seizure']:
        input_subdir = os.path.join(input_folder, subfolder)
        output_subdir = os.path.join(output_folder, subfolder)

        if not os.path.exists(input_subdir):
            continue

        os.makedirs(output_subdir, exist_ok=True)

        for file in os.listdir(input_subdir):
            if file.endswith('.npy'):
                input_path = os.path.join(input_subdir, file)
                output_path = os.path.join(output_subdir, f"selected_{file}")

                try:
                    selected = select_channels_from_npy(input_path, target_channels, channel_mapping)
                    np.save(output_path, selected)
                except Exception as e:
                    print(f"\n[失败] {file}: {str(e)}")
                    continue


if __name__ == '__main__':
    # 重要！必须与实际数据通道顺序完全一致
    FULL_CHANNEL_LIST = ['FP1-F7', 'F7-T7', 'T7-P7', 'P7-O1', 'FP1-F3', 'F3-C3',
                  'C3-P3', 'P3-O1', 'FP2-F4', 'F4-C4', 'C4-P4', 'P4-O2',
                  'FP2-F8', 'F8-T8', 'T8-P8-0', 'P8-O2', 'FZ-CZ', 'CZ-PZ',
                  'P7-T7', 'T7-FT9', 'FT9-FT10', 'FT10-T8']

    TARGET_CHANNELS = ['F8-T8', 'T7-P7', 'P3-O1', 'T7-FT9']
    process_all_npy_files(
        input_folder=r"E:\Data\chbmit\CHB-icacs\chb24_22",
        output_folder=r"E:\Data\chbmit\CHB-icacs\chb24_22_selected",
        target_channels=TARGET_CHANNELS,
        full_channel_list=FULL_CHANNEL_LIST
    )