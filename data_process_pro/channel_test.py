import numpy as np
import os
from scipy.stats import pearsonr
from colorama import Fore, Style, init

init(autoreset=True)  # 初始化彩色输出


class EEGChannelValidator:
    def __init__(self, original_channels, target_channels, original_root, processed_root):
        """
        :param original_channels: 原始22通道完整名称列表（按实际顺序）
        :param target_channels: 期望选择的4个通道名称列表
        :param original_data_root: 原始数据根目录路径
        """
        self.original_channels = original_channels
        self.target_channels = target_channels
        self.original_root = original_root.rstrip(os.sep)  # 标准化路径
        self.processed_root = processed_root.rstrip(os.sep)

        # 创建通道名称到索引的映射
        self.channel_map = {name: idx for idx, name in enumerate(original_channels)}

        # 验证目标通道有效性
        missing = [ch for ch in target_channels if ch not in self.channel_map]
        if missing:
            raise ValueError(f"目标通道不存在于原始数据: {missing}")

    def _find_original_file(self, processed_path):
        """带错误处理的路径推导"""
        try:
            # 确保路径在处理的根目录下
            if not processed_path.startswith(self.processed_root):
                raise ValueError("文件不在处理后目录中")

            # 获取相对路径
            rel_path = os.path.relpath(processed_path, self.processed_root)

            # 分解路径
            dir_part, file_part = os.path.split(rel_path)
            original_dir = os.path.join(self.original_root, dir_part)

            # 处理文件名
            original_file = file_part.replace("selected_", "")

            # 合并路径
            original_path = os.path.join(original_dir, original_file)

            # 最终验证
            if not os.path.exists(original_path):
                raise FileNotFoundError(f"推导路径不存在: {original_path}")

            return original_path

        except Exception as e:
            print(f"{Fore.RED}路径推导失败: {processed_path}")
            print(f"错误详情: {str(e)}")
            raise

    def validate_by_name(self, processed_data):
        """通过通道名称直接验证"""
        # 检查通道数量
        if processed_data.shape[0] != len(self.target_channels):
            return False, f"通道数量不符（实际：{processed_data.shape[0]}，预期：{len(self.target_channels)})"

        return True, "验证通过"

    def validate_by_correlation(self, processed_data, original_data, threshold=0.98):
        """通过数据相关性验证"""
        # 基本检查
        if processed_data.shape[0] != len(self.target_channels):
            return False, "通道数量不符"

        # 获取原始目标通道数据
        target_indices = [self.channel_map[ch] for ch in self.target_channels]
        expected_data = original_data[target_indices, :]

        # 计算相关系数矩阵
        corr_matrix = np.zeros((len(self.target_channels), 2))
        for i in range(len(self.target_channels)):
            corr, _ = pearsonr(processed_data[i].flatten(), expected_data[i].flatten())
            corr_matrix[i] = [i, corr]

        # 检查相关性
        min_corr = np.min(corr_matrix[:, 1])
        if min_corr < threshold:
            return False, f"最低相关系数 {min_corr:.4f} < {threshold}"

        return True, f"所有通道相关性 ≥ {threshold} (最低 {min_corr:.4f})"

    def validate_file(self, processed_path, mode='both'):
        """
        验证单个文件
        :param mode: 验证模式 (both/name/correlation)
        :return: 验证结果字典
        """
        result = {
            'file': processed_path,
            'name_valid': None,
            'correlation_valid': None,
            'details': {}
        }

        try:
            # 加载数据
            processed_data = np.load(processed_path)
            original_path = self._find_original_file(processed_path)
            original_data = np.load(original_path)

            # 执行名称验证
            if mode in ['both', 'name']:
                valid, msg = self.validate_by_name(processed_data)
                result['name_valid'] = valid
                result['details']['name_validation'] = msg

            # 执行相关性验证
            if mode in ['both', 'correlation']:
                valid, msg = self.validate_by_correlation(processed_data, original_data)
                result['correlation_valid'] = valid
                result['details']['correlation_validation'] = msg

            result['status'] = 'success'
        except Exception as e:
            result['status'] = f'error: {str(e)}'

        return result

    def batch_validate(self, processed_root, mode='both'):
        """批量验证处理后的目录"""
        print(f"\n{Fore.CYAN}=== 开始批量验证 ===")
        print(f"验证模式: {mode}")

        # 收集所有处理后的文件
        processed_files = []
        for root, _, files in os.walk(processed_root):
            processed_files += [
                os.path.join(root, f)
                for f in files
                if f.endswith('.npy') and f.startswith('selected_')
            ]

        # 执行验证
        results = []
        for path in processed_files:
            results.append(self.validate_file(path, mode))

        # 分析结果
        passed = 0
        failed = 0
        errors = 0

        print("\n验证结果：")
        for res in results:
            if res['status'] != 'success':
                print(f"{Fore.RED}[ERROR] {res['file']} - {res['status']}")
                errors += 1
                continue

            # 判断是否通过
            if mode == 'both':
                is_valid = res['name_valid'] and res['correlation_valid']
            elif mode == 'name':
                is_valid = res['name_valid']
            else:
                is_valid = res['correlation_valid']

            if is_valid:
                print(f"{Fore.GREEN}[PASS] {res['file']}")
                passed += 1
            else:
                print(f"{Fore.RED}[FAIL] {res['file']}")
                print(f"    名称验证: {res['details']['name_validation']}")
                print(f"    相关性验证: {res['details']['correlation_validation']}")
                failed += 1

        # 输出统计
        print(f"\n{Fore.CYAN}=== 验证汇总 ===")
        print(f"总文件数: {len(results)}")
        print(f"{Fore.GREEN}通过: {passed}")
        print(f"{Fore.RED}失败: {failed}")
        print(f"{Fore.YELLOW}错误: {errors}")


if __name__ == '__main__':
    # ================= 配置区域 =================
    # 原始数据的完整通道列表（必须与实际顺序一致！）
    ORIGINAL_CHANNELS = ['FP1-F7', 'F7-T7', 'T7-P7', 'P7-O1', 'FP1-F3', 'F3-C3',
                  'C3-P3', 'P3-O1', 'FP2-F4', 'F4-C4', 'C4-P4', 'P4-O2',
                  'FP2-F8', 'F8-T8', 'T8-P8-0', 'P8-O2', 'FZ-CZ', 'CZ-PZ',
                  'P7-T7', 'T7-FT9', 'FT9-FT10', 'FT10-T8']

    # 期望选择的4个通道
    TARGET_CHANNELS = ['FP2-F4', 'C4-P4', 'FP1-F3', 'F4-C4']

    # 路径配置
    PROCESSED_ROOT = r"E:\Data\chbmit\CHB-icacs\chb01_22_selected"  # 处理后的数据根目录
    ORIGINAL_ROOT = r"E:\Data\chbmit\CHB-icacs\chb01_22"  # 原始数据根目录

    # ================= 执行验证 =================
    # 配置路径时明确指定原始和处理后根目录
    validator = EEGChannelValidator(
        original_channels=ORIGINAL_CHANNELS,
        target_channels=TARGET_CHANNELS,
        original_root=r"E:\Data\chbmit\CHB-icacs\chb01_22",  # 原始数据根目录
        processed_root=r"E:\Data\chbmit\CHB-icacs\chb01_22_selected"  # 处理后数据根目录
    )

    # 选择验证模式：both（名称+相关性）/name/correlation
    validator.batch_validate(PROCESSED_ROOT, mode='both')