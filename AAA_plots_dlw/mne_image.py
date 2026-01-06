import mne
import numpy as np
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import cm

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

# ==========================================
# 1. 数据输入 (这里填入你表格中的真实结果)
# ==========================================
# 格式：'病人编号': ['通道对1', '通道对2', ...]
# 注意：请确保通道名称是大写的，且符合标准10-20系统 (如 T7, P7, FZ 等)
# 我根据你的截图提取了部分数据，请根据实际完整数据补充或修改
patient_data = {
    'chb01': ['FP2-F4', 'C4-P4'], 
    'chb02': ['P7-T7', 'FT9-FT10'],
    'chb03': ['F3-C3', 'P8-O2'],
    'chb04': ['FP2-F8', 'FT10-T8'],
    'chb05': ['P7-O1', 'F7-T7'],
    'chb06': ['T7-FT9', 'FT10-T8'],
    'chb07': ['P3-O1', 'F3-C3'],
    'chb08': ['F8-T8', 'FT10-T8'],
    'chb09': ['F7-T7', 'P8-O2'],
    'chb10': ['F7-T7', 'T7-FT9'], # 你的截图中 chb10 选择了这两个
    'chb11': ['FP1-F3', 'FP2-F4'],
    # chb12, 13, 15, 16 没数据，跳过
    'chb14': ['FZ-CZ'],
    'chb17': ['FZ-CZ', 'T7-FT9'],
    'chb18': ['CZ-PZ', 'F4-C4'],
    'chb19': ['C3-P3', 'F3-C3'],
    'chb20': ['P4-O2', 'P8-O2'],
    'chb21': ['P7-T7', 'F7-T7'],
    'chb22': ['FT9-FT10', 'F7-T7'],
    'chb23': ['P3-O1', 'T7-P7'],
    'chb24': ['F8-T8', 'T7-P7']
}

# ==========================================
# 2. 定义标准电极位置 (Standard Montage)
# ==========================================
# CHB-MIT 数据集常用的 10-20 系统电极列表
# 注意：MNE 标准 10-20 系统使用 Fp1/Fp2 (小写 p)，而不是 FP1/FP2
# 我们使用标准命名，并在数据处理时进行映射
standard_channels = [
    'Fp1', 'Fp2', 'F3', 'F4', 'C3', 'C4', 'P3', 'P4', 'O1', 'O2',
    'F7', 'F8', 'T7', 'T8', 'P7', 'P8', 'Fz', 'Cz', 'Pz', 'FT9', 'FT10'
]

# 创建通道名称映射：从数据中的名称映射到 MNE 标准名称
# 数据中使用: FP1, FP2, FZ, CZ, PZ
# MNE 标准使用: Fp1, Fp2, Fz, Cz, Pz
channel_mapping_to_mne = {
    'FP1': 'Fp1',
    'FP2': 'Fp2',
    'FZ': 'Fz',
    'CZ': 'Cz',
    'PZ': 'Pz',
}

# 创建反向映射：从 MNE 标准名称映射回数据中的名称
channel_mapping_from_mne = {v: k for k, v in channel_mapping_to_mne.items()}

# 创建一个虚拟的 MNE Info 对象，用于加载电极位置
montage = mne.channels.make_standard_montage('standard_1020')
info = mne.create_info(ch_names=standard_channels, sfreq=256, ch_types='eeg')

# 使用 on_missing='warn' 来处理可能缺失的通道（如 FT9, FT10 可能不在标准 10-20 中）
info.set_montage(montage, on_missing='warn')

# ==========================================
# 3. 绘图函数
# ==========================================

def calculate_weights(selected_pairs, all_channels, channel_mapping):
    """
    根据选中的通道对，计算每个单电极的权重。
    逻辑：如果选中 'FP2-F4'，则 FP2 和 F4 的权重都 +1。
    注意：需要将数据中的通道名称映射到 MNE 标准名称。
    """
    weights = {ch: 0.0 for ch in all_channels}
    
    for pair in selected_pairs:
        # 去除可能存在的引号或空格
        pair = pair.replace("'", "").replace("'", "").strip()
        
        if '-' in pair:
            e1, e2 = pair.split('-')
            e1, e2 = e1.strip(), e2.strip()
            
            # 将数据中的通道名称映射到 MNE 标准名称
            e1_mne = channel_mapping.get(e1, e1)
            e2_mne = channel_mapping.get(e2, e2)
            
            # 累加权重
            if e1_mne in weights: weights[e1_mne] += 1
            if e2_mne in weights: weights[e2_mne] += 1
            
    return np.array([weights[ch] for ch in all_channels])

def plot_all_patients(data, info):
    # 设置画布：根据病人数量计算行数，每行画6个（模仿原论文布局）
    n_patients = len(data)
    n_cols = 6
    n_rows = int(np.ceil(n_patients / n_cols))
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, n_rows * 2.5))
    axes = axes.flatten()
    
    # 颜色映射：使用 'jet' (蓝->红) 以匹配原论文风格
    cmap = 'jet' 
    
    for idx, (patient_id, pairs) in enumerate(data.items()):
        ax = axes[idx]
        
        # 1. 计算权重（需要传入通道映射）
        data_values = calculate_weights(pairs, info.ch_names, channel_mapping_to_mne)
        
        # 2. 绘制地形图
        # vmin, vmax 控制颜色的范围。如果不设置，会自动归一化。
        # 原论文中红色代表高权重，蓝色代表低权重。
        im, _ = mne.viz.plot_topomap(
            data_values, 
            info, 
            axes=ax, 
            show=False, 
            contours=0,         # 不显示等高线
            cmap=cmap, 
            sensors=False,      # 不显示具体的黑点位置(更像热力图)
            sphere=0.12,        # 头部圆球大小
            extrapolate='head', # 插值填满头部
            border='mean'       # 边界处理
        )
        
        # 3. 设置标题
        ax.set_title(patient_id, fontsize=12, fontweight='bold', pad=0)
    
    # 隐藏多余的子图
    for i in range(len(data), len(axes)):
        axes[i].axis('off')

    # 添加整体图表标题
    fig.suptitle('不同患者通道重要性分布地形图', fontsize=15, fontweight='bold', y=0.98)
    
    # 添加一个共用的 Colorbar
    # 调整位置 [left, bottom, width, height]
    cbar_ax = fig.add_axes([0.92, 0.15, 0.01, 0.7]) 
    norm = plt.Normalize(vmin=0, vmax=np.max([len(p) for p in data.values()])) # 粗略归一化
    cb = plt.colorbar(cm.ScalarMappable(norm=None, cmap=cmap), cax=cbar_ax)
    cb.set_label('通道重要性权重', fontsize=11)
    
    plt.tight_layout(rect=[0, 0, 0.9, 1]) # 给colorbar留出空间
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    images_dir = os.path.join(project_root, 'images')
    os.makedirs(images_dir, exist_ok=True)
    output_path = os.path.join(images_dir, 'mne_topomap_all_patients.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"图片已保存到: {output_path}")

# ==========================================
# 4. 执行绘图
# ==========================================
plot_all_patients(patient_data, info)