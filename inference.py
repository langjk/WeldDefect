
# inference.py
import torch
from model import get_unet_model, get_unetpp_model
from monai.transforms import (
    Compose, LoadImaged, Resized, ScaleIntensityd, EnsureChannelFirstd, ToTensord, Orientationd, CenterSpatialCropd
)
from monai.data import DataLoader, Dataset
from PIL import Image, ImageOps
import numpy as np
import matplotlib.pyplot as plt
import cv2
import numpy.ma as ma
from typing import List, Tuple

# 导入X射线分离算法
from xray_separation import conservative_with_separation, auto_invert_if_needed, fill_holes_in_foreground
# ==================== 配置参数 ====================
# 基本设置
MODEL_PATH = "weld_seg_unetpp.pth"
# IMAGE_PATH = "dataset/images/1.png"  # 1 15no 8
IMAGE_PATH = "dataset/converted_png/47.png"  # 备选图片
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# X射线前置处理设置
ENABLE_XRAY_PREPROCESSING = True   # 是否启用X射线前置处理
XRAY_MARGIN_RATIO = 0.05          # 裁剪边距比例（相对于检测到的前景区域）
SAVE_XRAY_STEPS = False           # 是否保存X射线处理步骤图片
XRAY_OUTPUT_DIR = "results/xray_preprocessing"  # X射线处理结果保存目录

# 滑动窗口设置
WINDOW_SIZE = 700           # 基础滑动窗口大小
OVERLAP_RATIO = 0.5         # 重叠率 (0.5 = 50%重叠)
ENABLE_COSINE_WEIGHT = False # 是否启用余弦权重矩阵（边缘权重低，中间高）

# 多级滑动窗口设置
ENABLE_MULTISCALE = False    # 是否启用多级滑动窗口
WINDOW_SIZE_RATIOS = [0.9, 0.7, 0.5, 0.3]  # 四级窗口尺寸比例：相对于图片最小边
SCALE_WEIGHTS = [1.3, 0.7, 2.0, 4.0]       # 各级权重

# 概率阈值设置
PROBABILITY_THRESHOLD = 0.7 # 概率图二值化阈值 (0-1)

# 后处理设置
MORPHOLOGY_KERNEL_SIZE = 5  # 形态学操作核大小
MIN_AREA_THRESHOLD = 80     # 最小连通区域面积阈值

# 合并前预处理设置
ENABLE_PRE_FILTER = True    # 是否在合并前对单个概率图进行连通域滤波
PRE_FILTER_THRESHOLD = 0.7 # 合并前连通域滤波的概率阈值
PRE_FILTER_MIN_AREA = 50    # 合并前连通域滤波的最小面积
PRE_FILTER_MAX_AREA = 4000  # 合并前连通域滤波的最大面积阈值(滤除过大连通域)

# 改进的两阶段滤除策略
ENABLE_TWO_STAGE_FILTER = True  # 是否启用两阶段滤除策略
SCALE_FILTER_THRESHOLD = 0.6    # 每个尺度拼接后的连通域滤波阈值
SCALE_FILTER_MIN_AREA = 100     # 每个尺度拼接后的最小连通域面积
SCALE_FILTER_MAX_AREA = 8000    # 每个尺度拼接后的最大连通域面积

# 图像预处理设置
ENABLE_CONTRAST_ENHANCEMENT = False  # 是否启用对比度增强
AUTO_DETECT_INVERT = True   # 是否自动检测图像反转需求
INVERT_IMAGE = False        # 手动设置是否反转图像 (当AUTO_DETECT_INVERT=False时生效)
WHITE_THRESHOLD = 100       # 白色像素判定阈值
WHITE_RATIO_THRESHOLD = 0.6 # 白色区域比例阈值，超过则反转

# 对比度增强参数 (当启用时)
CLAHE_CLIP_LIMIT = 3.0      # CLAHE限制对比度参数
PERCENTILE_LOW = 0.1        # 百分位拉伸低端百分位
PERCENTILE_HIGH = 99.9      # 百分位拉伸高端百分位
GAMMA_VALUE = 0.5           # 伽马校正值
SIGMOID_GAIN = 15           # S形曲线增益
SIGMOID_CUTOFF = 0.3        # S形曲线切点

# 可视化设置
OVERLAY_ALPHA = 0.5         # 叠加图层透明度

# 调试设置
ENABLE_DEBUG_WINDOWS = True # 是否显示每个尺度的滤波后概率图
DEBUG_WINDOWS_PER_SCALE = 5 # 每个尺度显示的窗口数量

def xray_preprocessing_with_crop(image_array: np.ndarray, margin_ratio: float = 0.05, 
                               save_steps: bool = False, output_dir: str = None) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """
    X射线前置处理：分离前景并裁剪到包含前景的最小矩形
    
    Args:
        image_array: 输入图像数组
        margin_ratio: 裁剪边距比例
        save_steps: 是否保存处理步骤
        output_dir: 步骤保存目录
        
    Returns:
        cropped_image: 裁剪后的图像
        crop_box: 裁剪区域坐标 (left, top, right, bottom)
    """
    print("\n开始X射线前置处理...")
    
    # 1. 使用保守分离算法获得前景mask
    foreground_mask = conservative_with_separation(image_array, output_dir if save_steps else None, save_steps)
    
    # 2. 找到前景的边界框
    # 找到所有非零像素的坐标
    nonzero_coords = np.nonzero(foreground_mask)
    
    if len(nonzero_coords[0]) == 0:
        print("警告: 未检测到前景，返回原始图像")
        return image_array, (0, 0, image_array.shape[1], image_array.shape[0])
    
    # 计算边界框
    top = np.min(nonzero_coords[0])
    bottom = np.max(nonzero_coords[0])
    left = np.min(nonzero_coords[1])
    right = np.max(nonzero_coords[1])
    
    # 添加边距
    h, w = image_array.shape
    margin_h = int((bottom - top) * margin_ratio)
    margin_w = int((right - left) * margin_ratio)
    
    # 确保边距不超出图像边界
    final_top = max(0, top - margin_h)
    final_bottom = min(h - 1, bottom + margin_h)
    final_left = max(0, left - margin_w)
    final_right = min(w - 1, right + margin_w)
    
    # 3. 裁剪图像
    cropped_image = image_array[final_top:final_bottom+1, final_left:final_right+1]
    
    # 4. 统计信息
    original_size = h * w
    cropped_size = cropped_image.shape[0] * cropped_image.shape[1]
    compression_ratio = cropped_size / original_size
    
    print(f"前景边界框: ({left}, {top}) -> ({right}, {bottom})")
    print(f"添加边距后: ({final_left}, {final_top}) -> ({final_right}, {final_bottom})")
    print(f"原始图像尺寸: {w} x {h}")
    print(f"裁剪后尺寸: {cropped_image.shape[1]} x {cropped_image.shape[0]}")
    print(f"压缩比: {compression_ratio:.2%} (减少了 {1-compression_ratio:.1%} 的计算量)")
    
    # 5. 保存裁剪结果（如果需要）
    if save_steps and output_dir:
        from pathlib import Path
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True, parents=True)
        
        # 保存裁剪后的图像
        cv2.imwrite(str(output_path / "cropped_image.png"), cropped_image)
        
        # 保存边界框可视化
        bbox_vis = image_array.copy()
        if len(bbox_vis.shape) == 2:
            bbox_vis = cv2.cvtColor(bbox_vis, cv2.COLOR_GRAY2BGR)
        
        # 绘制检测到的边界框（红色）
        cv2.rectangle(bbox_vis, (left, top), (right, bottom), (0, 0, 255), 2)
        # 绘制最终裁剪框（绿色）
        cv2.rectangle(bbox_vis, (final_left, final_top), (final_right, final_bottom), (0, 255, 0), 2)
        
        cv2.imwrite(str(output_path / "bbox_visualization.png"), bbox_vis)
        print(f"X射线处理结果已保存到: {output_dir}")
    
    return cropped_image, (final_left, final_top, final_right, final_bottom)

def restore_mask_to_original_size(mask: np.ndarray, crop_box: Tuple[int, int, int, int], 
                                 original_shape: Tuple[int, int]) -> np.ndarray:
    """
    将裁剪图像上的检测mask恢复到原始图像尺寸
    
    Args:
        mask: 在裁剪图像上的检测mask
        crop_box: 裁剪区域 (left, top, right, bottom)
        original_shape: 原始图像尺寸 (height, width)
        
    Returns:
        full_mask: 恢复到原始尺寸的mask
    """
    left, top, right, bottom = crop_box
    original_h, original_w = original_shape
    
    # 创建原始尺寸的空mask
    full_mask = np.zeros((original_h, original_w), dtype=mask.dtype)
    
    # 将裁剪后的mask放回对应位置
    crop_h, crop_w = mask.shape
    end_y = min(top + crop_h, original_h)
    end_x = min(left + crop_w, original_w)
    
    # 确保不超出边界
    actual_crop_h = end_y - top
    actual_crop_w = end_x - left
    
    full_mask[top:end_y, left:end_x] = mask[:actual_crop_h, :actual_crop_w]
    
    print(f"检测结果已恢复到原始图像尺寸: {original_w} x {original_h}")
    return full_mask

def calculate_window_sizes(image_shape: Tuple[int, int], size_ratios: List[float] = [0.9, 0.7, 0.5, 0.3]) -> List[int]:
    """
    根据图片尺寸和比例计算实际的窗口大小
    """
    h, w = image_shape
    min_dimension = min(h, w)  # 取最小边作为基准
    
    window_sizes = []
    for ratio in size_ratios:
        size = int(min_dimension * ratio)
        # 确保窗口大小至少为64，且为8的倍数（便于处理）
        size = max(64, (size // 8) * 8)
        window_sizes.append(size)
    
    return window_sizes

def generate_sliding_windows(image_shape: Tuple[int, int], window_size: int = 512, overlap_ratio: float = 0.5) -> List[Tuple[int, int, int, int]]:
    """
    生成滑动窗口坐标列表，确保完全覆盖图像
    返回: [(start_h, end_h, start_w, end_w), ...]
    """
    h, w = image_shape
    step = int(window_size * (1 - overlap_ratio))
    windows = []
    
    # 计算高度方向的滑窗位置
    h_positions = []
    start_h = 0
    while start_h < h:
        end_h = min(start_h + window_size, h)
        h_positions.append((start_h, end_h))
        if end_h == h:  # 已经到达边界
            break
        start_h += step
    
    # 如果最后一个窗口没有完全覆盖到底部边界，添加一个底部对齐的窗口
    if h_positions[-1][1] < h:
        h_positions.append((max(0, h - window_size), h))
    
    # 计算宽度方向的滑窗位置
    w_positions = []
    start_w = 0
    while start_w < w:
        end_w = min(start_w + window_size, w)
        w_positions.append((start_w, end_w))
        if end_w == w:  # 已经到达边界
            break
        start_w += step
    
    # 如果最后一个窗口没有完全覆盖到右边界，添加一个右边对齐的窗口
    if w_positions[-1][1] < w:
        w_positions.append((max(0, w - window_size), w))
    
    # 生成所有窗口组合
    for start_h, end_h in h_positions:
        for start_w, end_w in w_positions:
            # 确保窗口不超出图像边界
            if start_h >= 0 and start_w >= 0:
                windows.append((start_h, end_h, start_w, end_w))
    
    return list(set(windows))  # 去重

def select_center_windows(windows: List[Tuple[int, int, int, int]], image_shape: Tuple[int, int], num_windows: int = 5) -> List[int]:
    """
    选择靠近图像中心的窗口索引
    """
    img_center_h, img_center_w = image_shape[0] // 2, image_shape[1] // 2
    
    # 计算每个窗口中心到图像中心的距离
    window_distances = []
    for i, (start_h, end_h, start_w, end_w) in enumerate(windows):
        window_center_h = (start_h + end_h) // 2
        window_center_w = (start_w + end_w) // 2
        distance = np.sqrt((window_center_h - img_center_h)**2 + (window_center_w - img_center_w)**2)
        window_distances.append((i, distance))
    
    # 按距离排序，选择最近的几个
    window_distances.sort(key=lambda x: x[1])
    selected_indices = [idx for idx, _ in window_distances[:num_windows]]
    
    return selected_indices

def should_invert_image(image_array: np.ndarray, white_threshold: int = 200, white_ratio_threshold: float = 0.6) -> bool:
    """
    判断图像是否需要反转
    如果白色区域占比过多，则需要反转
    """
    # 计算白色像素的比例
    white_pixels = np.sum(image_array >= white_threshold)
    total_pixels = image_array.size
    white_ratio = white_pixels / total_pixels
    
    print(f"图像亮度分析:")
    print(f"- 像素值范围: {image_array.min()} - {image_array.max()}")
    print(f"- 平均亮度: {image_array.mean():.1f}")
    print(f"- 白色像素(>={white_threshold})比例: {white_ratio:.3f}")
    print(f"- 白色区域阈值: {white_ratio_threshold}")
    
    should_invert = white_ratio > white_ratio_threshold
    
    if should_invert:
        print(f"-> 检测到白色区域过多，自动启用图像反转")
    else:
        print(f"-> 白色区域适中，保持原始图像")
    
    return should_invert

def filter_probability_map(prob_map: np.ndarray, threshold: float = 0.5, min_area: int = 20, max_area: int = None) -> np.ndarray:
    """
    对概率图进行连通域滤波，支持最小和最大面积阈值
    Args:
        prob_map: 输入概率图
        threshold: 二值化阈值
        min_area: 最小连通域面积阈值
        max_area: 最大连通域面积阈值，None表示不限制
    """
    # 二值化
    binary_mask = (prob_map > threshold).astype(np.uint8)
    
    # 连通组件分析
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary_mask, connectivity=8)
    
    # 创建滤波后的掩码
    filtered_mask = np.zeros_like(binary_mask)
    
    # 保留面积在指定范围内的连通区域
    for i in range(1, num_labels):  # 跳过背景(label=0)
        area = stats[i, cv2.CC_STAT_AREA]
        # 检查最小面积阈值
        if area >= min_area:
            # 检查最大面积阈值
            if max_area is None or area <= max_area:
                filtered_mask[labels == i] = 1
    
    # 将滤波结果应用到原概率图
    filtered_prob = prob_map * filtered_mask.astype(np.float32)
    
    return filtered_prob

def show_debug_windows(all_scale_debug_data):
    """
    显示每个尺度的滤波前后对比
    """
    print(f"\n显示调试窗口: 每个尺度的滤波前后对比")
    
    num_scales = len(all_scale_debug_data)
    if num_scales == 0:
        return
    
    # 为每个尺度创建一个图
    for scale_info in all_scale_debug_data:
        scale = scale_info['scale']
        window_size = scale_info['window_size']
        weight = scale_info['weight']
        debug_data = scale_info['debug_data']
        
        num_windows = len(debug_data['original_patches'])
        if num_windows == 0:
            continue
            
        fig, axes = plt.subplots(2, num_windows, figsize=(num_windows*3, 6))
        if num_windows == 1:
            axes = axes.reshape(2, 1)
        
        fig.suptitle(f"尺度{scale}: 窗口大小{window_size}x{window_size}, 权重{weight}")
        
        for i in range(num_windows):
            # 滤波前
            axes[0, i].imshow(debug_data['original_patches'][i], cmap='hot', origin='upper')
            axes[0, i].set_title(f"滤波前 - 窗口{debug_data['window_indices'][i]}")
            axes[0, i].axis('off')
            
            # 滤波后
            axes[1, i].imshow(debug_data['filtered_patches'][i], cmap='hot', origin='upper')
            axes[1, i].set_title(f"滤波后 - 窗口{debug_data['window_indices'][i]}")
            axes[1, i].axis('off')
        
        plt.tight_layout()
        plt.show()

def make_cosine_weight(h: int, w: int) -> np.ndarray:
    """
    生成余弦权重矩阵，边缘权重低，中间高
    """
    wy = (1 - np.cos(np.linspace(0, np.pi, h))).astype(np.float32) / 2.0
    wx = (1 - np.cos(np.linspace(0, np.pi, w))).astype(np.float32) / 2.0
    return np.outer(wy, wx)  # h x w

def merge_probability_maps(prob_maps: List[np.ndarray], positions: List[Tuple[int, int, int, int]], 
                          output_shape: Tuple[int, int]) -> np.ndarray:
    """
    合并多个概率图，处理重叠区域
    """
    merged_prob = np.zeros(output_shape, dtype=np.float32)
    weight_map = np.zeros(output_shape, dtype=np.float32)
    
    print(f"开始合并 {len(prob_maps)} 个概率图到尺寸 {output_shape}")
    weight_strategy = "余弦权重" if ENABLE_COSINE_WEIGHT else "均匀权重"
    print(f"使用权重策略: {weight_strategy}")
    
    # 调试：保存单个概率图在全图中的位置
    debug_individual_maps = []
    
    for i, (prob_map, (start_h, end_h, start_w, end_w)) in enumerate(zip(prob_maps, positions)):
        # 确保概率图尺寸与窗口尺寸匹配
        expected_h, expected_w = end_h - start_h, end_w - start_w
        current_h, current_w = prob_map.shape
        
        print(f"窗口{i}: 位置({start_h}:{end_h}, {start_w}:{end_w}), 期望尺寸({expected_h}x{expected_w}), 实际尺寸({current_h}x{current_w})")
        
        # 如果尺寸不匹配，调整概率图大小
        if current_h != expected_h or current_w != expected_w:
            prob_map = cv2.resize(prob_map, (expected_w, expected_h), interpolation=cv2.INTER_LINEAR)
            print(f"  调整后尺寸: {prob_map.shape}")
        
        # 根据配置生成权重矩阵
        if ENABLE_COSINE_WEIGHT:
            weight_full = make_cosine_weight(expected_h, expected_w)
        else:
            weight_full = np.ones((expected_h, expected_w), dtype=np.float32)  # 均匀权重
        
        # 确保不超出边界
        actual_end_h = min(start_h + expected_h, output_shape[0])
        actual_end_w = min(start_w + expected_w, output_shape[1])
        actual_h = actual_end_h - start_h
        actual_w = actual_end_w - start_w
        
        print(f"  实际放置区域: ({start_h}:{actual_end_h}, {start_w}:{actual_end_w}), 实际尺寸: {actual_h}x{actual_w}")
        
        # 调试：创建单个概率图在全图中的位置
        if i < 3:  # 只保存前3个用于调试
            single_map = np.zeros(output_shape, dtype=np.float32)
            single_map[start_h:actual_end_h, start_w:actual_end_w] = prob_map[:actual_h, :actual_w]
            debug_individual_maps.append(single_map)
        
        merged_prob[start_h:actual_end_h, start_w:actual_end_w] += prob_map[:actual_h, :actual_w] * weight_full[:actual_h, :actual_w]
        weight_map[start_h:actual_end_h, start_w:actual_end_w] += weight_full[:actual_h, :actual_w]
    
    # 避免除零
    weight_map[weight_map == 0] = 1
    merged_prob = merged_prob / weight_map
    return merged_prob

def sliding_window_inference(model, image_array: np.ndarray, window_size: int = 512, 
                           overlap_ratio: float = 0.5, threshold: float = 0.8) -> Tuple[np.ndarray, np.ndarray]:
    """
    滑动窗口推理主函数
    返回: (merged_probability_map, binary_mask)
    """
    original_shape = image_array.shape[:2]
    windows = generate_sliding_windows(original_shape, window_size, overlap_ratio)
    
    prob_maps = []
    positions = []
    
    print(f"生成 {len(windows)} 个滑动窗口 (窗口大小:{window_size}, 重叠率:{overlap_ratio*100:.0f}%)")
    
    # 选择调试窗口（靠近中心的）
    if ENABLE_DEBUG_WINDOWS:
        debug_indices = select_center_windows(windows, original_shape, DEBUG_WINDOWS_PER_SCALE)
        print(f"选择了 {len(debug_indices)} 个中心窗口用于调试显示")
    
    # 用于保存调试数据
    debug_data = {
        'original_patches': [],
        'filtered_patches': [],
        'positions': [],
        'window_indices': []
    }
    
    for i, (start_h, end_h, start_w, end_w) in enumerate(windows):
        window_h, window_w = end_h - start_h, end_w - start_w
        print(f"处理窗口 {i+1}/{len(windows)}: ({start_h}:{end_h}, {start_w}:{end_w}), 尺寸: {window_h}x{window_w}")
        
        # 裁剪窗口
        window_img = image_array[start_h:end_h, start_w:end_w]
        
        # 如果窗口小于期望尺寸，进行填充
        if window_img.shape[0] < window_size or window_img.shape[1] < window_size:
            padded_img = np.zeros((window_size, window_size), dtype=window_img.dtype)
            padded_img[:window_img.shape[0], :window_img.shape[1]] = window_img
            window_img = padded_img
        
        # 保存临时窗口文件
        temp_path = f"results/temp_files/temp_window_{i}.png"
        Image.fromarray(window_img).save(temp_path)
        
        # 准备数据
        test_data = [{"image": temp_path}]
        transforms = Compose([
            LoadImaged(keys=["image"], image_only=False),
            EnsureChannelFirstd(keys=["image"]),
            ScaleIntensityd(keys=["image"]),
            Resized(keys=["image"], spatial_size=(512, 512)),
            ToTensord(keys=["image"]),
        ])
        
        dataset = Dataset(data=test_data, transform=transforms)
        loader = DataLoader(dataset, batch_size=1)
        
        # 推理
        with torch.no_grad():
            for batch in loader:
                image_tensor = batch["image"].to(DEVICE)
                output = model(image_tensor)
                
                # 处理模型可能输出的多个结果（UNet++的情况）
                if isinstance(output, list):
                    output = output[0]  # 取第一个输出
                
                pred = torch.sigmoid(output).squeeze().cpu().numpy()
                
                # 先转置概率图，再调整尺寸
                pred_transposed = pred.T
                
                # 调整概率图回到实际窗口大小
                actual_h, actual_w = end_h - start_h, end_w - start_w
                if actual_h != window_size or actual_w != window_size:
                    # 注意：cv2.resize的参数顺序是(width, height)
                    pred_resized = cv2.resize(pred_transposed, (actual_w, actual_h), interpolation=cv2.INTER_LINEAR)
                else:
                    pred_resized = pred_transposed
                
                # 合并前预处理：连通域滤波（包含大面积滤除）
                if ENABLE_PRE_FILTER:
                    pred_filtered = filter_probability_map(
                        pred_resized, 
                        threshold=PRE_FILTER_THRESHOLD, 
                        min_area=PRE_FILTER_MIN_AREA,
                        max_area=PRE_FILTER_MAX_AREA
                    )
                    prob_maps.append(pred_filtered)
                    
                    # 收集调试数据
                    if ENABLE_DEBUG_WINDOWS and i in debug_indices:
                        debug_data['original_patches'].append(pred_resized.copy())
                        debug_data['filtered_patches'].append(pred_filtered.copy())
                        debug_data['positions'].append((start_h, end_h, start_w, end_w))
                        debug_data['window_indices'].append(i)
                else:
                    prob_maps.append(pred_resized)
                
                positions.append((start_h, end_h, start_w, end_w))
        
        # 清理临时文件
        import os
        if os.path.exists(temp_path):
            os.remove(temp_path)
    
    print(f"滑动窗口推理完成，处理了 {len(prob_maps)} 个窗口")
    if ENABLE_PRE_FILTER:
        print(f"  - 已启用合并前连通域滤波 (阈值:{PRE_FILTER_THRESHOLD}, 最小面积:{PRE_FILTER_MIN_AREA}, 最大面积:{PRE_FILTER_MAX_AREA})")
    
    # 合并概率图
    merged_prob = merge_probability_maps(prob_maps, positions, original_shape)
    
    # 应用阈值
    binary_mask = (merged_prob > threshold).astype(np.uint8)
    
    # 如果启用调试，返回调试数据
    if ENABLE_DEBUG_WINDOWS and len(debug_data['original_patches']) > 0:
        return merged_prob, binary_mask, debug_data
    else:
        return merged_prob, binary_mask

def multiscale_sliding_window_inference_two_stage(model, image_array: np.ndarray, size_ratios: List[float] = [0.9, 0.7, 0.5, 0.3],
                                                overlap_ratio: float = 0.5, threshold: float = 0.8,
                                                scale_weights: List[float] = [1.0, 1.2, 1.5, 2.0]) -> Tuple[np.ndarray, np.ndarray]:
    """
    改进的两阶段多尺度滑动窗口推理
    第一阶段：每个尺度的滑窗先拼接成完整图像，然后进行连通域滤除
    第二阶段：将四个已滤除的完整图像按权重叠加
    """
    original_shape = image_array.shape[:2]
    
    # 根据图片尺寸动态计算窗口大小
    window_sizes = calculate_window_sizes(original_shape, size_ratios)
    
    print(f"开始改进的两阶段多尺度滑动窗口推理，共 {len(window_sizes)} 个尺度")
    print(f"图片尺寸: {original_shape}")
    print(f"窗口比例: {size_ratios}")
    print(f"窗口尺寸: {window_sizes}")
    print(f"对应权重: {scale_weights}")
    
    # 存储每个尺度拼接并滤除后的概率图
    scale_filtered_maps = []
    
    # 第一阶段：每个尺度单独处理
    for i, (window_size, scale_weight) in enumerate(zip(window_sizes, scale_weights)):
        print(f"\n=== 第一阶段 - 尺度 {i+1}/{len(window_sizes)}: 窗口大小 {window_size}, 权重 {scale_weight} ===")
        
        # 对当前尺度进行滑动窗口推理并拼接
        result = sliding_window_inference(
            model=model,
            image_array=image_array,
            window_size=window_size,
            overlap_ratio=overlap_ratio,
            threshold=threshold
        )
        
        # 处理返回结果（可能包含调试数据）
        if len(result) == 3:  # 包含调试数据
            scale_merged_prob, _, _ = result
        else:  # 只有基本结果
            scale_merged_prob, _ = result
        
        print(f"尺度 {i+1} 拼接完成，概率值范围: {scale_merged_prob.min():.3f} - {scale_merged_prob.max():.3f}")
        
        # 对当前尺度的完整拼接图进行连通域滤除
        if ENABLE_TWO_STAGE_FILTER:
            scale_filtered = filter_probability_map(
                scale_merged_prob,
                threshold=SCALE_FILTER_THRESHOLD,
                min_area=SCALE_FILTER_MIN_AREA,
                max_area=SCALE_FILTER_MAX_AREA
            )
            print(f"尺度 {i+1} 滤除后概率值范围: {scale_filtered.min():.3f} - {scale_filtered.max():.3f}")
            scale_filtered_maps.append(scale_filtered)
        else:
            scale_filtered_maps.append(scale_merged_prob)
    
    # 第二阶段：将已滤除的尺度图像按权重叠加
    print(f"\n=== 第二阶段 - 多尺度加权叠加 ===")
    final_merged_prob = np.zeros(original_shape, dtype=np.float32)
    final_weight_sum = 0
    
    for i, (scale_filtered, scale_weight) in enumerate(zip(scale_filtered_maps, scale_weights)):
        final_merged_prob += scale_filtered * scale_weight
        final_weight_sum += scale_weight
        print(f"叠加尺度 {i+1}, 权重: {scale_weight}")
    
    # 归一化
    final_merged_prob = final_merged_prob / final_weight_sum
    print(f"\n两阶段处理完成，最终概率值范围: {final_merged_prob.min():.3f} - {final_merged_prob.max():.3f}")
    
    # 应用阈值
    binary_mask = (final_merged_prob > threshold).astype(np.uint8)
    
    return final_merged_prob, binary_mask, scale_filtered_maps

def multiscale_sliding_window_inference(model, image_array: np.ndarray, size_ratios: List[float] = [0.9, 0.7, 0.5, 0.3],
                                      overlap_ratio: float = 0.5, threshold: float = 0.8,
                                      scale_weights: List[float] = [1.0, 1.2, 1.5, 2.0]) -> Tuple[np.ndarray, np.ndarray]:
    """
    多级滑动窗口推理
    """
    original_shape = image_array.shape[:2]
    final_merged_prob = np.zeros(original_shape, dtype=np.float32)
    final_weight_map = np.zeros(original_shape, dtype=np.float32)
    
    # 根据图片尺寸动态计算窗口大小
    window_sizes = calculate_window_sizes(original_shape, size_ratios)
    
    print(f"开始多级滑动窗口推理，共 {len(window_sizes)} 个尺度")
    print(f"图片尺寸: {original_shape}")
    print(f"窗口比例: {size_ratios}")
    print(f"窗口尺寸: {window_sizes}")
    print(f"对应权重: {scale_weights}")
    if ENABLE_PRE_FILTER:
        print(f"已启用合并前连通域滤波 (阈值:{PRE_FILTER_THRESHOLD}, 最小面积:{PRE_FILTER_MIN_AREA}, 最大面积:{PRE_FILTER_MAX_AREA})")
    
    # 收集所有尺度的调试数据
    all_scale_debug_data = []
    
    for i, (window_size, scale_weight) in enumerate(zip(window_sizes, scale_weights)):
        print(f"\n=== 尺度 {i+1}/{len(window_sizes)}: 窗口大小 {window_size}, 权重 {scale_weight} ===")
        
        # 对当前尺度进行滑动窗口推理
        result = sliding_window_inference(
            model=model,
            image_array=image_array,
            window_size=window_size,
            overlap_ratio=overlap_ratio,
            threshold=threshold
        )
        
        # 处理返回结果（可能包含调试数据）
        if len(result) == 3:  # 包含调试数据
            scale_merged_prob, _, debug_data = result
            all_scale_debug_data.append({
                'scale': i+1,
                'window_size': window_size,
                'weight': scale_weight,
                'debug_data': debug_data
            })
        else:  # 只有基本结果
            scale_merged_prob, _ = result
        
        # 加权累加到最终结果
        final_merged_prob += scale_merged_prob * scale_weight
        final_weight_map += scale_weight
        
        print(f"尺度 {i+1} 完成，概率值范围: {scale_merged_prob.min():.3f} - {scale_merged_prob.max():.3f}")
    
    # 显示调试数据
    if ENABLE_DEBUG_WINDOWS and all_scale_debug_data:
        show_debug_windows(all_scale_debug_data)
    
    # 归一化
    final_weight_map[final_weight_map == 0] = 1
    final_merged_prob = final_merged_prob / final_weight_map
    
    print(f"\n多级合并完成，最终概率值范围: {final_merged_prob.min():.3f} - {final_merged_prob.max():.3f}")
    
    # 应用阈值
    binary_mask = (final_merged_prob > threshold).astype(np.uint8)
    
    return final_merged_prob, binary_mask

def enhance_contrast(image_array: np.ndarray, clip_limit: float = 2.0) -> np.ndarray:
    """
    增强图像对比度
    """
    # 方法1: CLAHE (限制对比度自适应直方图均衡化)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8,8))
    enhanced = clahe.apply(image_array.astype(np.uint8))
    
    return enhanced

def enhance_contrast_percentile(image_array: np.ndarray, low_percentile: float = 0.5, high_percentile: float = 99.5) -> np.ndarray:
    """
    使用百分位数拉伸对比度
    """
    # 计算百分位数
    low_val = np.percentile(image_array, low_percentile)
    high_val = np.percentile(image_array, high_percentile)
    
    # 线性拉伸到0-255
    stretched = np.clip((image_array - low_val) / (high_val - low_val) * 255, 0, 255)
    
    return stretched.astype(np.uint8)

def enhance_contrast_gamma(image_array: np.ndarray, gamma: float = 0.5) -> np.ndarray:
    """
    伽马校正增强对比度
    gamma < 1: 增强暗部对比度
    gamma > 1: 增强亮部对比度
    """
    # 归一化到0-1
    normalized = image_array.astype(np.float32) / 255.0
    # 伽马校正
    gamma_corrected = np.power(normalized, gamma)
    # 转回0-255
    return (gamma_corrected * 255).astype(np.uint8)

def enhance_contrast_sigmoid(image_array: np.ndarray, gain: float = 10, cutoff: float = 0.5) -> np.ndarray:
    """
    S形曲线增强对比度
    """
    # 归一化到0-1
    normalized = image_array.astype(np.float32) / 255.0
    # S形变换
    sigmoid = 1 / (1 + np.exp(-gain * (normalized - cutoff)))
    # 重新归一化到0-255
    return (sigmoid * 255).astype(np.uint8)

def enhance_contrast_aggressive(image_array: np.ndarray) -> np.ndarray:
    """
    激进的黑白对比增强
    """
    # 1. 先做百分位拉伸
    stretched = enhance_contrast_percentile(image_array, 0.1, 99.9)
    
    # 2. 再做伽马校正增强暗部
    gamma_enhanced = enhance_contrast_gamma(stretched, gamma=0.6)
    
    # 3. 最后用S形曲线进一步增强对比度
    final_enhanced = enhance_contrast_sigmoid(gamma_enhanced, gain=15, cutoff=0.4)
    
    return final_enhanced

# 加载灰度图 & 保存为临时文件（PIL） → 确保单通道
img = Image.open(IMAGE_PATH).convert("L")

# 自动检测是否需要反转图像
img_array_temp = np.array(img)
if AUTO_DETECT_INVERT:
    need_invert = should_invert_image(img_array_temp, WHITE_THRESHOLD, WHITE_RATIO_THRESHOLD)
    if need_invert:
        img = ImageOps.invert(img)
        print("已自动反转图像")
else:
    if INVERT_IMAGE:
        img = ImageOps.invert(img)
        print("手动反转图像")

# 对比度增强
img_array = np.array(img)
print(f"原始图像像素值范围: {img_array.min()} - {img_array.max()}")

# 尝试多种对比度增强方法
enhanced_clahe = enhance_contrast(img_array, clip_limit=CLAHE_CLIP_LIMIT)
enhanced_percentile = enhance_contrast_percentile(img_array, PERCENTILE_LOW, PERCENTILE_HIGH)
enhanced_gamma = enhance_contrast_gamma(img_array, gamma=GAMMA_VALUE)
enhanced_sigmoid = enhance_contrast_sigmoid(img_array, gain=SIGMOID_GAIN, cutoff=SIGMOID_CUTOFF)
enhanced_aggressive = enhance_contrast_aggressive(img_array)

print(f"CLAHE增强后像素值范围: {enhanced_clahe.min()} - {enhanced_clahe.max()}")
print(f"百分位拉伸后像素值范围: {enhanced_percentile.min()} - {enhanced_percentile.max()}")
print(f"伽马校正后像素值范围: {enhanced_gamma.min()} - {enhanced_gamma.max()}")
print(f"S形曲线后像素值范围: {enhanced_sigmoid.min()} - {enhanced_sigmoid.max()}")
print(f"激进增强后像素值范围: {enhanced_aggressive.min()} - {enhanced_aggressive.max()}")

# 根据配置选择是否使用对比度增强
temp_image_path = "results/temp_files/temp_gray_image.png"
if ENABLE_CONTRAST_ENHANCEMENT:
    enhanced_img = Image.fromarray(enhanced_aggressive)
    enhanced_img.save(temp_image_path)
    print("使用对比度增强图像")
else:
    img.save(temp_image_path)
    print("使用原始图像")

# 加载模型
if "unetpp" in MODEL_PATH:
    model = get_unetpp_model().to(DEVICE)
    print("使用 UNet++ 模型")
else:
    model = get_unet_model().to(DEVICE)
    print("使用 UNet 模型")

model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.eval()

# 读取原始图像作为numpy数组
original_img = np.array(Image.open(temp_image_path))
original_shape = original_img.shape  # 保存原始尺寸用于后续恢复
print(f"原始图像尺寸: {original_img.shape}")

# X射线前置处理：裁剪到包含前景的区域
crop_box = None
if ENABLE_XRAY_PREPROCESSING:
    original_img, crop_box = xray_preprocessing_with_crop(
        original_img, 
        margin_ratio=XRAY_MARGIN_RATIO,
        save_steps=SAVE_XRAY_STEPS,
        output_dir=XRAY_OUTPUT_DIR if SAVE_XRAY_STEPS else None
    )
    print(f"X射线前置处理后图像尺寸: {original_img.shape}")
else:
    print("跳过X射线前置处理，使用完整图像")

# 使用滑动窗口推理
if ENABLE_MULTISCALE:
    if ENABLE_TWO_STAGE_FILTER:
        merged_prob, binary_mask, scale_filtered_maps = multiscale_sliding_window_inference_two_stage(
            model=model,
            image_array=original_img,
            size_ratios=WINDOW_SIZE_RATIOS,
            overlap_ratio=OVERLAP_RATIO,
            threshold=PROBABILITY_THRESHOLD,
            scale_weights=SCALE_WEIGHTS
        )
    else:
        merged_prob, binary_mask = multiscale_sliding_window_inference(
            model=model,
            image_array=original_img,
            size_ratios=WINDOW_SIZE_RATIOS,
            overlap_ratio=OVERLAP_RATIO,
            threshold=PROBABILITY_THRESHOLD,
            scale_weights=SCALE_WEIGHTS
        )
        scale_filtered_maps = None  # 标准模式没有单独的尺度图
else:
    # 处理可能的2个或3个返回值
    result = sliding_window_inference(
        model=model, 
        image_array=original_img, 
        window_size=WINDOW_SIZE, 
        overlap_ratio=OVERLAP_RATIO, 
        threshold=PROBABILITY_THRESHOLD
    )
    
    if len(result) == 3:  # 包含调试数据
        merged_prob, binary_mask, debug_data = result
    else:  # 只有基本结果
        merged_prob, binary_mask = result
        
    scale_filtered_maps = None  # 单尺度模式没有单独的尺度图

# 不需要转置，因为概率图已经在合并前转置过了
corrected_mask = binary_mask
corrected_mask = (corrected_mask * 255).astype(np.uint8)

# 改进的形态学处理 - 使用更大的核
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (MORPHOLOGY_KERNEL_SIZE, MORPHOLOGY_KERNEL_SIZE))

# 先闭运算填充空洞，再开运算去除噪声
closed_mask = cv2.morphologyEx(corrected_mask, cv2.MORPH_CLOSE, kernel)
opened_mask = cv2.morphologyEx(closed_mask, cv2.MORPH_OPEN, kernel)

final_mask = opened_mask

# 使用 connectedComponentsWithStats 进行连通区域分析
num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(final_mask.astype(np.uint8), connectivity=8)

# 增加最小区域面积阈值以过滤更多噪声
for i in range(1, num_labels):  # 从1开始，跳过背景（标签0）
    if stats[i, cv2.CC_STAT_AREA] < MIN_AREA_THRESHOLD:
        final_mask[labels == i] = 0  # 将面积小于阈值的区域设为0

# 如果使用了X射线前置处理，将结果恢复到原始图像尺寸
if ENABLE_XRAY_PREPROCESSING and crop_box is not None:
    print("\n恢复检测结果到原始图像尺寸...")
    final_mask = restore_mask_to_original_size(final_mask, crop_box, original_shape[:2])
    merged_prob = restore_mask_to_original_size((merged_prob * 255).astype(np.uint8), crop_box, original_shape[:2]) / 255.0

# 概率图用于可视化（已经转置过了）
prob_map = (merged_prob * 255).astype(np.uint8)

# ================= 第一次显示：四个尺度的滤波结果 ==================
if ENABLE_TWO_STAGE_FILTER and scale_filtered_maps is not None:
    print("\n显示各尺度拼接并滤波后的结果...")
    plt.figure(figsize=(20, 5))
    
    # 重新计算窗口大小用于显示
    display_window_sizes = calculate_window_sizes(original_img.shape[:2], WINDOW_SIZE_RATIOS)
    
    for i, (scale_map, window_size, ratio) in enumerate(zip(scale_filtered_maps, display_window_sizes, WINDOW_SIZE_RATIOS)):
        plt.subplot(1, 4, i+1)
        scale_display = (scale_map * 255).astype(np.uint8)
        plt.imshow(scale_display, cmap="hot", origin='upper')
        plt.title(f"尺度 {i+1}: {window_size}×{window_size}\n({ratio*100:.0f}% 图片尺寸)")
        plt.axis("off")
        plt.colorbar()
    
    plt.suptitle("四个尺度的拼接并滤波后结果（准备叠加前）", fontsize=16)
    plt.tight_layout()
    plt.show()

# ================= 第二次显示：最终结果 ==================
print("\n显示最终叠加结果...")
plt.figure(figsize=(12, 6))

# 左侧：概率图
plt.subplot(1, 2, 1)
plt.imshow(prob_map, cmap="hot", origin='upper')
if ENABLE_MULTISCALE and ENABLE_TWO_STAGE_FILTER:
    title = f"最终叠加概率图\n(两阶段多尺度: {WINDOW_SIZE_RATIOS})"
elif ENABLE_MULTISCALE:
    title = f"最终叠加概率图\n(标准多尺度: {WINDOW_SIZE_RATIOS})"
else:
    title = "概率图"
plt.title(title)
plt.axis("off")
plt.colorbar()

# 右侧：概率叠加到原图
# 需要使用原始完整尺寸的图像进行叠加
if ENABLE_XRAY_PREPROCESSING and crop_box is not None:
    # 如果使用了前置处理，需要重新加载原始完整图像
    display_image = np.array(Image.open(IMAGE_PATH).convert("L"))
    if AUTO_DETECT_INVERT and need_invert:
        display_image = 255 - display_image
    print(f"使用原始完整图像进行叠加显示: {display_image.shape}")
else:
    display_image = original_img
    print(f"使用处理后图像进行叠加显示: {display_image.shape}")

# 确保overlay和display_image尺寸匹配
overlay = np.zeros((final_mask.shape[0], final_mask.shape[1], 4), dtype=np.float32)
overlay[..., 0] = 1.0
overlay[..., 1] = 0.0
overlay[..., 2] = 0.0
overlay[..., 3] = OVERLAY_ALPHA * (final_mask.astype(np.float32) / 255.0)

plt.subplot(1, 2, 2)
plt.imshow(display_image, cmap="gray", origin='upper')
plt.imshow(overlay, interpolation="none", origin='upper')
plt.title("检测结果叠加到原图")
plt.axis("off")

# 验证尺寸匹配
if display_image.shape[:2] != final_mask.shape[:2]:
    print(f"⚠️  警告: 显示图像和mask尺寸不匹配!")
    print(f"   - 显示图像: {display_image.shape}")
    print(f"   - 最终mask: {final_mask.shape}")

plt.tight_layout()
plt.show()

print(f"\n{'='*50}")
if ENABLE_MULTISCALE:
    if ENABLE_TWO_STAGE_FILTER:
        print(f"改进的两阶段多级滑动窗口推理结果:")
        print(f"- 第一阶段: 每个尺度单独拼接并滤除连通域")
        print(f"- 第二阶段: 多尺度加权叠加")
        actual_window_sizes = calculate_window_sizes(original_img.shape[:2], WINDOW_SIZE_RATIOS)
        print(f"- 窗口比例: {WINDOW_SIZE_RATIOS}")
        print(f"- 窗口尺寸: {actual_window_sizes}")
        print(f"- 对应权重: {SCALE_WEIGHTS}")
        print(f"- 尺度滤除参数: 阈值{SCALE_FILTER_THRESHOLD}, 面积{SCALE_FILTER_MIN_AREA}-{SCALE_FILTER_MAX_AREA}")
    else:
        print(f"标准多级滑动窗口推理结果:")
        actual_window_sizes = calculate_window_sizes(original_img.shape[:2], WINDOW_SIZE_RATIOS)
        print(f"- 窗口比例: {WINDOW_SIZE_RATIOS}")
        print(f"- 窗口尺寸: {actual_window_sizes}")
        print(f"- 对应权重: {SCALE_WEIGHTS}")
else:
    print(f"单级滑动窗口推理结果:")
print(f"- 检测到 {num_labels-1} 个连通区域")
print(f"- 原始图像尺寸: {original_img.shape}")  
print(f"- 合并概率图尺寸: {merged_prob.shape}")
print(f"- 最终掩码尺寸: {final_mask.shape}")
print(f"- 概率阈值: {PROBABILITY_THRESHOLD}")
print(f"- 最小区域阈值: {MIN_AREA_THRESHOLD}")
if ENABLE_PRE_FILTER:
    print(f"- 合并前预处理: 开启 (阈值:{PRE_FILTER_THRESHOLD}, 最小面积:{PRE_FILTER_MIN_AREA}, 最大面积:{PRE_FILTER_MAX_AREA})")
else:
    print(f"- 合并前预处理: 关闭")

if AUTO_DETECT_INVERT:
    invert_status = "自动检测" + ("(已反转)" if need_invert else "(未反转)")
else:
    invert_status = "手动设置" + ("(已反转)" if INVERT_IMAGE else "(未反转)")
print(f"- 图像反转: {invert_status}")
if ENABLE_XRAY_PREPROCESSING and crop_box:
    left, top, right, bottom = crop_box
    crop_width = right - left + 1
    crop_height = bottom - top + 1
    print(f"- X射线前置处理: 开启")
    print(f"  - 裁剪区域: ({left}, {top}) -> ({right}, {bottom})")
    print(f"  - 裁剪尺寸: {crop_width} x {crop_height}")
    print(f"  - 边距比例: {XRAY_MARGIN_RATIO:.1%}")
else:
    print(f"- X射线前置处理: 关闭")
print(f"{'='*50}")

# 保存分割结果用于后续展示
import os
import json

# 创建输出目录结构
os.makedirs("results/inference_results", exist_ok=True)
os.makedirs("results/configs", exist_ok=True)
os.makedirs("results/temp_files", exist_ok=True)

base_name = os.path.splitext(os.path.basename(IMAGE_PATH))[0]
result_mask_path = f"results/inference_results/{base_name}_result.png"
Image.fromarray(final_mask).save(result_mask_path)

# 保存路径信息到配置文件
result_config = {
    "original_image_path": IMAGE_PATH,
    "mask_path": result_mask_path,
    "timestamp": str(__import__('datetime').datetime.now()),
    "model_path": MODEL_PATH,
    "image_size": original_shape[:2],  # 使用原始图像尺寸，不是裁剪后的
    "final_mask_size": final_mask.shape[:2],  # 最终mask的尺寸（应该等于原始尺寸）
    "detected_components": int(num_labels-1),
    "xray_preprocessing": {
        "enabled": ENABLE_XRAY_PREPROCESSING,
        "crop_box": crop_box if crop_box else None,
        "margin_ratio": XRAY_MARGIN_RATIO
    }
}
config_path = f"results/configs/{base_name}_config.json"
with open(config_path, 'w', encoding='utf-8') as f:
    json.dump(result_config, f, indent=2, ensure_ascii=False)

# 验证最终结果尺寸
print(f"\n{'='*60}")
print("📊 最终结果验证:")
print(f"- 原始图像尺寸: {original_shape}")
print(f"- 最终mask尺寸: {final_mask.shape}")
if ENABLE_XRAY_PREPROCESSING and crop_box:
    print(f"- X射线前置处理: 已启用，结果已恢复到原始尺寸")
    if final_mask.shape[:2] != original_shape[:2]:
        print(f"⚠️  警告: 最终mask尺寸与原始图像不匹配!")
    else:
        print(f"✅ 最终mask尺寸正确恢复")
else:
    print(f"- X射线前置处理: 未启用")

print(f"\n📁 文件保存:")
print(f"- 分割结果: {result_mask_path}")
print(f"- 配置信息: {config_path}")
print(f"\n🔍 可视化命令:")
print(f"- 手动模式: python visualize_results.py \"{IMAGE_PATH}\" --mask \"{result_mask_path}\"")
print(f"- 自动模式: python visualize_results.py \"{base_name}\" --auto")
print(f"- 一键模式: python visualize_results.py \"{IMAGE_PATH}\" --run-inference")
print(f"{'='*60}")

# 清理临时文件（可选，保留用于调试）
import glob
temp_files = glob.glob("results/temp_files/temp_*")
if len(temp_files) > 10:  # 只有文件太多时才清理
    for temp_file in temp_files:
        if os.path.exists(temp_file):
            os.remove(temp_file)
    print(f"已清理 {len(temp_files)} 个临时文件")
else:
    print(f"保留 {len(temp_files)} 个临时文件用于调试")