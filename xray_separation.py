#!/usr/bin/env python3
"""
X光工件背景分离算法 - 保守模式
专注于保守分离处理，避免过度分割
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from pathlib import Path
import argparse
from typing import Dict

# 设置matplotlib中文字体
try:
    matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
    matplotlib.rcParams['axes.unicode_minus'] = False
except:
    pass

def should_invert_image(image: np.ndarray, white_threshold: int = 150, edge_distance: int = 50, edge_white_ratio: float = 0.6) -> bool:
    """
    检测是否需要反转图像
    通过检测图像边缘区域的白色像素密度来判断
    如果边缘区域白色像素过多，说明背景是白色，需要反转
    """
    h, w = image.shape
    
    # 确保边缘距离不超过图像尺寸的1/4
    edge_distance = min(edge_distance, min(h, w) // 4)
    
    # 提取边缘区域
    left_edge = image[:, :edge_distance]  # 左边缘
    right_edge = image[:, -edge_distance:]  # 右边缘
    top_edge = image[:edge_distance, :]  # 上边缘
    bottom_edge = image[-edge_distance:, :]  # 下边缘
    
    # 计算各边缘区域的白色像素比例
    edges = [left_edge, right_edge, top_edge, bottom_edge]
    edge_names = ['左边缘', '右边缘', '上边缘', '下边缘']
    edge_ratios = []
    
    for i, edge in enumerate(edges):
        white_pixels = np.sum(edge > white_threshold)
        total_pixels = edge.size
        ratio = white_pixels / total_pixels if total_pixels > 0 else 0
        edge_ratios.append(ratio)
        print(f"{edge_names[i]}白色比例: {ratio:.2%}")
    
    # 计算平均边缘白色比例
    avg_edge_ratio = np.mean(edge_ratios)
    
    # 额外检查：如果有至少3个边缘的白色比例都很高，则需要反转
    high_white_edges = sum(1 for ratio in edge_ratios if ratio > edge_white_ratio)
    
    # 决策逻辑
    need_invert = avg_edge_ratio > edge_white_ratio or high_white_edges >= 3
    
    print(f"边缘检测结果: 平均白色比例={avg_edge_ratio:.2%}, 高白色边缘数={high_white_edges}/4")
    print(f"判断结果: {'需要反转' if need_invert else '无需反转'} (阈值: 平均>{edge_white_ratio:.1%} 或 3+边缘>{edge_white_ratio:.1%})")
    
    return need_invert

def auto_invert_if_needed(image: np.ndarray, auto_detect: bool = True) -> np.ndarray:
    """
    自动检测并反转图像（如果需要）
    确保工件是白色，背景是黑色
    """
    if auto_detect:
        need_invert = should_invert_image(image)
        if need_invert:
            inverted = 255 - image
            print("✅ 已自动反转图像（工件→白色，背景→黑色）")
            return inverted
        else:
            print("✅ 无需反转（工件已为白色）")
            return image
    else:
        return image

def analyze_image(image: np.ndarray) -> Dict:
    """分析图像特征"""
    stats = {
        'mean': np.mean(image),
        'std': np.std(image),
        'min_val': np.min(image),
        'max_val': np.max(image)
    }
    stats['contrast'] = stats['std'] / stats['mean'] if stats['mean'] > 0 else 0
    
    # 双峰检测
    hist = cv2.calcHist([image], [0], None, [256], [0, 256]).flatten()
    hist_smooth = cv2.GaussianBlur(hist.reshape(1, -1), (1, 5), 0).flatten()
    peaks = []
    for i in range(1, 255):
        if hist_smooth[i] > hist_smooth[i-1] and hist_smooth[i] > hist_smooth[i+1]:
            if hist_smooth[i] > np.max(hist_smooth) * 0.1:
                peaks.append(i)
    
    stats['num_peaks'] = len(peaks)
    stats['is_bimodal'] = len(peaks) == 2
    
    return stats

def conservative_separation(image: np.ndarray) -> np.ndarray:
    """保守分离模式 - 避免过度分割"""
    # 1. 温和对比度增强
    low_val = np.percentile(image, 2)
    high_val = np.percentile(image, 98)
    if high_val > low_val:
        enhanced = np.clip((image.astype(np.float32) - low_val) / (high_val - low_val) * 255, 0, 255).astype(np.uint8)
    else:
        enhanced = image
    
    # 2. 轻度CLAHE
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(enhanced)
    
    # 3. Otsu阈值
    _, binary1 = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # 4. 自适应阈值
    binary2 = cv2.adaptiveThreshold(enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 21, 5)
    
    # 5. 取交集（两种方法都同意才标记为前景）
    result = cv2.bitwise_and(binary1, binary2)
    
    # 6. 轻度形态学清理
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    result = cv2.morphologyEx(result, cv2.MORPH_OPEN, kernel, iterations=1)
    result = cv2.morphologyEx(result, cv2.MORPH_CLOSE, kernel, iterations=2)
    
    return result

def remove_side_background(image: np.ndarray) -> np.ndarray:
    """从两侧向中心移除背景黑色区域 - 改进版处理断开的工件"""
    h, w = image.shape
    mask = np.ones_like(image, dtype=np.uint8) * 255
    
    # 降低阈值，更敏感地检测前景
    min_pixels_threshold = max(3, h * 0.02)  # 至少2%的像素，最少3个像素
    
    # 从左侧向中心搜索 - 寻找第一个有前景的列
    left_boundary = 0
    for x in range(w):
        col = image[:, x]
        if np.sum(col > 0) >= min_pixels_threshold:
            left_boundary = x
            break
    
    # 从右侧向中心搜索 - 寻找最后一个有前景的列
    right_boundary = w - 1
    for x in range(w - 1, -1, -1):
        col = image[:, x]
        if np.sum(col > 0) >= min_pixels_threshold:
            right_boundary = x
            break
    
    # 从上侧向中心搜索 - 寻找第一个有前景的行
    top_boundary = 0
    for y in range(h):
        row = image[y, :]
        if np.sum(row > 0) >= max(3, w * 0.02):
            top_boundary = y
            break
    
    # 从下侧向中心搜索 - 寻找最后一个有前景的行
    bottom_boundary = h - 1
    for y in range(h - 1, -1, -1):
        row = image[y, :]
        if np.sum(row > 0) >= max(3, w * 0.02):
            bottom_boundary = y
            break
    
    # 检查是否找到了合理的边界
    if left_boundary >= right_boundary or top_boundary >= bottom_boundary:
        print("警告: 未找到有效的工件边界，跳过裁剪")
        return image
    
    # 计算工件区域尺寸
    content_width = right_boundary - left_boundary + 1
    content_height = bottom_boundary - top_boundary + 1
    
    # 如果工件区域太小，可能是误检，跳过裁剪
    if content_width < w * 0.1 or content_height < h * 0.1:
        print(f"警告: 工件区域过小 ({content_width}x{content_height})，跳过裁剪")
        return image
    
    # 添加适当的边距 - 根据工件大小调整
    margin_x = max(10, int(content_width * 0.05))  # 工件宽度的5%，至少10像素
    margin_y = max(10, int(content_height * 0.05))  # 工件高度的5%，至少10像素
    
    # 应用边距但确保不超出图像边界
    final_left = max(0, left_boundary - margin_x)
    final_right = min(w - 1, right_boundary + margin_x)
    final_top = max(0, top_boundary - margin_y)
    final_bottom = min(h - 1, bottom_boundary + margin_y)
    
    # 额外安全检查：确保裁剪后的区域合理
    final_width = final_right - final_left + 1
    final_height = final_bottom - final_top + 1
    
    if final_width < w * 0.2 or final_height < h * 0.2:
        print(f"警告: 最终裁剪区域过小 ({final_width}x{final_height})，跳过裁剪")
        return image
    
    # 创建裁剪mask
    mask[:, :final_left] = 0      # 移除左侧
    mask[:, final_right+1:] = 0   # 移除右侧  
    mask[:final_top, :] = 0       # 移除上侧
    mask[final_bottom+1:, :] = 0  # 移除下侧
    
    # 应用mask
    result = cv2.bitwise_and(image, mask)
    
    # 统计信息
    original_foreground = np.sum(image > 0)
    cropped_foreground = np.sum(result > 0)
    retention_rate = cropped_foreground / max(original_foreground, 1)
    
    print(f"边界检测: 左{left_boundary}→{final_left}, 右{right_boundary}→{final_right}, 上{top_boundary}→{final_top}, 下{bottom_boundary}→{final_bottom}")
    print(f"裁剪效果: 保留{retention_rate:.1%}前景像素, 区域大小: {final_width}x{final_height}")
    
    # 如果裁剪掉了太多前景，返回原图
    if retention_rate < 0.7:  # 如果丢失超过30%的前景
        print(f"警告: 裁剪损失过多前景 ({1-retention_rate:.1%})，返回原图")
        return image
    
    return result

def fill_holes_in_foreground(image: np.ndarray) -> np.ndarray:
    """填充前景中的孔洞，让工件连成实心整体"""
    
    # 使用形态学闭运算填充孔洞和连接断开区域
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (12, 12))
    filled = cv2.morphologyEx(image, cv2.MORPH_CLOSE, kernel, iterations=2)
    
    print("孔洞填充: 已连接断开区域并填充孔洞")
    return filled

def save_step_images(steps_images: Dict[str, np.ndarray], output_dir: str):
    """保存每个步骤的处理图片"""
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    for step_name, image in steps_images.items():
        filename = output_path / f"{step_name}.png"
        cv2.imwrite(str(filename), image)
        print(f"步骤图片已保存: {filename}")

def create_steps_visualization(original_image: np.ndarray, steps_images: Dict[str, np.ndarray], 
                             output_path: str, title: str = "处理步骤可视化"):
    """创建显示所有处理步骤的综合可视化图"""
    num_steps = len(steps_images) + 1  # +1 for original image
    
    # 计算网格布局
    cols = min(4, num_steps)
    rows = (num_steps + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(4*cols, 3*rows))
    if rows == 1 and cols == 1:
        axes = [axes]
    elif rows == 1 or cols == 1:
        axes = axes.flatten() if hasattr(axes, 'flatten') else [axes]
    else:
        axes = axes.flatten()
    
    # 显示原始图像
    axes[0].imshow(original_image, cmap='gray')
    axes[0].set_title('原始图像', fontsize=10, fontweight='bold')
    axes[0].axis('off')
    
    # 显示处理步骤
    for i, (step_name, image) in enumerate(steps_images.items(), 1):
        if i < len(axes):
            axes[i].imshow(image, cmap='gray')
            # 格式化步骤名称
            formatted_name = step_name.replace('_', ' ').title()
            axes[i].set_title(formatted_name, fontsize=9)
            axes[i].axis('off')
    
    # 隐藏多余的子图
    for i in range(num_steps, len(axes)):
        axes[i].axis('off')
    
    plt.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"步骤可视化已保存: {output_path}")

def conservative_with_separation(image: np.ndarray, output_dir: str = None, save_steps: bool = False) -> np.ndarray:
    """保守模式 + 温和的内外分离处理 + 边缘背景移除"""
    steps_images = {}
    
    # 1. 先用保守模式得到基础结果
    base_result = conservative_separation(image)
    if save_steps:
        steps_images['1_conservative_base'] = base_result
    
    # 2. 分析连接情况，使用温和的参数
    dist_transform = cv2.distanceTransform(base_result, cv2.DIST_L2, 5)
    max_thickness = np.max(dist_transform)
    
    # 保守模式使用更温和的腐蚀参数
    if max_thickness > 12:  # 有厚连接
        erode_size = max(5, int(max_thickness * 0.4))  # 更保守的腐蚀比例
        erode_iterations = 2
    elif max_thickness > 6:  # 中等厚度连接
        erode_size = 5
        erode_iterations = 1
    else:  # 细连接
        erode_size = 3
        erode_iterations = 1
    
    # 3. 温和的双重腐蚀策略
    # 步骤1: 轻度腐蚀断开细连接
    erode_kernel1 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    eroded1 = cv2.erode(base_result, erode_kernel1, iterations=1)
    if save_steps:
        steps_images['2_light_erosion'] = eroded1
    
    # 步骤2: 中等腐蚀断开厚连接
    erode_kernel2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_size, erode_size))
    eroded2 = cv2.erode(base_result, erode_kernel2, iterations=erode_iterations)
    if save_steps:
        steps_images['3_medium_erosion'] = eroded2
    
    # 4. 智能区域选择（同样的逻辑但更保守的阈值）
    h, w = base_result.shape
    center_y, center_x = h // 2, w // 2
    
    def select_main_regions_conservative(labels, stats, centroids, num_labels):
        if num_labels <= 1:
            return np.zeros_like(base_result)
        
        # 选择所有符合条件的区域，而不是只选一个
        valid_regions = np.zeros_like(base_result)
        selected_count = 0
        
        # 计算最小面积阈值（更宽松）
        min_area_threshold = base_result.size * 0.05  # 降低到5%
        
        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            
            # 面积过滤
            if area < min_area_threshold:
                continue
            
            # 长宽比过滤（避免过于奇怪的形状）
            x, y, w, h = stats[i, cv2.CC_STAT_LEFT:cv2.CC_STAT_LEFT+4]
            aspect_ratio = max(w, h) / max(min(w, h), 1)
            if aspect_ratio > 20:  # 长宽比不超过20:1
                continue
            
            # 位置过滤（不要太靠近边缘的小区域）
            cy, cx = centroids[i]
            edge_distance_x = min(cx, base_result.shape[1] - cx)
            edge_distance_y = min(cy, base_result.shape[0] - cy)
            min_edge_distance = min(edge_distance_x, edge_distance_y)
            
            # 如果区域很小且靠近边缘，可能是噪声
            if area < base_result.size * 0.1 and min_edge_distance < 20:
                continue
            
            # 添加这个区域
            region_mask = (labels == i).astype(np.uint8) * 255
            valid_regions = cv2.bitwise_or(valid_regions, region_mask)
            selected_count += 1
        
        print(f"保守模式-选择了{selected_count}个有效区域")
        return valid_regions
    
    # 对两种腐蚀结果进行区域分析
    num_labels1, labels1, stats1, centroids1 = cv2.connectedComponentsWithStats(eroded1)
    num_labels2, labels2, stats2, centroids2 = cv2.connectedComponentsWithStats(eroded2)
    
    main_region1 = select_main_regions_conservative(labels1, stats1, centroids1, num_labels1)
    main_region2 = select_main_regions_conservative(labels2, stats2, centroids2, num_labels2)
    
    # 选择保留更多有效区域的结果（保守模式要求更高的保留率）
    ratio1 = np.sum(main_region1 > 0) / max(np.sum(base_result > 0), 1)
    ratio2 = np.sum(main_region2 > 0) / max(np.sum(base_result > 0), 1)
    
    if ratio1 > 0.5 and ratio1 > ratio2:  # 保守模式要求保留50%以上
        selected_region = main_region1
        print(f"保守模式-选择轻度腐蚀 (保留率: {ratio1:.1%})")
    elif ratio2 > 0.4:  # 中等腐蚀至少保留40%
        selected_region = main_region2
        print(f"保守模式-选择中等腐蚀 (保留率: {ratio2:.1%})")
    else:  # 腐蚀过度，使用原结果
        print("保守模式-腐蚀过度，保持原结果")
        selected_region = base_result
    
    # 5. 温和膨胀恢复
    dilate_size = max(3, erode_size - 1)  # 膨胀核比腐蚀核小1
    dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_size, dilate_size))
    dilated = cv2.dilate(selected_region, dilate_kernel, iterations=1)
    if save_steps:
        steps_images['4_selected_region'] = selected_region
        steps_images['5_dilated'] = dilated
    
    # 6. 工件轮廓约束 - 修复版本：使用所有有效轮廓而不是只选最大的
    contours, _ = cv2.findContours(base_result, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        workpiece_mask = np.zeros_like(base_result)
        
        # 选择所有面积足够大的轮廓（不只是最大的）
        min_contour_area = base_result.size * 0.01  # 至少1%的图像面积
        valid_contours = []
        
        for contour in contours:
            area = cv2.contourArea(contour)
            if area >= min_contour_area:
                valid_contours.append(contour)
        
        if valid_contours:
            # 绘制所有有效轮廓
            cv2.drawContours(workpiece_mask, valid_contours, -1, 255, -1)
            print(f"工件轮廓约束: 使用了{len(valid_contours)}个有效轮廓")
        else:
            # 如果没有足够大的轮廓，使用最大的轮廓
            largest_contour = max(contours, key=cv2.contourArea)
            cv2.drawContours(workpiece_mask, [largest_contour], -1, 255, -1)
            print("工件轮廓约束: 使用最大轮廓（备用方案）")
        
        # 确保结果在工件范围内
        final_result = cv2.bitwise_and(dilated, workpiece_mask)
    else:
        workpiece_mask = np.ones_like(base_result) * 255  # 如果没有轮廓，不做约束
        final_result = dilated
        print("工件轮廓约束: 未找到轮廓，跳过约束")
    
    # 7. 温和的边界优化
    smooth_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
    final_result = cv2.morphologyEx(final_result, cv2.MORPH_CLOSE, smooth_kernel, iterations=1)
    
    # 8. 从两侧移除背景黑色部分
    cropped_result = remove_side_background(final_result)
    
    # 9. 新增：填充前景中的孔洞，让工件连成实心整体
    final_result = fill_holes_in_foreground(cropped_result)
    
    if save_steps:
        # 保存工件轮廓mask（用于调试）
        if 'workpiece_mask' in locals():
            steps_images['5a_workpiece_mask'] = workpiece_mask
        
        # 正确保存第6步的结果（工件轮廓约束后的结果）
        constrained_result = cv2.bitwise_and(dilated, workpiece_mask) if 'workpiece_mask' in locals() else dilated
        steps_images['6_workpiece_constrained'] = constrained_result
        
        # 第7步：边界优化后的结果
        smoothed_result = cv2.morphologyEx(constrained_result, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2)), iterations=1)
        steps_images['7_smoothed'] = smoothed_result
        
        # 第8步：移除边缘背景后的结果
        steps_images['8_background_removed'] = cropped_result
        
        # 第9步：最终结果（填充孔洞后）
        steps_images['9_holes_filled'] = final_result
        
        # 保存步骤图片
        if output_dir:
            save_step_images(steps_images, output_dir)
            
        # 创建步骤可视化
        if output_dir:
            create_steps_visualization(image, steps_images, str(Path(output_dir) / "steps_visualization.png"))
    
    return final_result

def evaluate_result(result: np.ndarray) -> Dict:
    """评估分割结果"""
    foreground_ratio = np.sum(result > 0) / result.size
    
    # 连通区域分析
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(result)
    num_regions = num_labels - 1  # 排除背景
    
    # 质量评分
    quality = 1.0
    if foreground_ratio > 0.6:
        quality *= 0.5  # 前景过多扣分
    elif foreground_ratio < 0.05:
        quality *= 0.7  # 前景过少扣分
    
    if num_regions > 15:
        quality *= 0.6  # 碎片过多扣分
    
    return {
        'foreground_ratio': foreground_ratio,
        'num_regions': num_regions,
        'quality_score': max(0, min(1, quality))
    }

def test_conservative_mode(image_path: str, output_dir: str = "./conservative_results", show_steps: bool = True):
    """测试保守模式处理"""
    
    # 创建输出目录
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    # 读取图像
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        print(f"无法读取图像: {image_path}")
        return
    
    print(f"处理图像: {Path(image_path).name}")
    print(f"图像尺寸: {image.shape}")
    
    # 自动检测并反转图像（如果需要）
    image = auto_invert_if_needed(image, auto_detect=True)
    
    # 分析图像特征
    stats = analyze_image(image)
    print(f"图像统计: 均值={stats['mean']:.1f}, 对比度={stats['contrast']:.3f}, 峰值数={stats['num_peaks']}")
    
    print("\n--- 保守模式处理 ---")
    
    # 保守模式处理（带步骤可视化）
    if show_steps:
        steps_dir = output_path / "steps"
        steps_dir.mkdir(exist_ok=True)
        result = conservative_with_separation(image, str(steps_dir), save_steps=True)
    else:
        result = conservative_with_separation(image)
    
    # 保存最终结果
    output_file = output_path / f"conservative_result_{Path(image_path).stem}.png"
    cv2.imwrite(str(output_file), result)
    
    # 评估结果
    evaluation = evaluate_result(result)
    
    print(f"\n--- 结果评估 ---")
    print(f"前景占比: {evaluation['foreground_ratio']:.2%}")
    print(f"区域数量: {evaluation['num_regions']}")
    print(f"质量评分: {evaluation['quality_score']:.2f}")
    
    # 创建对比图
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    
    # 原始图像
    axes[0].imshow(image, cmap='gray')
    axes[0].set_title('原始图像', fontsize=14, fontweight='bold')
    axes[0].axis('off')
    
    # 处理结果
    axes[1].imshow(result, cmap='gray')
    title = f"保守模式结果\n前景: {evaluation['foreground_ratio']:.1%}, 质量: {evaluation['quality_score']:.2f}"
    axes[1].set_title(title, fontsize=14)
    axes[1].axis('off')
    
    plt.suptitle('X射线工件背景分离 - 保守模式', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path / "comparison.png", dpi=200, bbox_inches='tight')
    plt.close()
    
    print(f"\n结果保存到: {output_dir}")
    return result, evaluation

def main():
    parser = argparse.ArgumentParser(description="X光工件背景分离 - 保守模式")
    parser.add_argument("--image", "-i", required=True, help="输入图像路径")
    parser.add_argument("--output", "-o", default="./conservative_results", help="输出目录")
    parser.add_argument("--show-steps", action="store_true", help="显示处理步骤（输出每步的图片）", default=True)
    parser.add_argument("--no-steps", action="store_true", help="不显示处理步骤")
    
    args = parser.parse_args()
    
    if not Path(args.image).exists():
        print(f"图像文件不存在: {args.image}")
        return
    
    # 确定是否显示步骤
    show_steps = args.show_steps and not args.no_steps
    
    # 运行保守模式测试
    test_conservative_mode(args.image, args.output, show_steps=show_steps)

if __name__ == "__main__":
    main()