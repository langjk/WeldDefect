"""
推理引擎模块
提供GUI界面调用的推理功能
"""

import cv2
import numpy as np
import torch
from PIL import Image
from pathlib import Path
import tempfile
import os
from typing import List, Tuple, Dict, Optional

from model import get_unet_model, get_unetpp_model
from xray_separation import conservative_with_separation, auto_invert_if_needed

class WeldInferenceEngine:
    """焊缝缺陷检测推理引擎"""
    
    def __init__(self, model_path: str = "weld_seg_unetpp.pth"):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.model_path = model_path
        self.progress_callback = None
        
    def load_model(self) -> bool:
        """加载模型"""
        try:
            if not os.path.exists(self.model_path):
                return False
                
            if "unetpp" in self.model_path:
                self.model = get_unetpp_model().to(self.device)
            else:
                self.model = get_unet_model().to(self.device)
                
            self.model.load_state_dict(torch.load(self.model_path, map_location=self.device))
            self.model.eval()
            return True
            
        except Exception as e:
            print(f"模型加载失败: {e}")
            return False
    
    def preprocess_image(self, image_path: str, enable_xray: bool = True, 
                        margin_ratio: float = 0.05) -> Tuple[np.ndarray, Optional[Tuple], Tuple]:
        """图像预处理"""
        # 加载图像
        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"无法加载图像: {image_path}")
            
        original_shape = image.shape
        
        # 自动反转检测
        image = auto_invert_if_needed(image, auto_detect=True)
        
        # X射线前置处理
        crop_box = None
        if enable_xray:
            try:
                image, crop_box = self.xray_preprocessing_with_crop(image, margin_ratio)
            except Exception as e:
                print(f"X射线前置处理失败: {e}")
                
        return image, crop_box, original_shape
    
    def xray_preprocessing_with_crop(self, image_array: np.ndarray, 
                                   margin_ratio: float = 0.05) -> Tuple[np.ndarray, Tuple]:
        """X射线前置处理：分离前景并裁剪"""
        # 使用保守分离算法获得前景mask
        foreground_mask = conservative_with_separation(image_array)
        
        # 找到前景的边界框
        nonzero_coords = np.nonzero(foreground_mask)
        
        if len(nonzero_coords[0]) == 0:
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
        
        # 裁剪图像
        cropped_image = image_array[final_top:final_bottom+1, final_left:final_right+1]
        
        return cropped_image, (final_left, final_top, final_right, final_bottom)
    
    def generate_sliding_windows(self, image_shape: Tuple[int, int], 
                                window_size: int = 512, overlap_ratio: float = 0.5) -> List[Tuple]:
        """生成滑动窗口坐标"""
        h, w = image_shape
        step = int(window_size * (1 - overlap_ratio))
        windows = []
        
        # 计算高度方向的滑窗位置 - 与inference.py完全一致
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
        
        # 计算宽度方向的滑窗位置 - 与inference.py完全一致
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
        
        # 组合窗口位置
        for start_h, end_h in h_positions:
            for start_w, end_w in w_positions:
                windows.append((start_h, end_h, start_w, end_w))
        
        return windows
    
    def sliding_window_inference(self, image_array: np.ndarray, window_size: int = 512,
                               overlap_ratio: float = 0.5, threshold: float = 0.5, 
                               scale_index: int = 0, total_scales: int = 1) -> Tuple[np.ndarray, np.ndarray]:
        """单尺度滑动窗口推理"""
        h, w = image_array.shape
        prob_map = np.zeros((h, w), dtype=np.float32)
        count_map = np.zeros((h, w), dtype=np.float32)
        
        # 生成滑动窗口
        windows = self.generate_sliding_windows(image_array.shape, window_size, overlap_ratio)
        total_windows = len(windows)
        
        with torch.no_grad():
            for window_idx, (start_h, end_h, start_w, end_w) in enumerate(windows):
                # 更新进度
                if self.progress_callback:
                    overall_progress = ((scale_index * total_windows + window_idx + 1) / 
                                      (total_scales * total_windows)) * 100
                    scale_progress = ((window_idx + 1) / total_windows) * 100
                    self.progress_callback(
                        f"尺度 {scale_index + 1}/{total_scales} - 窗口 {window_idx + 1}/{total_windows}",
                        overall_progress,
                        scale_progress,
                        scale_index,
                        window_size
                    )
                
                # 提取窗口
                window_img = image_array[start_h:end_h, start_w:end_w]
                
                # 手动进行预处理，避免MONAI的问题
                # 1. 调整到512x512
                window_resized = cv2.resize(window_img, (512, 512))
                
                # 2. 归一化到[0,1]
                window_normalized = window_resized.astype(np.float32) / 255.0
                
                # 3. 添加channel维度并转为tensor
                window_tensor = torch.from_numpy(window_normalized[None, :, :])  # [1, H, W]
                
                # 推理
                inputs = window_tensor.unsqueeze(0).to(self.device)  # [1, 1, H, W]
                
                try:
                    outputs = self.model(inputs)
                    
                    # 处理模型输出格式（可能是list、tuple或tensor）
                    if isinstance(outputs, (list, tuple)):
                        # 如果是list或tuple，取最后一个元素（通常是主要输出）
                        outputs = outputs[-1]
                    
                    # 确保输出是tensor
                    if not isinstance(outputs, torch.Tensor):
                        raise ValueError(f"模型输出类型错误: {type(outputs)}")
                    
                    prob = torch.sigmoid(outputs).cpu().numpy()[0, 0]
                    
                except Exception as e:
                    print(f"推理窗口出错: {e}")
                    print(f"输入形状: {inputs.shape}")
                    print(f"模型输出类型: {type(outputs)}")
                    if hasattr(outputs, 'shape'):
                        print(f"输出形状: {outputs.shape}")
                    raise
                
                # 调整回原始窗口大小
                prob_resized = cv2.resize(prob, (end_w - start_w, end_h - start_h))
                
                # 累积到概率图
                prob_map[start_h:end_h, start_w:end_w] += prob_resized
                count_map[start_h:end_h, start_w:end_w] += 1
        
        # 平均化
        prob_map = np.divide(prob_map, count_map, out=np.zeros_like(prob_map), where=count_map!=0)
        binary_mask = (prob_map > threshold).astype(np.uint8)
        
        return prob_map, binary_mask
    
    def calculate_window_sizes(self, image_shape: Tuple[int, int], 
                             size_ratios: List[float] = [0.9, 0.7, 0.5]) -> List[int]:
        """计算多尺度窗口大小"""
        h, w = image_shape
        min_dimension = min(h, w)
        
        window_sizes = []
        for ratio in size_ratios:
            size = int(min_dimension * ratio)
            size = max(64, (size // 8) * 8)
            window_sizes.append(size)
        
        return window_sizes
    
    def multiscale_sliding_window_inference(self, image_array: np.ndarray, 
                                          size_ratios: List[float] = [0.9, 0.7, 0.5],
                                          scale_weights: List[float] = [1.0, 1.0, 1.0],
                                          overlap_ratio: float = 0.5,
                                          threshold: float = 0.5) -> Tuple[np.ndarray, np.ndarray, List]:
        """多尺度滑动窗口推理"""
        if not size_ratios or len(size_ratios) != len(scale_weights):
            raise ValueError("尺度比例与尺度权重必须数量一致且不能为空")
        if sum(scale_weights) <= 0:
            raise ValueError("尺度权重之和必须大于 0")
        
        # 计算窗口大小
        window_sizes = self.calculate_window_sizes(image_array.shape, size_ratios)
        total_scales = len(window_sizes)
        
        scale_prob_maps = []
        scale_binary_maps = []
        
        # 对每个尺度进行推理
        for i, (window_size, weight) in enumerate(zip(window_sizes, scale_weights)):
            if self.progress_callback:
                self.progress_callback(f"开始处理尺度 {i+1}/{total_scales}: 窗口大小 {window_size}", 0, 0, i, window_size)
            
            prob_map, binary_map = self.sliding_window_inference(
                image_array, window_size, overlap_ratio, threshold, 
                scale_index=i, total_scales=total_scales
            )
            
            scale_prob_maps.append(prob_map * weight)
            scale_binary_maps.append(binary_map)
        
        # 后处理阶段
        if self.progress_callback:
            self.progress_callback("合并多尺度结果...", 95, 100, total_scales, 0)
        
        # 加权合并
        total_weight = sum(scale_weights)
        merged_prob = sum(scale_prob_maps) / total_weight
        merged_binary = (merged_prob > threshold).astype(np.uint8)
        
        if self.progress_callback:
            self.progress_callback("推理完成!", 100, 100, total_scales, 0)
        
        return merged_prob, merged_binary, scale_binary_maps
    
    def restore_mask_to_original_size(self, mask: np.ndarray, crop_box: Tuple[int, int, int, int], 
                                    original_shape: Tuple[int, int]) -> np.ndarray:
        """恢复mask到原始尺寸"""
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
        
        return full_mask
    
    def post_process(self, binary_mask: np.ndarray, min_area: int = 80, max_area: int = 8000,
                    morphology_kernel_size: int = 5) -> np.ndarray:
        """后处理"""
        
        # 形态学操作
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morphology_kernel_size, morphology_kernel_size))
        closed_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel)
        opened_mask = cv2.morphologyEx(closed_mask, cv2.MORPH_OPEN, kernel)
        
        # 连通域过滤 - 同时过滤过小和过大的区域
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(opened_mask.astype(np.uint8))
        
        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            if area < min_area or area > max_area:
                opened_mask[labels == i] = 0
                
        return opened_mask
    
    def set_progress_callback(self, callback):
        """设置进度回调函数"""
        self.progress_callback = callback
    
    def full_inference(self, image_path: str, params: Dict) -> Dict:
        """完整推理流程"""
        if not self.model:
            raise RuntimeError("模型未加载")
        
        # 预处理阶段
        if self.progress_callback:
            self.progress_callback("开始图像预处理...", 0, 0, 0, 0)
        
        processed_image, crop_box, original_shape = self.preprocess_image(
            image_path, 
            params.get('enable_xray_preprocessing', True),
            params.get('xray_margin_ratio', 0.05)
        )
        
        if self.progress_callback:
            self.progress_callback("预处理完成，开始多尺度推理...", 5, 100, 0, 0)
        
        # 多尺度推理
        merged_prob, binary_mask, scale_maps = self.multiscale_sliding_window_inference(
            processed_image,
            params.get('window_size_ratios', [0.9, 0.7, 0.5]),
            params.get('scale_weights', [1.0, 1.0, 1.0]),
            params.get('overlap_ratio', 0.8),
            params.get('probability_threshold', 0.5)
        )
        
        # 后处理阶段
        if self.progress_callback:
            self.progress_callback("开始后处理...", 98, 100, 0, 0)
        
        final_mask = self.post_process(
            binary_mask, 
            params.get('min_area_threshold', 80),
            params.get('max_area_threshold', 8000)
        )
        
        # 恢复到原始尺寸
        if crop_box is not None:
            final_mask = self.restore_mask_to_original_size(final_mask, crop_box, original_shape)
            merged_prob = self.restore_mask_to_original_size(
                (merged_prob * 255).astype(np.uint8), crop_box, original_shape
            ) / 255.0
            
            # 也恢复各尺度结果
            scale_maps_restored = []
            for scale_map in scale_maps:
                restored_scale = self.restore_mask_to_original_size(
                    (scale_map * 255).astype(np.uint8), crop_box, original_shape
                ) / 255.0
                scale_maps_restored.append(restored_scale)
            scale_maps = scale_maps_restored
        
        # 加载原始图像用于显示
        original_image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if params.get('enable_xray_preprocessing', True):
            original_image = auto_invert_if_needed(original_image, auto_detect=True)
        
        return {
            'original_image': original_image,
            'processed_image': processed_image,
            'final_mask': (final_mask * 255).astype(np.uint8),
            'merged_prob': merged_prob,
            'scale_filtered_maps': [(scale_map * 255).astype(np.uint8) for scale_map in scale_maps],
            'crop_box': crop_box,
            'original_shape': original_shape
        }

# 创建全局实例
inference_engine = WeldInferenceEngine()
