#!/usr/bin/env python3
"""
图片格式转换脚本
将./dataset/qianhan_enhanced目录下的图片转换为1000x1000的PNG格式
并按照1.png, 2.png...的顺序重新命名
"""

import cv2
import numpy as np
import os
from pathlib import Path
import argparse
import logging
from typing import Tuple

# 设置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class ImageConverter:
    """图片转换器：转换格式、调整尺寸、重命名"""
    
    def __init__(self, input_dir: str, output_dir: str, target_size: Tuple[int, int] = None):
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.target_size = target_size  # None表示保持原始尺寸
        
        # 创建输出目录
        self.output_dir.mkdir(exist_ok=True)
        
        if not self.input_dir.exists():
            raise ValueError(f"输入目录不存在: {self.input_dir}")
    
    def resize_image(self, image: np.ndarray, method: str = "padding") -> np.ndarray:
        """
        调整图片尺寸到目标大小
        方法:
        - padding: 保持长宽比，不足部分用黑色填充
        - stretch: 直接拉伸到目标尺寸
        - crop: 保持长宽比，裁剪多余部分
        """
        height, width = image.shape[:2]
        target_width, target_height = self.target_size
        
        if method == "stretch":
            # 直接拉伸
            resized = cv2.resize(image, (target_width, target_height))
            logger.debug(f"拉伸调整: {width}x{height} → {target_width}x{target_height}")
            
        elif method == "crop":
            # 保持长宽比，裁剪多余部分
            scale = max(target_width / width, target_height / height)
            new_width = int(width * scale)
            new_height = int(height * scale)
            
            # 先缩放
            resized = cv2.resize(image, (new_width, new_height))
            
            # 然后从中心裁剪
            start_x = (new_width - target_width) // 2
            start_y = (new_height - target_height) // 2
            resized = resized[start_y:start_y + target_height, start_x:start_x + target_width]
            logger.debug(f"裁剪调整: {width}x{height} → {new_width}x{new_height} → {target_width}x{target_height}")
            
        else:  # padding (默认)
            # 保持长宽比，用黑色填充
            scale = min(target_width / width, target_height / height)
            new_width = int(width * scale)
            new_height = int(height * scale)
            
            # 缩放图像
            resized = cv2.resize(image, (new_width, new_height))
            
            # 创建黑色背景
            if len(image.shape) == 3:
                result = np.zeros((target_height, target_width, image.shape[2]), dtype=image.dtype)
            else:
                result = np.zeros((target_height, target_width), dtype=image.dtype)
            
            # 计算居中位置
            start_x = (target_width - new_width) // 2
            start_y = (target_height - new_height) // 2
            
            # 将缩放后的图像放到中心
            if len(image.shape) == 3:
                result[start_y:start_y + new_height, start_x:start_x + new_width] = resized
            else:
                result[start_y:start_y + new_height, start_x:start_x + new_width] = resized
            
            resized = result
            logger.debug(f"填充调整: {width}x{height} → {new_width}x{new_height} → {target_width}x{target_height}")
        
        return resized
    
    def convert_single_image(self, image_path: Path, output_index: int, resize_method: str = "padding", 
                            color_mode: str = "auto") -> bool:
        """转换单张图片"""
        try:
            # 读取图像
            image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
            if image is None:
                logger.error(f"无法读取图像: {image_path}")
                return False
            
            logger.info(f"处理图像: {image_path.name} ({image.shape})")
            
            # 调整尺寸（如果指定了target_size）
            if self.target_size is not None:
                resized_image = self.resize_image(image, resize_method)
            else:
                resized_image = image  # 保持原始尺寸
                logger.debug("保持原始尺寸")
            
            # 处理颜色模式
            if color_mode == "gray":
                # 强制转换为灰度
                if len(resized_image.shape) == 3:
                    resized_image = cv2.cvtColor(resized_image, cv2.COLOR_BGR2GRAY)
                logger.debug("转换为灰度模式")
            elif color_mode == "color":
                # 强制转换为彩色
                if len(resized_image.shape) == 2:
                    resized_image = cv2.cvtColor(resized_image, cv2.COLOR_GRAY2BGR)
                logger.debug("转换为彩色模式")
            # color_mode == "auto" 时保持原始颜色模式
            
            # 生成新文件名
            output_filename = f"{output_index}.png"
            output_path = self.output_dir / output_filename
            
            # 保存为PNG格式
            success = cv2.imwrite(str(output_path), resized_image)
            
            if success:
                logger.info(f"转换成功: {image_path.name} → {output_filename}")
                return True
            else:
                logger.error(f"保存失败: {output_path}")
                return False
                
        except Exception as e:
            logger.error(f"处理图像时出错 {image_path}: {e}")
            return False
    
    def get_supported_images(self, extensions: list = None) -> list:
        """获取支持的图片文件列表"""
        if extensions is None:
            extensions = ['.jpg', '.jpeg', '.png', '.tif', '.tiff', '.bmp', '.webp']
        
        image_files = set()  # 使用set避免重复
        for ext in extensions:
            image_files.update(self.input_dir.glob(f"*{ext}"))
            image_files.update(self.input_dir.glob(f"*{ext.upper()}"))
        
        # 转换回list并按文件名排序
        image_files = list(image_files)
        image_files.sort(key=lambda x: x.name.lower())
        return image_files
    
    def convert_all_images(self, resize_method: str = "padding", start_index: int = 1, 
                          color_mode: str = "auto") -> None:
        """批量转换所有图片"""
        # 获取所有支持的图片文件
        image_files = self.get_supported_images()
        
        if not image_files:
            logger.warning(f"在 {self.input_dir} 中未找到支持的图片文件")
            return
        
        logger.info(f"找到 {len(image_files)} 个图片文件")
        if self.target_size is not None:
            logger.info(f"目标尺寸: {self.target_size[0]}x{self.target_size[1]}")
            logger.info(f"调整方法: {resize_method}")
        else:
            logger.info("保持原始尺寸")
        logger.info(f"起始编号: {start_index}")
        
        success_count = 0
        for i, image_file in enumerate(image_files):
            output_index = start_index + i
            if self.convert_single_image(image_file, output_index, resize_method, color_mode):
                success_count += 1
        
        logger.info(f"转换完成: {success_count}/{len(image_files)} 个文件成功")
        logger.info(f"输出目录: {self.output_dir}")


def main():
    parser = argparse.ArgumentParser(description="图片格式转换和重命名工具")
    parser.add_argument("--input", "-i", default="./dataset/qianhan_enhanced",
                       help="输入目录路径 (默认: ./dataset/qianhan_enhanced)")
    parser.add_argument("--output", "-o", default="./dataset/converted_png",
                       help="输出目录路径 (默认: ./dataset/converted_png)")
    parser.add_argument("--size", "-s", default="original",
                       help="目标尺寸 (默认: original - 保持原始尺寸，或使用 WIDTHxHEIGHT 格式)")
    parser.add_argument("--method", "-m", default="padding",
                       choices=["padding", "stretch", "crop"],
                       help="尺寸调整方法: padding(填充黑边), stretch(拉伸), crop(裁剪)")
    parser.add_argument("--color", "-c", default="auto",
                       choices=["auto", "gray", "color"],
                       help="颜色模式: auto(保持原状), gray(强制灰度), color(强制彩色)")
    parser.add_argument("--start", default=1, type=int,
                       help="起始编号 (默认: 1)")
    
    args = parser.parse_args()
    
    # 解析目标尺寸
    if args.size.lower() == "original":
        target_size = None  # 保持原始尺寸
    else:
        try:
            width, height = map(int, args.size.split('x'))
            target_size = (width, height)
        except ValueError:
            logger.error(f"无效的尺寸格式: {args.size}，请使用 'original' 或 WIDTHxHEIGHT 格式，如 1000x1000")
            return
    
    # 创建转换器
    try:
        converter = ImageConverter(args.input, args.output, target_size)
        converter.convert_all_images(args.method, args.start, args.color)
    except Exception as e:
        logger.error(f"转换过程中出错: {e}")


if __name__ == "__main__":
    main()