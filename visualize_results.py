# visualize_results.py
import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import Rectangle
from PIL import Image, ImageDraw, ImageFont
import argparse
import os
import json
import subprocess
import sys
from pathlib import Path
import tempfile

# 设置中文字体
def setup_chinese_font():
    """设置中文字体，按优先级尝试不同字体"""
    chinese_fonts = [
        'SimHei',           # 黑体 (Windows)
        'Microsoft YaHei',  # 微软雅黑 (Windows)
        'PingFang SC',      # 苹方 (macOS)
        'Hiragino Sans GB', # 冬青黑体 (macOS)
        'WenQuanYi Micro Hei', # 文泉驿微米黑 (Linux)
        'Noto Sans CJK SC', # 思源黑体 (Linux)
        'DejaVu Sans',      # 备用字体
        'Liberation Sans',  # 备用字体
        'Arial Unicode MS'  # 备用字体
    ]
    
    plt.rcParams['font.sans-serif'] = chinese_fonts
    plt.rcParams['axes.unicode_minus'] = False
    
    # 测试中文字体是否可用
    try:
        fig, ax = plt.subplots(figsize=(1, 1))
        ax.text(0.5, 0.5, '测试', fontsize=12)
        plt.close(fig)
        print("中文字体设置成功")
    except:
        print("警告: 中文字体设置可能失败，标题可能显示为方框")

# 初始化中文字体
setup_chinese_font()

# ==================== 配置参数 ====================
# 可视化设置 (OpenCV使用BGR格式)
BOX_COLOR_NORMAL = (0, 255, 0)      # 普通连通域框颜色 (亮绿色 BGR)
BOX_COLOR_LARGEST = (255, 0, 255)   # 最大连通域框颜色 (洋红色 BGR，更显著)
BOX_THICKNESS = 3                    # 矩形框线条粗细 (增加粗细)
TEXT_COLOR = (0, 255, 255)          # 文本颜色 (黄色 BGR，更显著)
TEXT_FONT = cv2.FONT_HERSHEY_SIMPLEX
TEXT_SCALE = 0.7                     # 文本大小 (稍大一些)
TEXT_THICKNESS = 2                   # 文本粗细
MIN_DISPLAY_AREA = 50               # 最小显示面积阈值（小于此值不显示标注）

def get_chinese_font(size=20):
    """获取中文字体"""
    font_paths = [
        "C:/Windows/Fonts/simhei.ttf",      # Windows 黑体
        "C:/Windows/Fonts/msyh.ttc",        # Windows 微软雅黑
        "/System/Library/Fonts/PingFang.ttc",  # macOS 苹方
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",  # Linux
    ]
    
    for font_path in font_paths:
        try:
            if os.path.exists(font_path):
                return ImageFont.truetype(font_path, size)
        except:
            continue
    
    # 如果都找不到，使用默认字体
    try:
        return ImageFont.load_default()
    except:
        return None

def draw_chinese_text(image, text, position, color=(0, 255, 255), font_size=20):
    """使用PIL在OpenCV图像上绘制中文文字"""
    # 转换BGR到RGB
    if len(image.shape) == 3:
        pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    else:
        pil_image = Image.fromarray(image)
    
    # 创建绘制对象
    draw = ImageDraw.Draw(pil_image)
    
    # 获取字体
    font = get_chinese_font(font_size)
    
    # 转换颜色（BGR到RGB）
    if len(color) == 3:
        rgb_color = (color[2], color[1], color[0])  # BGR转RGB
    else:
        rgb_color = color
    
    # 绘制文字背景
    try:
        if font:
            bbox = draw.textbbox(position, text, font=font)
        else:
            bbox = draw.textbbox(position, text)
        
        # 绘制黑色背景
        draw.rectangle([bbox[0]-2, bbox[1]-2, bbox[2]+2, bbox[3]+2], fill=(0, 0, 0))
    except:
        pass
    
    # 绘制文字
    try:
        if font:
            draw.text(position, text, fill=rgb_color, font=font)
        else:
            draw.text(position, text, fill=rgb_color)
    except:
        # 如果还是失败，使用英文
        draw.text(position, f"Max: {text.split(':')[-1]}", fill=rgb_color)
    
    # 转换回OpenCV格式
    if len(image.shape) == 3:
        return cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
    else:
        return np.array(pil_image)

def analyze_connected_components(mask, min_area_threshold=None):
    """
    分析连通域，返回统计信息
    """
    if min_area_threshold is None:
        min_area_threshold = MIN_DISPLAY_AREA
        
    # 确保mask是uint8类型
    if mask.dtype != np.uint8:
        mask = mask.astype(np.uint8)
    
    # 连通组件分析
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    
    # 收集连通域信息（跳过背景label=0）
    components = []
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area >= min_area_threshold:  # 过滤太小的区域
            x = stats[i, cv2.CC_STAT_LEFT]
            y = stats[i, cv2.CC_STAT_TOP]
            w = stats[i, cv2.CC_STAT_WIDTH]
            h = stats[i, cv2.CC_STAT_HEIGHT]
            centroid_x, centroid_y = centroids[i]
            
            components.append({
                'id': i,
                'area': area,
                'bbox': (x, y, w, h),
                'centroid': (int(centroid_x), int(centroid_y))
            })
    
    # 按面积排序，最大的在前
    components.sort(key=lambda x: x['area'], reverse=True)
    
    return components

def draw_component_annotations(image, components):
    """
    在图像上绘制连通域标注
    """
    # 如果是灰度图，转换为彩色图以支持彩色标注
    if len(image.shape) == 2:
        annotated_image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        annotated_image = image.copy()
    
    if len(components) == 0:
        return annotated_image
    
    # 获取最大连通域的ID
    largest_id = components[0]['id'] if components else None
    
    for i, comp in enumerate(components):
        x, y, w, h = comp['bbox']
        area = comp['area']
        centroid_x, centroid_y = comp['centroid']
        
        # 绘制矩形框
        if comp['id'] == largest_id:
            box_color = BOX_COLOR_LARGEST
        else:
            box_color = BOX_COLOR_NORMAL
            
        cv2.rectangle(annotated_image, (x, y), (x + w, y + h), box_color, BOX_THICKNESS)
        
        # 在质心处绘制小圆点
        cv2.circle(annotated_image, (centroid_x, centroid_y), 2, box_color, -1)
    
    # 在所有框都绘制完后，使用PIL绘制最大连通域的中文标注
    if len(components) > 0:
        largest_comp = components[0]  # 第一个就是最大的
        x, y, w, h = largest_comp['bbox']
        area = largest_comp['area']
        
        # 计算文本位置
        text_x = x
        text_y = y - 30 if y > 40 else y + h + 10
        
        # 使用PIL绘制中文文字
        area_text = f"最大: {area}px"
        annotated_image = draw_chinese_text(annotated_image, area_text, 
                                          (text_x, text_y), TEXT_COLOR, font_size=24)
    
    return annotated_image

def create_matplotlib_visualization(original_image, mask, components):
    """
    使用matplotlib创建更精美的可视化
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # 原始图像
    axes[0].imshow(original_image, cmap='gray')
    axes[0].set_title('原始图像')
    axes[0].axis('off')
    
    # 分割掩码
    axes[1].imshow(mask, cmap='hot')
    axes[1].set_title('分割掩码')
    axes[1].axis('off')
    
    # 标注结果
    annotated = draw_component_annotations(original_image.copy(), components)
    # OpenCV图像是BGR格式，需要转换为RGB显示
    if len(annotated.shape) == 3:
        axes[2].imshow(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
    else:
        axes[2].imshow(annotated, cmap='gray')
    axes[2].set_title(f'连通域标注 (共{len(components)}个，绿框=普通，洋红框=最大)')
    axes[2].axis('off')
    
    plt.tight_layout()
    return fig

def print_component_statistics(components, min_area_threshold):
    """
    打印连通域统计信息
    """
    if len(components) == 0:
        print("未检测到符合条件的连通域")
        return
    
    print(f"\n{'='*50}")
    print(f"连通域分析结果 (最小面积阈值: {min_area_threshold}px)")
    print(f"{'='*50}")
    print(f"检测到 {len(components)} 个连通域:")
    print()
    
    total_area = sum(comp['area'] for comp in components)
    
    for i, comp in enumerate(components):
        area = comp['area']
        bbox = comp['bbox']
        centroid = comp['centroid']
        percentage = (area / total_area) * 100 if total_area > 0 else 0
        
        status = " (最大)" if i == 0 else ""
        print(f"连通域 #{i+1}{status}:")
        print(f"  - 面积: {area:,} 像素 ({percentage:.1f}%)")
        print(f"  - 边界框: x={bbox[0]}, y={bbox[1]}, w={bbox[2]}, h={bbox[3]}")
        print(f"  - 质心: ({centroid[0]}, {centroid[1]})")
        print()
    
    print(f"总面积: {total_area:,} 像素")
    print(f"平均面积: {total_area/len(components):.1f} 像素")
    print(f"{'='*50}")

def load_images(image_path, mask_path=None):
    """
    加载图像和掩码
    """
    # 加载原始图像
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"原始图像文件不存在: {image_path}")
    
    original_image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if original_image is None:
        raise ValueError(f"无法读取图像文件: {image_path}")
    
    # 加载掩码
    if mask_path and os.path.exists(mask_path):
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise ValueError(f"无法读取掩码文件: {mask_path}")
    else:
        # 如果没有提供掩码路径，尝试查找同名的mask文件
        base_name = os.path.splitext(image_path)[0]
        possible_mask_paths = [
            base_name + "_mask.png",
            base_name + "_result.png",
            base_name + "_seg.png",
        ]
        
        mask = None
        for possible_path in possible_mask_paths:
            if os.path.exists(possible_path):
                mask = cv2.imread(possible_path, cv2.IMREAD_GRAYSCALE)
                if mask is not None:
                    print(f"自动找到掩码文件: {possible_path}")
                    break
        
        if mask is None:
            raise FileNotFoundError(f"未找到掩码文件，请指定 --mask 参数或确保存在以下文件之一: {possible_mask_paths}")
    
    return original_image, mask

def run_inference_and_get_results(image_path, model_path=None):
    """
    自动运行inference.py并获取结果
    """
    print(f"\n{'='*60}")
    print("🚀 自动运行推理...")
    print(f"{'='*60}")
    
    # 检查inference.py是否存在
    inference_script = "inference.py"
    if not os.path.exists(inference_script):
        raise FileNotFoundError("inference.py文件不存在")
    
    # 检查输入图像是否存在
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"输入图像不存在: {image_path}")
    
    # 修改inference.py中的图像路径
    print(f"📸 设置输入图像: {image_path}")
    
    # 读取inference.py内容
    with open(inference_script, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # 创建临时的inference文件
    temp_inference = tempfile.NamedTemporaryFile(mode='w', suffix='_inference.py', delete=False, encoding='utf-8')
    
    try:
        # 修改IMAGE_PATH
        modified_content = content
        
        # 查找并替换IMAGE_PATH
        lines = content.split('\n')
        for i, line in enumerate(lines):
            if line.strip().startswith('IMAGE_PATH = ') and not line.strip().startswith('#'):
                lines[i] = f'IMAGE_PATH = "{image_path}"'
                print(f"✅ 已设置图像路径: {image_path}")
                break
        
        # 如果指定了模型路径，也替换MODEL_PATH
        if model_path:
            for i, line in enumerate(lines):
                if line.strip().startswith('MODEL_PATH = ') and not line.strip().startswith('#'):
                    lines[i] = f'MODEL_PATH = "{model_path}"'
                    print(f"✅ 已设置模型路径: {model_path}")
                    break
        
        # 写入临时文件
        temp_inference.write('\n'.join(lines))
        temp_inference.flush()
        temp_inference.close()
        
        # 运行推理
        print("⏳ 正在运行推理...")
        result = subprocess.run([
            sys.executable, temp_inference.name
        ], capture_output=True, text=True, encoding='utf-8')
        
        if result.returncode != 0:
            print("❌ 推理运行失败:")
            print("STDOUT:", result.stdout)
            print("STDERR:", result.stderr)
            raise RuntimeError(f"推理运行失败，退出码: {result.returncode}")
        
        print("✅ 推理运行成功!")
        
        # 查找生成的结果文件
        results_dir = Path("results")
        if not results_dir.exists():
            raise FileNotFoundError("results目录不存在")
        
        # 优先查找inference_results目录中的结果（这些是恢复后的完整尺寸）
        inference_results_dir = results_dir / "inference_results"
        if inference_results_dir.exists():
            image_basename = Path(image_path).stem
            result_mask_path = inference_results_dir / f"{image_basename}_result.png"
            if result_mask_path.exists():
                print(f"📁 找到推理结果文件:")
                print(f"   - Mask: {result_mask_path}")
                return str(result_mask_path)
        
        # 备用：查找其他目录
        mask_files = list(results_dir.glob("masks/final_mask_*.png"))
        if not mask_files:
            mask_files = list(results_dir.glob("**/*mask*.png"))
        
        if not mask_files:
            raise FileNotFoundError("未找到生成的mask文件")
        
        # 选择最新的文件
        latest_mask = max(mask_files, key=lambda x: x.stat().st_mtime)
        
        print(f"📁 找到结果文件:")
        print(f"   - Mask: {latest_mask}")
        print(f"   - 提示: 如果尺寸不匹配，请检查inference.py中的mask恢复逻辑")
        
        return str(latest_mask)
    
    finally:
        # 清理临时文件
        try:
            os.unlink(temp_inference.name)
        except:
            pass

def load_from_config(base_name):
    """从配置文件加载路径信息"""
    config_path = f"{base_name}_config.json"
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"配置文件不存在: {config_path}")
    
    with open(config_path, 'r', encoding='utf-8') as f:
        config = json.load(f)
    
    original_image_path = config['original_image_path']
    mask_path = config['mask_path']
    
    if not os.path.exists(original_image_path):
        raise FileNotFoundError(f"配置中的原图不存在: {original_image_path}")
    if not os.path.exists(mask_path):
        raise FileNotFoundError(f"配置中的掩码不存在: {mask_path}")
    
    print(f"从配置文件加载:")
    print(f"- 原图: {original_image_path}")
    print(f"- 掩码: {mask_path}")
    print(f"- 时间: {config.get('timestamp', 'N/A')}")
    print(f"- 检测到连通域: {config.get('detected_components', 'N/A')} 个")
    
    return original_image_path, mask_path

def main():
    parser = argparse.ArgumentParser(
        description='可视化焊缝缺陷检测结果',
        epilog='''
使用示例:
  🚀 一键推理+可视化:
    python visualize_results.py dataset/images/1.png --run-inference
    python visualize_results.py dataset/images/1.png --run-inference --model custom_model.pth
  
  📊 现有结果可视化:
    python visualize_results.py dataset/images/1.png --mask results/masks/mask_1.png
    python visualize_results.py dataset/images/1.png  # 自动查找mask
    
  ⚙️  高级选项:
    python visualize_results.py dataset/images/1.png --run-inference --min-area 100 --output result.png
        ''',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('image', nargs='?', help='原始图像路径或基础名称')
    parser.add_argument('--mask', help='分割掩码路径 (可选，会自动查找同名mask文件)')
    parser.add_argument('--auto', action='store_true', help='自动从配置文件加载 (image参数作为基础名称)')
    parser.add_argument('--run-inference', action='store_true', help='🚀 自动运行推理并可视化结果')
    parser.add_argument('--model', help='推理使用的模型路径 (配合--run-inference使用)')
    parser.add_argument('--output', help='输出图像路径 (可选)')
    parser.add_argument('--min-area', type=int, default=MIN_DISPLAY_AREA, 
                       help=f'最小显示面积阈值 (默认: {MIN_DISPLAY_AREA})')
    parser.add_argument('--no-matplotlib', action='store_true', 
                       help='不显示matplotlib可视化窗口')
    
    args = parser.parse_args()
    
    if not args.image:
        parser.error("必须提供图像路径或基础名称")
    
    # 使用局部变量而不是全局变量
    min_area_threshold = args.min_area
    
    try:
        # 根据参数选择加载方式
        if args.run_inference:
            print(f"🚀 自动推理模式: {args.image}")
            # 自动运行推理并获取结果
            mask_path = run_inference_and_get_results(args.image, args.model)
            original_image, mask = load_images(args.image, mask_path)
            
        elif args.auto:
            print(f"自动模式: 从配置文件加载 {args.image}")
            image_path, mask_path = load_from_config(args.image)
            original_image, mask = load_images(image_path, mask_path)
        else:
            print(f"手动模式: 加载图像 {args.image}")
            original_image, mask = load_images(args.image, args.mask)
        
        print(f"原始图像尺寸: {original_image.shape}")
        print(f"分割掩码尺寸: {mask.shape}")
        
        # 检查尺寸是否匹配
        if original_image.shape[:2] != mask.shape[:2]:
            print(f"⚠️  警告: 图像和掩码尺寸不匹配!")
            print(f"   - 原始图像: {original_image.shape}")
            print(f"   - 分割掩码: {mask.shape}")
            
            # 如果是自动推理模式，这可能是因为前置处理没有正确恢复
            if args.run_inference:
                print(f"   - 这可能是X射线前置处理恢复的问题")
        else:
            print(f"✅ 图像和掩码尺寸匹配")
        
        # 分析连通域
        print("分析连通域...")
        components = analyze_connected_components(mask, min_area_threshold)
        
        # 打印统计信息
        print_component_statistics(components, min_area_threshold)
        
        # 创建标注图像
        annotated_image = draw_component_annotations(original_image, components)
        
        # 保存结果
        if args.output:
            cv2.imwrite(args.output, annotated_image)
            print(f"标注结果已保存到: {args.output}")
        
        # 显示结果
        if not args.no_matplotlib:
            print("显示可视化结果...")
            fig = create_matplotlib_visualization(original_image, mask, components)
            plt.show()
        
        print("完成!")
        
    except Exception as e:
        print(f"错误: {e}")
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())