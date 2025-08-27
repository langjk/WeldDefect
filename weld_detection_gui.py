#!/usr/bin/env python3
"""
焊缝缺陷检测GUI界面
基于PyQt5的可视化界面，支持实时参数调整和结果展示
"""

import sys
import os
import cv2
import numpy as np
import torch
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import matplotlib
matplotlib.use('Qt5Agg')

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, 
    QGridLayout, QLabel, QSlider, QPushButton, QFileDialog, 
    QTextEdit, QTabWidget, QGroupBox, QSpinBox, QDoubleSpinBox,
    QCheckBox, QProgressBar, QSplitter, QFrame, QScrollArea,
    QComboBox, QMessageBox
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QTimer
from PyQt5.QtGui import QFont, QPixmap, QImage

# 导入推理相关模块
from model import get_unet_model, get_unetpp_model
from xray_separation import conservative_with_separation, auto_invert_if_needed
from inference_engine import WeldInferenceEngine

class InferenceThread(QThread):
    """推理线程，避免界面卡顿"""
    progress_updated = pyqtSignal(str)
    progress_detailed = pyqtSignal(str, float, float, int, int)  # 详细进度信息
    result_ready = pyqtSignal(object)  # 传递推理结果
    error_occurred = pyqtSignal(str)
    
    def __init__(self, image_path, inference_engine, params):
        super().__init__()
        self.image_path = image_path
        self.inference_engine = inference_engine
        self.params = params
        
    def progress_callback(self, message, overall_progress, scale_progress, scale_index, window_size):
        """进度回调函数"""
        self.progress_updated.emit(message)
        self.progress_detailed.emit(message, overall_progress, scale_progress, scale_index, window_size)
    
    def run(self):
        try:
            # 设置进度回调
            self.inference_engine.set_progress_callback(self.progress_callback)
            
            # 使用推理引擎进行完整推理
            result = self.inference_engine.full_inference(self.image_path, self.params)
            
            self.result_ready.emit(result)
            
        except Exception as e:
            self.error_occurred.emit(f"推理过程出错: {str(e)}")

class ImageDisplayWidget(QWidget):
    """图像显示组件"""
    def __init__(self):
        super().__init__()
        self.init_ui()
        self.current_image = None
        
    def init_ui(self):
        layout = QVBoxLayout()
        
        # 创建matplotlib图形
        self.figure = Figure(figsize=(8, 6))
        self.canvas = FigureCanvas(self.figure)
        layout.addWidget(self.canvas)
        
        self.setLayout(layout)
        
    def display_image(self, image, title="", cmap='gray'):
        """显示图像"""
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        
        if image is not None:
            ax.imshow(image, cmap=cmap)
            ax.set_title(title)
            ax.axis('off')
            self.current_image = image
            
        self.canvas.draw()
        
    def display_overlay(self, original_image, mask, title="叠加结果", alpha=0.5):
        """显示叠加图像"""
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        
        if original_image is not None and mask is not None:
            ax.imshow(original_image, cmap='gray')
            
            # 创建彩色overlay
            overlay = np.zeros((mask.shape[0], mask.shape[1], 4), dtype=np.float32)
            overlay[..., 0] = 1.0  # 红色
            overlay[..., 3] = alpha * (mask.astype(np.float32) / 255.0)
            
            ax.imshow(overlay, interpolation="none")
            ax.set_title(title)
            ax.axis('off')
            
        self.canvas.draw()

class ParameterControlWidget(QWidget):
    """参数控制组件"""
    parameter_changed = pyqtSignal()
    
    def __init__(self):
        super().__init__()
        self.init_ui()
        
    def init_ui(self):
        layout = QVBoxLayout()
        
        # 窗口权重控制
        weights_group = QGroupBox("窗口权重设置")
        weights_layout = QGridLayout()
        
        self.weight_sliders = []
        self.weight_labels = []
        
        initial_weights = [1.3, 2.7, 4.0, 3.0]
        
        for i in range(4):
            label = QLabel(f"尺度 {i+1}:")
            slider = QSlider(Qt.Horizontal)
            slider.setRange(0, 100)
            slider.setValue(int(initial_weights[i] * 10))  # 转换为滑块值
            slider.valueChanged.connect(self.on_parameter_changed)
            
            value_label = QLabel("5.0")
            
            weights_layout.addWidget(label, i, 0)
            weights_layout.addWidget(slider, i, 1)
            weights_layout.addWidget(value_label, i, 2)
            
            self.weight_sliders.append(slider)
            self.weight_labels.append(value_label)
            
        weights_group.setLayout(weights_layout)
        layout.addWidget(weights_group)
        
        # 阈值控制
        threshold_group = QGroupBox("阈值设置")
        threshold_layout = QGridLayout()
        
        # 概率阈值
        threshold_layout.addWidget(QLabel("概率阈值:"), 0, 0)
        self.prob_threshold_slider = QSlider(Qt.Horizontal)
        self.prob_threshold_slider.setRange(0, 100)
        self.prob_threshold_slider.setValue(40)  # 0.2 * 100 = 20
        self.prob_threshold_slider.valueChanged.connect(self.on_parameter_changed)
        threshold_layout.addWidget(self.prob_threshold_slider, 0, 1)
        self.prob_threshold_label = QLabel("0.20")
        threshold_layout.addWidget(self.prob_threshold_label, 0, 2)
        
        # 最小面积阈值
        threshold_layout.addWidget(QLabel("最小面积:"), 1, 0)
        self.min_area_spinbox = QSpinBox()
        self.min_area_spinbox.setRange(1, 1000)
        self.min_area_spinbox.setValue(100)
        self.min_area_spinbox.valueChanged.connect(self.on_parameter_changed)
        threshold_layout.addWidget(self.min_area_spinbox, 1, 1)
        
        # 最大面积阈值
        threshold_layout.addWidget(QLabel("最大面积:"), 2, 0)
        self.max_area_spinbox = QSpinBox()
        self.max_area_spinbox.setRange(1000, 50000)
        self.max_area_spinbox.setValue(8000)
        self.max_area_spinbox.valueChanged.connect(self.on_parameter_changed)
        threshold_layout.addWidget(self.max_area_spinbox, 2, 1)
        
        threshold_group.setLayout(threshold_layout)
        layout.addWidget(threshold_group)
        
        # 滑动窗口设置
        window_group = QGroupBox("滑动窗口设置")
        window_layout = QVBoxLayout()
        
        # 重叠率设置
        overlap_layout = QHBoxLayout()
        overlap_layout.addWidget(QLabel("重叠率:"))
        self.overlap_ratio_slider = QSlider(Qt.Horizontal)
        self.overlap_ratio_slider.setRange(20, 90)  # 20%-90%
        self.overlap_ratio_slider.setValue(80)  # 0.8 * 100 = 80, 与inference.py一致
        self.overlap_ratio_slider.valueChanged.connect(self.on_parameter_changed)
        overlap_layout.addWidget(self.overlap_ratio_slider)
        self.overlap_ratio_label = QLabel("0.80")
        overlap_layout.addWidget(self.overlap_ratio_label)
        window_layout.addLayout(overlap_layout)
        
        window_group.setLayout(window_layout)
        layout.addWidget(window_group)
        
        # X射线前置处理
        xray_group = QGroupBox("X射线前置处理")
        xray_layout = QVBoxLayout()
        
        self.enable_xray_checkbox = QCheckBox("启用X射线前置处理")
        self.enable_xray_checkbox.setChecked(True)
        self.enable_xray_checkbox.stateChanged.connect(self.on_parameter_changed)
        xray_layout.addWidget(self.enable_xray_checkbox)
        
        margin_layout = QHBoxLayout()
        margin_layout.addWidget(QLabel("边距比例:"))
        self.margin_ratio_slider = QSlider(Qt.Horizontal)
        self.margin_ratio_slider.setRange(1, 20)
        self.margin_ratio_slider.setValue(5)  # 0.05 * 100 = 5, 与inference.py中XRAY_MARGIN_RATIO一致
        self.margin_ratio_slider.valueChanged.connect(self.on_parameter_changed)
        margin_layout.addWidget(self.margin_ratio_slider)
        self.margin_ratio_label = QLabel("0.05")
        margin_layout.addWidget(self.margin_ratio_label)
        xray_layout.addLayout(margin_layout)
        
        xray_group.setLayout(xray_layout)
        layout.addWidget(xray_group)
        
        # 更新标签
        self.update_labels()
        
        self.setLayout(layout)
        
    def on_parameter_changed(self):
        """参数变化时更新标签并发射信号"""
        self.update_labels()
        self.parameter_changed.emit()
        
    def update_labels(self):
        """更新数值标签"""
        # 更新权重标签
        for i, (slider, label) in enumerate(zip(self.weight_sliders, self.weight_labels)):
            value = slider.value() / 10.0
            label.setText(f"{value:.1f}")
            
        # 更新概率阈值标签
        prob_value = self.prob_threshold_slider.value() / 100.0
        self.prob_threshold_label.setText(f"{prob_value:.2f}")
        
        # 更新重叠率标签
        overlap_value = self.overlap_ratio_slider.value() / 100.0
        self.overlap_ratio_label.setText(f"{overlap_value:.2f}")
        
        # 更新边距比例标签
        margin_value = self.margin_ratio_slider.value() / 100.0
        self.margin_ratio_label.setText(f"{margin_value:.2f}")
        
    def get_parameters(self):
        """获取当前参数"""
        weights = [slider.value() / 10.0 for slider in self.weight_sliders]
        
        return {
            'scale_weights': weights,
            'probability_threshold': self.prob_threshold_slider.value() / 100.0,
            'min_area_threshold': self.min_area_spinbox.value(),
            'max_area_threshold': self.max_area_spinbox.value(),
            'enable_xray_preprocessing': self.enable_xray_checkbox.isChecked(),
            'xray_margin_ratio': self.margin_ratio_slider.value() / 100.0,
            'window_size_ratios': [0.9, 0.7, 0.5, 0.3],  # 与inference.py中WINDOW_SIZE_RATIOS一致
            'overlap_ratio': self.overlap_ratio_slider.value() / 100.0  # 可调整的重叠率
        }

class WeldDetectionGUI(QMainWindow):
    """主窗口"""
    def __init__(self):
        super().__init__()
        self.current_image_path = None
        self.current_result = None
        self.inference_engine = WeldInferenceEngine()
        self.init_ui()
        self.load_model()
        
    def init_ui(self):
        self.setWindowTitle("焊缝缺陷检测系统 v1.0")
        self.setGeometry(100, 100, 1600, 1000)
        
        # 创建中央部件
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # 主布局
        main_layout = QHBoxLayout()
        
        # 左侧：参数控制面板
        left_panel = QWidget()
        left_panel.setFixedWidth(350)
        left_layout = QVBoxLayout()
        
        # 文件操作
        file_group = QGroupBox("文件操作")
        file_layout = QVBoxLayout()
        
        self.upload_btn = QPushButton("选择图片")
        self.upload_btn.clicked.connect(self.upload_image)
        file_layout.addWidget(self.upload_btn)
        
        self.current_file_label = QLabel("未选择文件")
        self.current_file_label.setWordWrap(True)
        file_layout.addWidget(self.current_file_label)
        
        file_group.setLayout(file_layout)
        left_layout.addWidget(file_group)
        
        # 参数控制
        self.param_widget = ParameterControlWidget()
        self.param_widget.parameter_changed.connect(self.on_parameter_changed)
        left_layout.addWidget(self.param_widget)
        
        # 按钮区域
        button_layout = QHBoxLayout()
        
        # 更新参数按钮
        self.update_params_btn = QPushButton("更新参数")
        self.update_params_btn.clicked.connect(self.update_display_with_new_params)
        self.update_params_btn.setEnabled(False)
        self.update_params_btn.setToolTip("调整参数后点击此按钮更新显示结果")
        button_layout.addWidget(self.update_params_btn)
        
        # 执行按钮
        self.run_btn = QPushButton("开始检测")
        self.run_btn.clicked.connect(self.run_inference)
        self.run_btn.setEnabled(False)
        button_layout.addWidget(self.run_btn)
        
        left_layout.addLayout(button_layout)
        
        # 进度条组
        progress_group = QGroupBox("推理进度")
        progress_layout = QVBoxLayout()
        
        # 总进度条
        self.overall_progress_bar = QProgressBar()
        self.overall_progress_bar.setVisible(False)
        progress_layout.addWidget(QLabel("总进度:"))
        progress_layout.addWidget(self.overall_progress_bar)
        
        # 当前尺度进度条
        self.scale_progress_bar = QProgressBar()
        self.scale_progress_bar.setVisible(False)
        progress_layout.addWidget(QLabel("当前尺度:"))
        progress_layout.addWidget(self.scale_progress_bar)
        
        # 进度详情标签
        self.progress_detail_label = QLabel("")
        self.progress_detail_label.setWordWrap(True)
        self.progress_detail_label.setStyleSheet("font-size: 10px; color: #666;")
        progress_layout.addWidget(self.progress_detail_label)
        
        progress_group.setLayout(progress_layout)
        left_layout.addWidget(progress_group)
        
        # 状态显示
        self.status_text = QTextEdit()
        self.status_text.setMaximumHeight(150)
        self.status_text.setReadOnly(True)
        left_layout.addWidget(self.status_text)
        
        left_layout.addStretch()
        left_panel.setLayout(left_layout)
        
        # 右侧：显示区域
        right_panel = QWidget()
        right_layout = QVBoxLayout()
        
        # 选项卡
        self.tab_widget = QTabWidget()
        
        # 原始图像标签页
        self.original_display = ImageDisplayWidget()
        self.tab_widget.addTab(self.original_display, "原始图像")
        
        # 各尺度结果标签页
        self.scale_displays = []
        for i in range(4):
            display = ImageDisplayWidget()
            self.scale_displays.append(display)
            self.tab_widget.addTab(display, f"尺度 {i+1}")
        
        # 最终结果标签页
        self.final_display = ImageDisplayWidget()
        self.tab_widget.addTab(self.final_display, "最终结果")
        
        # 叠加结果标签页
        self.overlay_display = ImageDisplayWidget()
        self.tab_widget.addTab(self.overlay_display, "叠加显示")
        
        right_layout.addWidget(self.tab_widget)
        right_panel.setLayout(right_layout)
        
        # 添加到主布局
        main_layout.addWidget(left_panel)
        main_layout.addWidget(right_panel)
        
        central_widget.setLayout(main_layout)
        
        # 设置样式
        self.setStyleSheet("""
            QMainWindow {
                background-color: #f0f0f0;
            }
            QGroupBox {
                font-weight: bold;
                border: 2px solid #cccccc;
                border-radius: 5px;
                margin-top: 1ex;
                padding-top: 10px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px 0 5px;
            }
            QPushButton {
                background-color: #4CAF50;
                border: none;
                color: white;
                padding: 8px 16px;
                border-radius: 4px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #45a049;
            }
            QPushButton:disabled {
                background-color: #cccccc;
            }
            QTabWidget::pane {
                border: 1px solid #cccccc;
            }
            QTabBar::tab {
                background-color: #e0e0e0;
                padding: 8px;
                margin-right: 2px;
            }
            QTabBar::tab:selected {
                background-color: #4CAF50;
                color: white;
            }
        """)
        
    def load_model(self):
        """加载模型"""
        try:
            self.log_message("正在加载模型...")
            
            success = self.inference_engine.load_model()
            if success:
                self.log_message(f"模型加载成功! 设备: {self.inference_engine.device}")
            else:
                self.log_message("模型加载失败: 文件不存在或格式错误")
            
        except Exception as e:
            self.log_message(f"模型加载失败: {str(e)}")
            
    def upload_image(self):
        """上传图片"""
        file_path, _ = QFileDialog.getOpenFileName(
            self, 
            "选择图片", 
            "", 
            "图片文件 (*.png *.jpg *.jpeg *.bmp *.tiff)"
        )
        
        if file_path:
            self.current_image_path = file_path
            self.current_file_label.setText(f"当前文件: {os.path.basename(file_path)}")
            self.run_btn.setEnabled(True)
            
            # 显示原始图像
            image = cv2.imread(file_path, cv2.IMREAD_GRAYSCALE)
            if image is not None:
                self.original_display.display_image(image, "原始图像")
                self.log_message(f"图片加载成功: {image.shape}")
                
    def log_message(self, message):
        """记录日志消息"""
        self.status_text.append(f"[{self.get_timestamp()}] {message}")
        self.status_text.verticalScrollBar().setValue(
            self.status_text.verticalScrollBar().maximum()
        )
        
    def get_timestamp(self):
        """获取时间戳"""
        from datetime import datetime
        return datetime.now().strftime("%H:%M:%S")
        
    def run_inference(self):
        """运行推理"""
        if not self.current_image_path or not self.inference_engine.model:
            return
            
        self.run_btn.setEnabled(False)
        self.show_progress_bars(True)
        
        params = self.param_widget.get_parameters()
        
        # 创建推理线程
        self.inference_thread = InferenceThread(self.current_image_path, self.inference_engine, params)
        self.inference_thread.progress_updated.connect(self.log_message)
        self.inference_thread.progress_detailed.connect(self.update_progress)
        self.inference_thread.result_ready.connect(self.on_inference_complete)
        self.inference_thread.error_occurred.connect(self.on_inference_error)
        
        self.inference_thread.start()
        
    def show_progress_bars(self, visible):
        """显示或隐藏进度条"""
        self.overall_progress_bar.setVisible(visible)
        self.scale_progress_bar.setVisible(visible)
        if visible:
            self.overall_progress_bar.setValue(0)
            self.scale_progress_bar.setValue(0)
            self.progress_detail_label.setText("")
    
    def update_progress(self, message, overall_progress, scale_progress, scale_index, window_size):
        """更新详细进度"""
        self.overall_progress_bar.setValue(int(overall_progress))
        self.scale_progress_bar.setValue(int(scale_progress))
        
        # 更新详情文本
        if window_size > 0:
            detail_text = f"当前: 尺度 {scale_index + 1}, 窗口大小: {window_size}px"
        else:
            detail_text = message
        self.progress_detail_label.setText(detail_text)
        
    def on_inference_complete(self, result):
        """推理完成回调"""
        self.current_result = result
        self.show_progress_bars(False)
        self.run_btn.setEnabled(True)
        
        # 显示结果
        self.display_results(result)
        self.log_message("推理完成!")
        
    def on_inference_error(self, error_msg):
        """推理错误回调"""
        self.show_progress_bars(False)
        self.run_btn.setEnabled(True)
        self.log_message(f"错误: {error_msg}")
        
        QMessageBox.critical(self, "错误", error_msg)
        
    def display_results(self, result):
        """显示推理结果"""
        # 显示各尺度结果
        if result['scale_filtered_maps'] is not None:
            for i, (display, scale_map) in enumerate(zip(self.scale_displays, result['scale_filtered_maps'])):
                display.display_image(scale_map, f"尺度 {i+1} 结果", cmap='hot')
                
        # 显示最终结果
        self.final_display.display_image(result['final_mask'], "最终分割结果")
        
        # 显示叠加结果
        self.overlay_display.display_overlay(
            result['original_image'], 
            result['final_mask'], 
            "检测结果叠加"
        )
        
    def on_parameter_changed(self):
        """参数改变时的处理"""
        if self.current_result is not None:
            # 实时更新显示（基于当前结果和新参数）
            self.update_display_with_new_params()
            
    def update_display_with_new_params(self):
        """使用新参数更新显示"""
        if self.current_result is None:
            return
            
        params = self.param_widget.get_parameters()
        
        # 重新计算加权结果
        if self.current_result['scale_filtered_maps'] is not None:
            # 使用新的权重重新组合尺度结果
            scale_maps = self.current_result['scale_filtered_maps']
            weights = params['scale_weights']
            
            # 加权平均 - 确保数据类型一致
            weighted_result = np.zeros_like(scale_maps[0], dtype=np.float64)
            total_weight = sum(weights)
            
            for scale_map, weight in zip(scale_maps, weights):
                # 将uint8转为float64进行计算
                scale_map_float = scale_map.astype(np.float64) / 255.0
                weighted_result += scale_map_float * (weight / total_weight)
                
            # 应用新的概率阈值
            new_binary = (weighted_result > params['probability_threshold']).astype(np.uint8) * 255
            
            # 连通域过滤 - 同时过滤过小和过大的区域
            num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(new_binary)
            for i in range(1, num_labels):
                area = stats[i, cv2.CC_STAT_AREA]
                if area < params['min_area_threshold'] or area > params['max_area_threshold']:
                    new_binary[labels == i] = 0
                    
            # 更新显示
            self.final_display.display_image(new_binary, "实时更新结果")
            self.overlay_display.display_overlay(
                self.current_result['original_image'],
                new_binary,
                "实时叠加结果"
            )

def main():
    app = QApplication(sys.argv)
    
    # 设置应用程序信息
    app.setApplicationName("焊缝缺陷检测系统")
    app.setApplicationVersion("1.0")
    app.setOrganizationName("WeldDefect Detection")
    
    # 创建主窗口
    window = WeldDetectionGUI()
    window.show()
    
    sys.exit(app.exec_())

if __name__ == "__main__":
    main()