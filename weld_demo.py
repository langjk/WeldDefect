#!/usr/bin/env python3
"""
焊缝缺陷检测 · 功能演示程序
简洁浅色界面：上传 CT 图像 → 语义分割 → 基础缺陷判定
算法复用 inference_engine.WeldInferenceEngine，本文件只负责交互与展示。
"""

import sys
import os
from datetime import datetime
from pathlib import Path

# 算法模块内部有含 emoji 的 print，在 Windows gbk 控制台会抛 UnicodeEncodeError
# 并导致推理线程崩溃。这里强制标准输出为 UTF-8，容错处理。
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import cv2
import numpy as np

import matplotlib
matplotlib.use("Qt5Agg")
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
# 让 matplotlib 正常显示中文标题
matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "sans-serif"]
matplotlib.rcParams["axes.unicode_minus"] = False

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QFileDialog, QSlider, QSpinBox, QProgressBar,
    QTabWidget, QFrame, QSizePolicy, QGridLayout, QSplitter,
    QTableWidget, QTableWidgetItem, QHeaderView, QAbstractItemView,
    QMessageBox, QGraphicsDropShadowEffect, QAction, QStatusBar, QToolTip,
    QMenu,
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QFont, QColor, QCursor


def rgba(hex_color, alpha):
    """#rrggbb + alpha(0-1) -> 'rgba(r,g,b,a)'（Qt 样式表可用）"""
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"

from inference_engine import WeldInferenceEngine


def resource_path(filename):
    """Return a resource path that works in source and PyInstaller builds."""
    base_dir = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
    return str(base_dir / filename)


# ------------------------------------------------------------------ 主题
COLORS = {
    "bg":        "#f4f6fb",
    "surface":   "#ffffff",
    "border":    "#e3e8f0",
    "text":      "#1f2a37",
    "muted":     "#6b7686",
    "accent":    "#2f6bff",
    "accent_hi": "#1d5bf0",
    "success":   "#12b76a",
    "danger":    "#f04438",
    "warning":   "#f79009",
}

STYLE = f"""
    QMainWindow, QWidget#root {{ background-color: {COLORS['bg']}; }}
    QWidget {{
        color: {COLORS['text']};
        font-family: "Microsoft YaHei", "Segoe UI", sans-serif;
        font-size: 10pt;
    }}
    QFrame#card {{
        background-color: {COLORS['surface']};
        border: 1px solid {COLORS['border']};
        border-radius: 12px;
    }}
    QLabel#cardTitle {{
        font-size: 10.5pt; font-weight: 600; color: {COLORS['text']};
    }}
    QLabel#muted {{ color: {COLORS['muted']}; font-size: 9pt; }}

    QPushButton {{
        background-color: {COLORS['surface']};
        border: 1px solid {COLORS['border']};
        border-radius: 8px;
        padding: 9px 16px;
        color: {COLORS['text']};
        font-weight: 500;
    }}
    QPushButton:hover {{ border-color: {COLORS['accent']}; color: {COLORS['accent']}; }}
    QPushButton:disabled {{ color: #aab2c0; border-color: {COLORS['border']}; }}

    QPushButton#primary {{
        background-color: {COLORS['accent']};
        border: none; color: #ffffff; font-weight: 600;
        padding: 11px 16px;
    }}
    QPushButton#primary:hover {{ background-color: {COLORS['accent_hi']}; }}
    QPushButton#primary:disabled {{ background-color: #b9c6e6; color: #eef2fb; }}

    QSlider::groove:horizontal {{
        height: 6px; background: #e6ebf3; border-radius: 3px;
    }}
    QSlider::sub-page:horizontal {{
        height: 6px; background: {COLORS['accent']}; border-radius: 3px;
    }}
    QSlider::handle:horizontal {{
        background: #ffffff; border: 2px solid {COLORS['accent']};
        width: 16px; height: 16px; margin: -6px 0; border-radius: 9px;
    }}
    QSpinBox {{
        background: {COLORS['surface']}; border: 1px solid {COLORS['border']};
        border-radius: 6px; padding: 4px 6px;
    }}
    QSpinBox:focus {{ border-color: {COLORS['accent']}; }}

    QProgressBar {{
        border: none; border-radius: 6px; background: #e6ebf3;
        height: 8px; text-align: center; color: transparent;
    }}
    QProgressBar::chunk {{ background: {COLORS['accent']}; border-radius: 6px; }}

    QTabWidget::pane {{
        border: 1px solid {COLORS['border']};
        border-radius: 12px; background: {COLORS['surface']}; top: -1px;
    }}
    QTabBar::tab {{
        background: transparent; color: {COLORS['muted']};
        padding: 8px 20px; margin-right: 4px;
        border: none; border-bottom: 2px solid transparent; font-weight: 500;
    }}
    QTabBar::tab:selected {{ color: {COLORS['accent']}; border-bottom: 2px solid {COLORS['accent']}; }}
    QTabBar::tab:hover {{ color: {COLORS['text']}; }}
"""


# ------------------------------------------------------------------ 推理线程
class InferenceThread(QThread):
    progress = pyqtSignal(str, float)       # 文本, 百分比
    finished_ok = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, image_path, engine, params):
        super().__init__()
        self.image_path = image_path
        self.engine = engine
        self.params = params

    def _cb(self, message, overall, scale_progress, scale_index, window_size):
        self.progress.emit(message, overall)

    def run(self):
        try:
            self.engine.set_progress_callback(self._cb)
            result = self.engine.full_inference(self.image_path, self.params)
            self.finished_ok.emit(result)
        except Exception as e:
            self.failed.emit(str(e))


# ------------------------------------------------------------------ 图像画布
class ImageCanvas(QWidget):
    defect_selected = pyqtSignal(int)

    def __init__(self, placeholder="等待载入图像…", toolbar=True):
        super().__init__()
        self.placeholder = placeholder
        self._selected_idx = -1
        self._hover_idx = -1
        self.setFocusPolicy(Qt.StrongFocus)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(4)
        self.figure = Figure(facecolor=COLORS["surface"])
        self.canvas = FigureCanvas(self.figure)
        if toolbar:
            tb = NavigationToolbar(self.canvas, self)
            tb.setStyleSheet(f"background:{COLORS['surface']};border:none;")
            layout.addWidget(tb)
        layout.addWidget(self.canvas)
        self.clear()

    def _fresh_ax(self):
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        ax.set_facecolor(COLORS["surface"])
        ax.axis("off")
        return ax

    def clear(self):
        self._boxes = []
        self._defects = []
        self._selected_idx = -1
        self._hover_idx = -1
        ax = self._fresh_ax()
        ax.text(0.5, 0.5, self.placeholder, ha="center", va="center",
                fontsize=13, color=COLORS["muted"], transform=ax.transAxes)
        self.canvas.draw()

    def show_gray(self, image, title=""):
        ax = self._fresh_ax()
        ax.imshow(image, cmap="gray")
        if title:
            ax.set_title(title, fontsize=12, color=COLORS["text"], pad=8)
        self.figure.tight_layout(pad=0.4)
        self.canvas.draw()

    def show_overlay(self, base_gray, mask, title="", alpha=0.55):
        ax = self._fresh_ax()
        ax.imshow(base_gray, cmap="gray")
        overlay = np.zeros((*mask.shape, 4), dtype=np.float32)
        overlay[..., 0] = 0.94      # 红
        overlay[..., 1] = 0.27
        overlay[..., 2] = 0.22
        overlay[..., 3] = alpha * (mask > 0).astype(np.float32)
        ax.imshow(overlay, interpolation="none")
        if title:
            ax.set_title(title, fontsize=12, color=COLORS["text"], pad=8)
        self.figure.tight_layout(pad=0.4)
        self.canvas.draw()

    def show_heatmap(self, prob, title=""):
        from mpl_toolkits.axes_grid1 import make_axes_locatable
        ax = self._fresh_ax()
        im = ax.imshow(prob, cmap="inferno", vmin=0.0, vmax=1.0)
        # 用 make_axes_locatable 让 colorbar 占用固定轴，避免主图被挤偏
        cax = make_axes_locatable(ax).append_axes("right", size="3.5%", pad=0.08)
        cbar = self.figure.colorbar(im, cax=cax)
        cbar.ax.tick_params(labelsize=8, colors=COLORS["muted"])
        cbar.outline.set_edgecolor(COLORS["border"])
        if title:
            ax.set_title(title, fontsize=12, color=COLORS["text"], pad=8)
        self.figure.subplots_adjust(left=0.02, right=0.92, top=0.93, bottom=0.02)
        self.canvas.draw()

    # ---- 缺陷框选 + 悬停详情 ----
    def render_defects(self, base_gray, mask, defects, alpha=0.45):
        ax = self._fresh_ax()
        self._hover_ax = ax
        self._defects = defects
        ax.imshow(base_gray, cmap="gray")
        overlay = np.zeros((*mask.shape, 4), dtype=np.float32)
        overlay[..., 0] = 0.94
        overlay[..., 1] = 0.27
        overlay[..., 2] = 0.22
        overlay[..., 3] = alpha * (mask > 0).astype(np.float32)
        ax.imshow(overlay, interpolation="none")

        self._boxes = []
        for i, d in enumerate(defects):
            rect = Rectangle((d["x"] - 1, d["y"] - 1), d["w"] + 2, d["h"] + 2,
                             fill=False, edgecolor=COLORS["accent"],
                             linewidth=1.3, alpha=0.95)
            ax.add_patch(rect)
            tag = ax.text(d["x"] - 1, d["y"] - 3, str(i + 1),
                          fontsize=7.5, color="white", ha="left", va="bottom",
                          bbox=dict(boxstyle="round,pad=0.15",
                                    fc=COLORS["accent"], ec="none", alpha=0.95))
            self._boxes.append((rect, tag))

        ax.set_title("缺陷框选（鼠标悬停查看详情）", fontsize=12,
                     color=COLORS["text"], pad=8)
        self.figure.tight_layout(pad=0.4)
        self._selected_idx = -1
        self._hover_idx = -1
        if not getattr(self, "_hover_connected", False):
            self.canvas.mpl_connect("motion_notify_event", self._on_hover)
            self.canvas.mpl_connect("button_press_event", self._on_click)
            self._hover_connected = True
        self.canvas.draw()

    @property
    def selected_index(self):
        return self._selected_idx

    def _style_box(self, i, state="normal"):
        rect, tag = self._boxes[i]
        if state == "selected":
            color, width = COLORS["warning"], 2.6
        elif state == "hover":
            color, width = COLORS["accent_hi"], 2.0
        else:
            color, width = COLORS["accent"], 1.3
        rect.set_edgecolor(color)
        rect.set_linewidth(width)
        tag.get_bbox_patch().set_facecolor(color)

    def _refresh_box_styles(self):
        for i in range(len(getattr(self, "_boxes", []))):
            if i == self._selected_idx:
                state = "selected"
            elif i == self._hover_idx:
                state = "hover"
            else:
                state = "normal"
            self._style_box(i, state)

    def highlight(self, i):
        """供外部（点击表格行）高亮某个缺陷框"""
        if not getattr(self, "_boxes", None):
            return
        if 0 <= i < len(self._boxes):
            self._selected_idx = i
        else:
            self._selected_idx = -1
        self._refresh_box_styles()
        self.canvas.draw_idle()

    def _hit_test(self, x, y):
        hit, smallest = -1, None
        for i, d in enumerate(getattr(self, "_defects", [])):
            if d["x"] <= x <= d["x"] + d["w"] and d["y"] <= y <= d["y"] + d["h"]:
                if smallest is None or d["area"] < smallest:
                    smallest, hit = d["area"], i
        return hit

    def _on_click(self, event):
        if event.button != 1 or event.inaxes is not getattr(self, "_hover_ax", None):
            return
        if event.xdata is None or event.ydata is None:
            return
        hit = self._hit_test(event.xdata, event.ydata)
        self.highlight(hit)
        if hit >= 0:
            self.setFocus(Qt.MouseFocusReason)
            self.defect_selected.emit(hit)

    def _on_hover(self, event):
        if not getattr(self, "_boxes", None):
            return
        if event.inaxes is not self._hover_ax or event.xdata is None:
            if self._hover_idx >= 0:
                self._hover_idx = -1
                self._refresh_box_styles()
                self.canvas.draw_idle()
            QToolTip.hideText()
            return

        x, y = event.xdata, event.ydata
        hit = self._hit_test(x, y)

        if hit == self._hover_idx:
            return
        self._hover_idx = hit
        self._refresh_box_styles()
        if hit >= 0:
            d = self._defects[hit]
            QToolTip.showText(
                QCursor.pos(),
                f"<b>缺陷 #{hit + 1}</b><br>"
                f"面积：{d['area']:,} px<br>"
                f"尺寸：{d['w']} × {d['h']} px<br>"
                f"中心：({d['cx']:.0f}, {d['cy']:.0f})<br>"
                f"平均置信度：{d['conf']:.2f}")
        else:
            QToolTip.hideText()
        self.canvas.draw_idle()


# ------------------------------------------------------------------ 小工具
def make_card(title=None):
    card = QFrame()
    card.setObjectName("card")

    shadow = QGraphicsDropShadowEffect(card)
    shadow.setBlurRadius(24)
    shadow.setXOffset(0)
    shadow.setYOffset(3)
    shadow.setColor(QColor(31, 42, 55, 32))
    card.setGraphicsEffect(shadow)

    lay = QVBoxLayout(card)
    lay.setContentsMargins(16, 14, 16, 16)
    lay.setSpacing(10)
    if title:
        t = QLabel(title)
        t.setObjectName("cardTitle")
        lay.addWidget(t)
    return card, lay


# ------------------------------------------------------------------ 主窗口
class WeldDemo(QMainWindow):
    def __init__(self):
        super().__init__()
        self.engine = WeldInferenceEngine(resource_path("weld_seg_unetpp.pth"))
        self.image_path = None
        self.result = None            # full_inference 返回
        self.thread = None
        self.defects = []
        self.current_mask = None
        self.current_labels = None
        self.deleted_mask = None
        self.last_scale_count = None
        self._build_ui()
        self._load_model()

    # ---------------- UI ----------------
    def _build_ui(self):
        self.setWindowTitle("焊缝缺陷检测 · 功能演示")
        self.resize(1320, 860)
        self.setMinimumSize(1100, 720)
        self.setStyleSheet(STYLE)

        self._build_menu()

        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        outer.addWidget(self._build_header())

        body = QHBoxLayout()
        body.setContentsMargins(18, 16, 18, 18)
        body.setSpacing(16)
        body.addWidget(self._build_left(), 0)
        body.addWidget(self._build_right(), 1)
        outer.addLayout(body)

        self._build_statusbar()

    def _build_menu(self):
        mbar = self.menuBar()
        mbar.setStyleSheet(
            f"QMenuBar{{background:{COLORS['surface']};"
            f"border-bottom:1px solid {COLORS['border']};padding:2px;}}"
            f"QMenuBar::item{{padding:6px 12px;background:transparent;}}"
            f"QMenuBar::item:selected{{background:{rgba(COLORS['accent'], 0.12)};"
            f"border-radius:6px;color:{COLORS['accent']};}}"
            f"QMenu{{background:{COLORS['surface']};border:1px solid {COLORS['border']};}}"
            f"QMenu::item:selected{{background:{rgba(COLORS['accent'], 0.12)};}}")

        m_file = mbar.addMenu("文件")
        act_open = QAction("打开图像…", self)
        act_open.setShortcut("Ctrl+O")
        act_open.triggered.connect(self.on_upload)
        m_file.addAction(act_open)

        self.act_export = QAction("导出报告…", self)
        self.act_export.setShortcut("Ctrl+S")
        self.act_export.setEnabled(False)
        self.act_export.triggered.connect(self.on_export)
        m_file.addAction(self.act_export)
        m_file.addSeparator()
        act_quit = QAction("退出", self)
        act_quit.setShortcut("Ctrl+Q")
        act_quit.triggered.connect(self.close)
        m_file.addAction(act_quit)

        m_edit = mbar.addMenu("编辑")
        self.act_delete_defect = QAction("删除选中缺陷", self)
        self.act_delete_defect.setShortcut("Delete")
        self.act_delete_defect.triggered.connect(self.delete_selected_defect)
        m_edit.addAction(self.act_delete_defect)

        m_help = mbar.addMenu("帮助")
        act_about = QAction("关于", self)
        act_about.triggered.connect(self._show_about)
        m_help.addAction(act_about)

    def _build_statusbar(self):
        sb = QStatusBar()
        sb.setStyleSheet(
            f"QStatusBar{{background:{COLORS['surface']};"
            f"border-top:1px solid {COLORS['border']};color:{COLORS['muted']};}}"
            f"QStatusBar::item{{border:none;}}")
        self.setStatusBar(sb)
        self.sb_device = QLabel("　")
        sb.addWidget(self.sb_device)
        sb.addPermanentWidget(QLabel("焊缝缺陷智能检测系统  v1.0"))

    def _show_about(self):
        QMessageBox.about(
            self, "关于",
            "<b>焊缝缺陷智能检测系统</b><br>版本 1.0<br><br>"
            "基于深度学习（UNet++）的焊缝 X 射线 / CT 图像<br>"
            "气孔缺陷语义分割与自动判定演示。")

    def _build_header(self):
        bar = QFrame()
        bar.setStyleSheet(
            f"background:{COLORS['surface']};border-bottom:1px solid {COLORS['border']};")
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(22, 14, 22, 14)

        accent = QFrame()
        accent.setFixedSize(6, 30)
        accent.setStyleSheet(f"background:{COLORS['accent']};border-radius:3px;")
        lay.addWidget(accent)

        box = QVBoxLayout()
        box.setSpacing(1)
        title = QLabel("焊缝缺陷智能检测")
        title.setStyleSheet("font-size:16pt;font-weight:700;")
        sub = QLabel("CT / X 射线图像 · 语义分割 · 缺陷基础判定")
        sub.setObjectName("muted")
        box.addWidget(title)
        box.addWidget(sub)
        lay.addLayout(box)
        lay.addStretch()

        self.model_badge = QLabel("模型：加载中…")
        self.model_badge.setObjectName("muted")
        lay.addWidget(self.model_badge)
        return bar

    def _build_left(self):
        panel = QWidget()
        panel.setFixedWidth(340)
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(14)

        # 图像
        card, cl = make_card("① 载入图像")
        self.upload_btn = QPushButton("选择 CT 图片")
        self.upload_btn.clicked.connect(self.on_upload)
        cl.addWidget(self.upload_btn)
        self.file_label = QLabel("尚未选择文件")
        self.file_label.setObjectName("muted")
        self.file_label.setWordWrap(True)
        cl.addWidget(self.file_label)
        lay.addWidget(card)

        # 检测
        card, cl = make_card("② 开始检测")
        self.run_btn = QPushButton("运行缺陷检测")
        self.run_btn.setObjectName("primary")
        self.run_btn.setEnabled(False)
        self.run_btn.clicked.connect(self.on_run)
        cl.addWidget(self.run_btn)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setVisible(False)
        cl.addWidget(self.progress)
        self.status_label = QLabel("就绪")
        self.status_label.setObjectName("muted")
        self.status_label.setWordWrap(True)
        cl.addWidget(self.status_label)
        lay.addWidget(card)

        # 判定设置
        card, cl = make_card("③ 判定设置")
        thr_row = QHBoxLayout()
        thr_row.addWidget(QLabel("检测阈值"))
        thr_row.addStretch()
        self.thr_value = QLabel("0.40")
        self.thr_value.setStyleSheet(f"color:{COLORS['accent']};font-weight:600;")
        thr_row.addWidget(self.thr_value)
        cl.addLayout(thr_row)
        self.thr_slider = QSlider(Qt.Horizontal)
        self.thr_slider.setRange(5, 90)
        self.thr_slider.setValue(40)
        self.thr_slider.valueChanged.connect(self.on_threshold_changed)
        cl.addWidget(self.thr_slider)

        area_row = QHBoxLayout()
        area_row.addWidget(QLabel("最小缺陷面积 (px)"))
        area_row.addStretch()
        self.area_spin = QSpinBox()
        self.area_spin.setRange(0, 5000)
        self.area_spin.setSingleStep(10)
        self.area_spin.setValue(100)
        self.area_spin.valueChanged.connect(self.refresh_from_prob)
        area_row.addWidget(self.area_spin)
        cl.addLayout(area_row)

        scale_row = QHBoxLayout()
        scale_row.addWidget(QLabel("尺度数量"))
        scale_row.addStretch()
        self.scale_count_spin = QSpinBox()
        self.scale_count_spin.setRange(1, 4)
        self.scale_count_spin.setValue(4)
        self.scale_count_spin.setSuffix(" 个")
        scale_row.addWidget(self.scale_count_spin)
        cl.addLayout(scale_row)

        hint = QLabel("检测后可实时调节，无需重新推理")
        hint.setObjectName("muted")
        cl.addWidget(hint)
        lay.addWidget(card)

        # 判定结果
        lay.addWidget(self._build_verdict_card())
        lay.addStretch()
        return panel

    def _build_verdict_card(self):
        card, cl = make_card("判定结果")
        self.verdict_badge = QLabel("待检测")
        self.verdict_badge.setAlignment(Qt.AlignCenter)
        self._set_badge("待检测", COLORS["muted"])
        cl.addWidget(self.verdict_badge)

        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(8)
        self.stat_labels = {}
        stats = [("缺陷数量", "count"), ("缺陷总面积", "area"),
                 ("面积占比", "ratio"), ("最大缺陷", "maxarea")]
        for i, (name, key) in enumerate(stats):
            k = QLabel(name)
            k.setObjectName("muted")
            v = QLabel("—")
            v.setStyleSheet("font-size:12pt;font-weight:600;")
            grid.addWidget(k, i, 0)
            grid.addWidget(v, i, 1, Qt.AlignRight)
            self.stat_labels[key] = v
        cl.addLayout(grid)

        self.export_btn = QPushButton("导出检测报告")
        self.export_btn.setEnabled(False)
        self.export_btn.clicked.connect(self.on_export)
        cl.addWidget(self.export_btn)
        return card

    def _set_badge(self, text, color):
        self.verdict_badge.setText(text)
        self.verdict_badge.setMinimumHeight(52)
        self.verdict_badge.setStyleSheet(
            f"background:{rgba(color, 0.12)};color:{color};"
            f"border:1px solid {rgba(color, 0.45)};"
            f"border-radius:10px;padding:12px;font-size:13.5pt;font-weight:700;")

    def _build_right(self):
        splitter = QSplitter(Qt.Vertical)
        splitter.setChildrenCollapsible(False)
        splitter.setHandleWidth(10)

        self.tabs = QTabWidget()
        self.canvas_original = ImageCanvas("请先在左侧选择 CT 图片")
        self.canvas_overlay = ImageCanvas("检测后显示缺陷叠加")
        self.canvas_mask = ImageCanvas("检测后显示分割掩码")
        self.canvas_heat = ImageCanvas("检测后显示置信度热力图")
        self.canvas_overlay.defect_selected.connect(self.on_overlay_defect_selected)
        self.tabs.addTab(self.canvas_original, "原始图像")
        self.tabs.addTab(self.canvas_overlay, "缺陷叠加")
        self.tabs.addTab(self.canvas_mask, "分割掩码")
        self.tabs.addTab(self.canvas_heat, "置信度热力图")
        splitter.addWidget(self.tabs)

        # 缺陷清单
        card, cl = make_card("缺陷清单")
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(
            ["编号", "面积 (px)", "中心 X", "中心 Y", "平均置信度"])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setContextMenuPolicy(Qt.CustomContextMenu)
        self.table.setAlternatingRowColors(True)
        self.table.setShowGrid(False)
        self.table.verticalHeader().setDefaultSectionSize(32)
        self.table.setStyleSheet(
            f"QTableWidget{{border:none;background:{COLORS['surface']};"
            f"alternate-background-color:#f7f9fc;}}"
            f"QTableWidget::item{{padding:4px;border:none;}}"
            f"QTableWidget::item:selected{{"
            f"background:{rgba(COLORS['accent'], 0.16)};color:{COLORS['text']};}}"
            f"QHeaderView::section{{background:#eef2f9;border:none;"
            f"border-bottom:1px solid {COLORS['border']};"
            f"padding:8px 6px;color:{COLORS['muted']};font-weight:600;}}")
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.itemSelectionChanged.connect(self.on_defect_selected)
        self.table.customContextMenuRequested.connect(self.show_table_context_menu)
        cl.addWidget(self.table)
        splitter.addWidget(card)

        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([560, 200])
        return splitter

    # ---------------- 逻辑 ----------------
    def _load_model(self):
        ok = self.engine.load_model()
        if ok:
            dev = str(self.engine.device).upper()
            self.model_badge.setText(f"● 模型已就绪 · {dev}")
            self.model_badge.setStyleSheet(f"color:{COLORS['success']};font-weight:600;")
            self.sb_device.setText(f"  运算设备：{dev}   |   模型：UNet++")
        else:
            self.model_badge.setText("● 模型加载失败")
            self.model_badge.setStyleSheet(f"color:{COLORS['danger']};font-weight:600;")
            self.sb_device.setText("  模型加载失败")

    def on_upload(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择 CT 图片", "",
            "图片文件 (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)")
        if not path:
            return
        self.image_path = path
        self.result = None
        self.file_label.setText(os.path.basename(path))
        self.file_label.setStyleSheet(f"color:{COLORS['text']};")
        self.run_btn.setEnabled(self.engine.model is not None)

        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            self._status("无法读取该图片", COLORS["danger"])
            return
        self.canvas_original.show_gray(img, "原始图像")
        self.canvas_overlay.clear()
        self.canvas_mask.clear()
        self.canvas_heat.clear()
        self.table.setRowCount(0)
        self.defects = []
        self.current_labels = None
        self.deleted_mask = None
        self.export_btn.setEnabled(False)
        self.act_export.setEnabled(False)
        self._reset_verdict()
        self._status(f"已载入 {img.shape[1]}×{img.shape[0]}，可开始检测")

    def on_run(self):
        if not self.image_path or self.engine.model is None:
            return
        self.run_btn.setEnabled(False)
        self.upload_btn.setEnabled(False)
        self.scale_count_spin.setEnabled(False)
        self.progress.setVisible(True)
        self.progress.setValue(0)
        self._status("正在推理…")

        scale_count = self.scale_count_spin.value()
        self.last_scale_count = scale_count
        scale_ratios = [0.9, 0.7, 0.5, 0.3][:scale_count]
        scale_weights = [1.3, 2.7, 4.0, 3.0][:scale_count]
        params = {
            "enable_xray_preprocessing": True,
            "xray_margin_ratio": 0.05,
            "window_size_ratios": scale_ratios,
            "scale_weights": scale_weights,
            "overlap_ratio": 0.5,
            "probability_threshold": self.thr_slider.value() / 100.0,
            "min_area_threshold": self.area_spin.value(),
            "max_area_threshold": 100000,
        }
        self.thread = InferenceThread(self.image_path, self.engine, params)
        self.thread.progress.connect(self.on_progress)
        self.thread.finished_ok.connect(self.on_finished)
        self.thread.failed.connect(self.on_failed)
        self.thread.start()

    def on_progress(self, message, pct):
        self.progress.setValue(int(pct))
        self._status(message)

    def on_finished(self, result):
        self.result = result
        self.progress.setVisible(False)
        self.run_btn.setEnabled(True)
        self.upload_btn.setEnabled(True)
        self.scale_count_spin.setEnabled(True)
        self.deleted_mask = np.zeros_like(result["merged_prob"], dtype=np.uint8)
        self._status("检测完成", COLORS["success"])
        self.refresh_from_prob()

    def on_failed(self, msg):
        self.progress.setVisible(False)
        self.run_btn.setEnabled(True)
        self.upload_btn.setEnabled(True)
        self.scale_count_spin.setEnabled(True)
        self._status(f"检测失败：{msg}", COLORS["danger"])

    # 依据概率图 + 当前阈值/面积，实时重算掩码、判定与展示
    def refresh_from_prob(self):
        if self.result is None:
            return
        thr = self.thr_slider.value() / 100.0
        min_area = self.area_spin.value()
        prob = self.result["merged_prob"]

        binary = (prob > thr).astype(np.uint8)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        if self.deleted_mask is not None and self.deleted_mask.shape == binary.shape:
            binary[self.deleted_mask > 0] = 0

        num, labels, stats, centroids = cv2.connectedComponentsWithStats(binary)
        defects = []
        for i in range(1, num):
            a = int(stats[i, cv2.CC_STAT_AREA])
            if a < min_area:
                binary[labels == i] = 0
                continue
            cx, cy = centroids[i]
            conf = float(prob[labels == i].mean())
            defects.append({
                "area": a, "cx": cx, "cy": cy, "conf": conf,
                "_label_id": i,
                "x": int(stats[i, cv2.CC_STAT_LEFT]),
                "y": int(stats[i, cv2.CC_STAT_TOP]),
                "w": int(stats[i, cv2.CC_STAT_WIDTH]),
                "h": int(stats[i, cv2.CC_STAT_HEIGHT]),
            })

        # 按面积从大到小排序，重新编号
        defects.sort(key=lambda d: d["area"], reverse=True)
        self.defects = defects
        self.current_labels = labels

        mask = (binary * 255).astype(np.uint8)
        self.current_mask = mask
        base = self.result["original_image"]
        self.canvas_overlay.render_defects(base, mask, defects)
        self.canvas_mask.show_gray(mask, "分割掩码")
        self.canvas_heat.show_heatmap(prob, "模型置信度分布")
        self._fill_table(defects)
        self._update_verdict(defects)
        self.export_btn.setEnabled(True)
        self.act_export.setEnabled(True)

    def _fill_table(self, defects):
        self.table.setRowCount(len(defects))
        for row, d in enumerate(defects):
            cells = [str(row + 1), f"{d['area']:,}",
                     f"{d['cx']:.0f}", f"{d['cy']:.0f}", f"{d['conf']:.2f}"]
            for col, text in enumerate(cells):
                item = QTableWidgetItem(text)
                item.setTextAlignment(Qt.AlignCenter)
                self.table.setItem(row, col, item)

    def on_defect_selected(self):
        rows = self.table.selectionModel().selectedRows()
        if not rows or self.result is None:
            return
        self.tabs.setCurrentWidget(self.canvas_overlay)
        self.canvas_overlay.highlight(rows[0].row())

    def on_overlay_defect_selected(self, index):
        if 0 <= index < self.table.rowCount():
            self.table.selectRow(index)
            item = self.table.item(index, 0)
            if item is not None:
                self.table.scrollToItem(item, QAbstractItemView.PositionAtCenter)

    def show_table_context_menu(self, pos):
        row = self.table.rowAt(pos.y())
        if row < 0:
            return
        self.table.selectRow(row)
        menu = QMenu(self.table)
        delete_action = menu.addAction("删除该缺陷")
        chosen = menu.exec_(self.table.viewport().mapToGlobal(pos))
        if chosen is delete_action:
            self.delete_defect(row)

    def delete_selected_defect(self):
        rows = self.table.selectionModel().selectedRows()
        if not rows:
            return
        if not (self.table.hasFocus() or self.tabs.currentWidget() is self.canvas_overlay):
            return
        self.delete_defect(rows[0].row())

    def delete_defect(self, index):
        if not (0 <= index < len(self.defects)) or self.current_labels is None:
            return
        defect = self.defects[index]
        component = (self.current_labels == defect["_label_id"]).astype(np.uint8)
        if not np.any(component):
            return
        suppression_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        component = cv2.dilate(component, suppression_kernel, iterations=1)
        if self.deleted_mask is None or self.deleted_mask.shape != component.shape:
            self.deleted_mask = np.zeros_like(component, dtype=np.uint8)
        self.deleted_mask = cv2.bitwise_or(self.deleted_mask, component)
        removed_number = index + 1
        self.refresh_from_prob()
        if self.table.rowCount():
            self.table.selectRow(min(index, self.table.rowCount() - 1))
        self._status(f"已删除缺陷 #{removed_number}，统计结果已更新", COLORS["success"])

    def _update_verdict(self, defects):
        areas = [d["area"] for d in defects]
        count = len(areas)
        total = int(sum(areas))
        largest = int(max(areas)) if areas else 0
        weld_area = int(self.result["processed_image"].size)
        ratio = (total / weld_area * 100) if weld_area else 0.0

        self.stat_labels["count"].setText(str(count))
        self.stat_labels["area"].setText(f"{total:,} px")
        self.stat_labels["ratio"].setText(f"{ratio:.3f} %")
        self.stat_labels["maxarea"].setText(f"{largest:,} px")

        if count == 0:
            self._set_badge("✓ 合格 · 未检出缺陷", COLORS["success"])
        elif count <= 2 and largest < 1500:
            self._set_badge(f"⚠ 关注 · {count} 处轻微缺陷", COLORS["warning"])
        else:
            self._set_badge(f"✗ 不合格 · {count} 处缺陷", COLORS["danger"])

    def _reset_verdict(self):
        self._set_badge("待检测", COLORS["muted"])
        for v in self.stat_labels.values():
            v.setText("—")

    def on_threshold_changed(self, val):
        self.thr_value.setText(f"{val / 100.0:.2f}")
        self.refresh_from_prob()

    def on_export(self):
        if self.result is None:
            return
        base = os.path.splitext(os.path.basename(self.image_path))[0]
        path, _ = QFileDialog.getSaveFileName(
            self, "导出检测报告", f"{base}_报告.png", "PNG 图片 (*.png)")
        if not path:
            return
        try:
            # 叠加图（含缺陷框）
            self.canvas_overlay.render_defects(
                self.result["original_image"], self.current_mask, self.defects)
            self.canvas_overlay.figure.savefig(
                path, dpi=150, facecolor=COLORS["surface"], bbox_inches="tight")
            # 文本报告
            txt_path = os.path.splitext(path)[0] + ".txt"
            self._write_report(txt_path)
            self._status(f"报告已导出：{os.path.basename(path)}", COLORS["success"])
            QMessageBox.information(
                self, "导出成功",
                f"已保存：\n{path}\n{txt_path}")
        except Exception as e:
            self._status(f"导出失败：{e}", COLORS["danger"])

    def _write_report(self, txt_path):
        verdict = self.verdict_badge.text()
        lines = [
            "焊缝缺陷检测报告",
            "=" * 40,
            f"图像文件 : {os.path.basename(self.image_path)}",
            f"检测时间 : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"检测阈值 : {self.thr_slider.value() / 100.0:.2f}",
            f"最小面积 : {self.area_spin.value()} px",
            f"尺度数量 : {self.last_scale_count or self.scale_count_spin.value()}",
            "",
            f"判定结果 : {verdict}",
            f"缺陷数量 : {self.stat_labels['count'].text()}",
            f"缺陷总面积: {self.stat_labels['area'].text()}",
            f"面积占比 : {self.stat_labels['ratio'].text()}",
            f"最大缺陷 : {self.stat_labels['maxarea'].text()}",
            "",
            "缺陷清单",
            "-" * 40,
            f"{'编号':<6}{'面积(px)':<12}{'中心X':<8}{'中心Y':<8}{'置信度':<8}",
        ]
        for i, d in enumerate(self.defects, 1):
            lines.append(
                f"{i:<8}{d['area']:<14}{d['cx']:<10.0f}{d['cy']:<10.0f}{d['conf']:<8.2f}")
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))

    def _status(self, text, color=None):
        ts = datetime.now().strftime("%H:%M:%S")
        self.status_label.setText(f"[{ts}] {text}")
        self.status_label.setStyleSheet(
            f"color:{color};" if color else f"color:{COLORS['muted']};")


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("焊缝缺陷检测演示")
    win = WeldDemo()
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
