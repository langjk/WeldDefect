#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
断针 / 金属夹杂缺陷检测小软件。

打开 X 射线 TIF 图像（可多选或整个文件夹），自动检测断针并用红框圈出。
检测算法见 needle_detector.py，无需深度学习模型。
"""

import csv
import sys
from pathlib import Path

import cv2
import numpy as np
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QPointF, QRectF
from PyQt5.QtGui import QImage, QPixmap, QPen, QColor, QPolygonF, QFont, QPainter, QBrush
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QHBoxLayout, QVBoxLayout, QPushButton,
    QLabel, QListWidget, QListWidgetItem, QSlider, QProgressBar, QFileDialog,
    QGraphicsView, QGraphicsScene, QGraphicsPixmapItem, QGraphicsPolygonItem,
    QGraphicsSimpleTextItem, QTableWidget, QTableWidgetItem, QHeaderView,
    QFrame, QCheckBox, QMessageBox, QMenu, QSplitter, QAbstractItemView,
)

from needle_detector import NeedleDetector, DetectParams, load_image, to_display, draw_defects, defect_box

IMAGE_EXTS = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp"}
SAMPLE_DIR_NAME = "样例图像"

COLORS = {
    "bg": "#f4f6fb", "surface": "#ffffff", "border": "#e3e8f0", "text": "#1f2a37",
    "muted": "#6b7686", "accent": "#2f6bff", "accent_hi": "#1d5bf0",
    "success": "#12b76a", "danger": "#f04438",
}

STYLE = f"""
    QMainWindow, QWidget#root {{ background-color: {COLORS['bg']}; }}
    QWidget {{ color: {COLORS['text']}; font-family: "Microsoft YaHei", "Segoe UI", sans-serif; font-size: 10pt; }}
    QFrame#card {{ background-color: {COLORS['surface']}; border: 1px solid {COLORS['border']}; border-radius: 12px; }}
    QLabel#cardTitle {{ font-size: 10.5pt; font-weight: 600; }}
    QLabel#muted {{ color: {COLORS['muted']}; font-size: 9pt; }}
    QPushButton {{ background-color: {COLORS['surface']}; border: 1px solid {COLORS['border']};
                  border-radius: 8px; padding: 8px 14px; font-weight: 500; }}
    QPushButton:hover {{ border-color: {COLORS['accent']}; color: {COLORS['accent']}; }}
    QPushButton:disabled {{ color: #aab2c0; border-color: {COLORS['border']}; }}
    QPushButton#primary {{ background-color: {COLORS['accent']}; border: none; color: #ffffff;
                          font-weight: 600; padding: 10px 14px; }}
    QPushButton#primary:hover {{ background-color: {COLORS['accent_hi']}; }}
    QPushButton#primary:disabled {{ background-color: #b9c6e6; color: #eef2fb; }}
    QSlider::groove:horizontal {{ height: 6px; background: #e6ebf3; border-radius: 3px; }}
    QSlider::sub-page:horizontal {{ height: 6px; background: {COLORS['accent']}; border-radius: 3px; }}
    QSlider::handle:horizontal {{ background: #ffffff; border: 2px solid {COLORS['accent']};
                                 width: 16px; height: 16px; margin: -6px 0; border-radius: 9px; }}
    QProgressBar {{ border: none; border-radius: 6px; background: #e6ebf3; height: 8px;
                   text-align: center; color: transparent; }}
    QProgressBar::chunk {{ background: {COLORS['accent']}; border-radius: 6px; }}
    QListWidget, QTableWidget {{ border: 1px solid {COLORS['border']}; border-radius: 8px;
                                background: {COLORS['surface']}; }}
    QListWidget::item {{ padding: 6px 4px; }}
    QListWidget::item:selected {{ background: #e8efff; color: {COLORS['text']}; }}
    QHeaderView::section {{ background: #f7f9fc; border: none; border-bottom: 1px solid {COLORS['border']};
                           padding: 5px; color: {COLORS['muted']}; }}
"""


def app_dir() -> Path:
    """可执行文件（打包后）或脚本所在目录。"""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def make_card(title=None):
    card = QFrame()
    card.setObjectName("card")
    lay = QVBoxLayout(card)
    lay.setContentsMargins(14, 12, 14, 12)
    lay.setSpacing(8)
    if title:
        t = QLabel(title)
        t.setObjectName("cardTitle")
        lay.addWidget(t)
    return card, lay


class ImageResult:
    """一张图的检测状态：显示用 8 位图、精简后的检测器、当前缺陷列表、被手动删除的缺陷。"""

    def __init__(self, path: Path):
        self.path = path
        self.display = None
        self.detector = None
        self.defects = []
        self.removed = set()   # 手动删除的缺陷中心（取整），调阈值后仍保持删除
        self.error = None

    @property
    def ready(self):
        return self.detector is not None

    def visible_defects(self):
        return [d for d in self.defects if self._key(d) not in self.removed]

    @staticmethod
    def _key(d):
        return (int(round(d.center[0] / 8)), int(round(d.center[1] / 8)))

    def remove(self, d):
        self.removed.add(self._key(d))


class DetectThread(QThread):
    """依次对待处理图像做耗时的 prepare()。"""
    started_one = pyqtSignal(int)
    finished_one = pyqtSignal(int)
    progress = pyqtSignal(int, int)

    def __init__(self, results, indices, params):
        super().__init__()
        self.results = results
        self.indices = indices
        self.params = params
        self._stop = False

    def stop(self):
        self._stop = True

    def run(self):
        total = len(self.indices)
        for k, i in enumerate(self.indices):
            if self._stop:
                break
            r = self.results[i]
            self.started_one.emit(i)
            try:
                img = load_image(r.path)
                det = NeedleDetector(DetectParams(**vars(self.params)))
                det.prepare(img)
                r.display = to_display(img, det.mask)
                det.compact()
                r.detector = det
                r.error = None
            except Exception as e:  # noqa: BLE001  — 单张图失败不影响其余图
                r.error = str(e)
            self.finished_one.emit(i)
            self.progress.emit(k + 1, total)


class ImageView(QGraphicsView):
    """可缩放（滚轮）、拖动平移的图像视图，缺陷用矢量红框叠加。"""
    defect_clicked = pyqtSignal(int)

    def __init__(self):
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setBackgroundBrush(QBrush(QColor("#2b2f36")))
        self.setFrameShape(QFrame.NoFrame)
        self._pix = None
        self._overlays = []
        self._has_image = False

    def set_image(self, u8):
        self.scene().clear()
        self._overlays = []
        if u8 is None:
            self._pix = None
            self._has_image = False
            return
        h, w = u8.shape
        qimg = QImage(u8.data, w, h, w, QImage.Format_Grayscale8).copy()
        self._pix = QGraphicsPixmapItem(QPixmap.fromImage(qimg))
        self.scene().addItem(self._pix)
        self.scene().setSceneRect(QRectF(0, 0, w, h))
        if not self._has_image:
            self.fit()
        self._has_image = True

    def set_defects(self, defects, show=True, highlight=-1):
        for it in self._overlays:
            self.scene().removeItem(it)
        self._overlays = []
        if not show or self._pix is None:
            return
        font = QFont("Microsoft YaHei", 28, QFont.Bold)
        for idx, d in enumerate(defects):
            box = defect_box(d, pad=14)
            poly = QPolygonF([QPointF(float(x), float(y)) for x, y in box])
            color = QColor("#ffd60a") if idx == highlight else QColor("#ff3b30")
            pen = QPen(color, 3)
            pen.setCosmetic(True)  # 线宽不随缩放变化
            item = QGraphicsPolygonItem(poly)
            item.setPen(pen)
            item.setData(0, idx)
            item.setCursor(Qt.PointingHandCursor)
            self.scene().addItem(item)
            label = QGraphicsSimpleTextItem(str(idx + 1))
            label.setFont(font)
            label.setBrush(color)
            label.setPos(float(box[:, 0].max()) + 6, float(box[:, 1].min()) - 10)
            label.setFlag(QGraphicsSimpleTextItem.ItemIgnoresTransformations)
            self.scene().addItem(label)
            self._overlays += [item, label]

    def fit(self):
        if self._pix is not None:
            self.fitInView(self._pix, Qt.KeepAspectRatio)

    def focus_on(self, d, size=500):
        cx, cy = d.center
        self.fitInView(QRectF(cx - size / 2, cy - size / 2, size, size), Qt.KeepAspectRatio)

    def wheelEvent(self, e):
        f = 1.25 if e.angleDelta().y() > 0 else 0.8
        self.scale(f, f)

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            for it in self.items(e.pos()):
                if isinstance(it, QGraphicsPolygonItem) and it.data(0) is not None:
                    self.defect_clicked.emit(int(it.data(0)))
                    break
        super().mousePressEvent(e)


class NeedleDemo(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("断针 / 金属夹杂缺陷检测")
        self.resize(1500, 920)
        self.params = DetectParams()
        self.results = []
        self.current = -1
        self.thread = None
        self._build_ui()
        samples = app_dir() / SAMPLE_DIR_NAME
        if samples.is_dir():
            self.add_paths(sorted(p for p in samples.iterdir() if p.suffix.lower() in IMAGE_EXTS))

    # ------------------------------------------------------------ 界面
    def _build_ui(self):
        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)
        outer = QHBoxLayout(root)
        outer.setContentsMargins(14, 14, 14, 14)
        outer.setSpacing(12)

        # 左侧：文件与参数
        left = QVBoxLayout()
        left.setSpacing(12)
        card, lay = make_card("图像")
        row = QHBoxLayout()
        b_open = QPushButton("打开图片")
        b_open.clicked.connect(self.open_files)
        b_dir = QPushButton("打开文件夹")
        b_dir.clicked.connect(self.open_folder)
        row.addWidget(b_open)
        row.addWidget(b_dir)
        lay.addLayout(row)
        self.list = QListWidget()
        self.list.setTextElideMode(Qt.ElideMiddle)
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.list.currentRowChanged.connect(self.select_image)
        lay.addWidget(self.list, 1)
        self.btn_run = QPushButton("检测全部")
        self.btn_run.setObjectName("primary")
        self.btn_run.clicked.connect(self.run_all)
        lay.addWidget(self.btn_run)
        self.progress = QProgressBar()
        self.progress.setValue(0)
        lay.addWidget(self.progress)
        self.status = QLabel("请打开 X 射线图像")
        self.status.setObjectName("muted")
        self.status.setWordWrap(True)
        lay.addWidget(self.status)
        left.addWidget(card, 1)

        card, lay = make_card("检测参数")
        self.lbl_th = QLabel()
        lay.addWidget(self.lbl_th)
        self.sld_th = QSlider(Qt.Horizontal)
        self.sld_th.setRange(25, 120)
        self.sld_th.setValue(int(round(self.params.threshold * 1000)))
        self.sld_th.valueChanged.connect(self.on_params)
        lay.addWidget(self.sld_th)
        hint = QLabel("阈值越低越灵敏（可能误报），越高越保守（可能漏检）。默认 0.050。")
        hint.setObjectName("muted")
        hint.setWordWrap(True)
        lay.addWidget(hint)
        self.lbl_len = QLabel()
        lay.addWidget(self.lbl_len)
        self.sld_len = QSlider(Qt.Horizontal)
        self.sld_len.setRange(5, 80)
        self.sld_len.setValue(self.params.min_length)
        self.sld_len.valueChanged.connect(self.on_params)
        lay.addWidget(self.sld_len)
        self.chk_show = QCheckBox("显示检测框")
        self.chk_show.setChecked(True)
        self.chk_show.toggled.connect(self.refresh_view)
        lay.addWidget(self.chk_show)
        b_reset = QPushButton("恢复默认参数")
        b_reset.clicked.connect(self.reset_params)
        lay.addWidget(b_reset)
        left.addWidget(card)

        card, lay = make_card("导出")
        b_exp = QPushButton("导出结果图与清单…")
        b_exp.clicked.connect(self.export)
        lay.addWidget(b_exp)
        left.addWidget(card)

        lw = QWidget()
        lw.setLayout(left)
        lw.setFixedWidth(320)
        outer.addWidget(lw)

        # 右侧：图像 + 缺陷清单
        split = QSplitter(Qt.Vertical)
        view_card, vlay = make_card()
        top = QHBoxLayout()
        self.lbl_title = QLabel("")
        self.lbl_title.setObjectName("cardTitle")
        top.addWidget(self.lbl_title, 1)
        b_fit = QPushButton("适应窗口")
        b_fit.clicked.connect(lambda: self.view.fit())
        top.addWidget(b_fit)
        vlay.addLayout(top)
        self.view = ImageView()
        self.view.defect_clicked.connect(self.on_defect_clicked)
        vlay.addWidget(self.view, 1)
        tip = QLabel("滚轮缩放，左键拖动平移；点击红框或清单行定位缺陷，右键清单行可删除误报。")
        tip.setObjectName("muted")
        vlay.addWidget(tip)
        split.addWidget(view_card)

        tab_card, tlay = make_card("缺陷清单")
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["编号", "中心 X", "中心 Y", "长度(px)", "宽度(px)", "相对暗度"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.cellClicked.connect(lambda r, c: self.on_defect_clicked(r))
        self.table.setContextMenuPolicy(Qt.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self.table_menu)
        tlay.addWidget(self.table)
        split.addWidget(tab_card)
        split.setSizes([700, 220])
        outer.addWidget(split, 1)
        self.update_param_labels()

    # ------------------------------------------------------------ 文件
    def open_files(self):
        files, _ = QFileDialog.getOpenFileNames(
            self, "选择 X 射线图像", "", "图像 (*.tif *.tiff *.png *.jpg *.jpeg *.bmp)")
        self.add_paths([Path(f) for f in files])

    def open_folder(self):
        d = QFileDialog.getExistingDirectory(self, "选择图像文件夹")
        if d:
            self.add_paths(sorted(p for p in Path(d).iterdir() if p.suffix.lower() in IMAGE_EXTS))

    def add_paths(self, paths):
        known = {r.path for r in self.results}
        new = [Path(p) for p in paths if Path(p) not in known]
        if not new:
            return
        start = len(self.results)
        for p in new:
            self.results.append(ImageResult(p))
            item = QListWidgetItem(p.name)
            item.setToolTip(str(p))
            self.list.addItem(item)
        self.update_list_item_all()
        if self.current < 0:
            self.list.setCurrentRow(start)
        self.start_detection(list(range(start, len(self.results))))

    # ------------------------------------------------------------ 检测
    def run_all(self):
        """对所有图像重新检测（会恢复手动删除的缺陷）。"""
        for r in self.results:
            r.removed.clear()
        todo = [i for i, r in enumerate(self.results) if not r.ready]
        for i, r in enumerate(self.results):
            if r.ready:
                self.apply_detect(i)
        self.start_detection(todo)
        self.refresh_view()

    def start_detection(self, indices):
        if not indices:
            return
        if self.thread is not None and self.thread.isRunning():
            # 已在运行：等它结束后再补上新的
            self.thread.finished.connect(lambda: self.start_detection(
                [i for i in indices if not self.results[i].ready]))
            return
        self.thread = DetectThread(self.results, indices, self.params)
        self.thread.started_one.connect(self.on_started_one)
        self.thread.finished_one.connect(self.on_finished_one)
        self.thread.progress.connect(lambda k, n: self.progress.setValue(int(100 * k / n)))
        self.thread.finished.connect(self.on_all_done)
        self.btn_run.setEnabled(False)
        self.progress.setValue(0)
        self.thread.start()

    def on_started_one(self, i):
        self.status.setText(f"正在检测：{self.results[i].path.name}")
        self.list.item(i).setText(f"⏳  {self.results[i].path.name}")

    def on_finished_one(self, i):
        if self.results[i].ready:
            self.apply_detect(i)
        self.update_list_item(i)
        if i == self.current:
            self.refresh_view(new_image=True)

    def on_all_done(self):
        self.btn_run.setEnabled(True)
        n = sum(len(r.visible_defects()) for r in self.results if r.ready)
        k = sum(1 for r in self.results if r.ready)
        self.status.setText(f"完成：{k} 张图像，共检出 {n} 处疑似断针 / 金属夹杂")

    def apply_detect(self, i):
        r = self.results[i]
        r.defects = r.detector.detect(self.params)

    def on_params(self):
        self.params.threshold = self.sld_th.value() / 1000
        self.params.min_length = self.sld_len.value()
        self.update_param_labels()
        for i, r in enumerate(self.results):
            if r.ready:
                self.apply_detect(i)
                self.update_list_item(i)
        self.refresh_view()

    def reset_params(self):
        d = DetectParams()
        self.sld_th.setValue(int(round(d.threshold * 1000)))
        self.sld_len.setValue(d.min_length)

    def update_param_labels(self):
        self.lbl_th.setText(f"检测阈值：{self.sld_th.value() / 1000:.3f}")
        self.lbl_len.setText(f"最小缺陷长度：{self.sld_len.value()} 像素")

    # ------------------------------------------------------------ 显示
    def update_list_item(self, i):
        r = self.results[i]
        it = self.list.item(i)
        if r.error:
            it.setText(f"⚠  {r.path.name}（读取失败）")
            it.setForeground(QColor(COLORS["danger"]))
        elif not r.ready:
            it.setText(f"·  {r.path.name}")
            it.setForeground(QColor(COLORS["muted"]))
        else:
            n = len(r.visible_defects())
            it.setText(f"{'●' if n else '○'}  {r.path.name}    {n} 处")
            it.setForeground(QColor(COLORS["danger"] if n else COLORS["success"]))

    def update_list_item_all(self):
        for i in range(len(self.results)):
            self.update_list_item(i)

    def select_image(self, row):
        self.current = row
        self.refresh_view(new_image=True)

    def refresh_view(self, new_image=False, highlight=-1):
        if self.current < 0 or self.current >= len(self.results):
            return
        r = self.results[self.current]
        if new_image:
            self.view.set_image(r.display)
        defects = r.visible_defects() if r.ready else []
        self.view.set_defects(defects, self.chk_show.isChecked(), highlight)
        if r.error:
            title = f"{r.path.name}    读取失败：{r.error}"
        elif not r.ready:
            title = f"{r.path.name}    检测中…"
        else:
            title = f"{r.path.name}    检出 {len(defects)} 处"
        self.lbl_title.setText(title)
        self.fill_table(defects)

    def fill_table(self, defects):
        self.table.setRowCount(len(defects))
        for row, d in enumerate(defects):
            vals = [row + 1, f"{d.center[0]:.0f}", f"{d.center[1]:.0f}",
                    f"{d.length:.0f}", f"{d.width:.1f}", f"{d.contrast:.3f}"]
            for col, v in enumerate(vals):
                it = QTableWidgetItem(str(v))
                it.setTextAlignment(Qt.AlignCenter)
                self.table.setItem(row, col, it)

    def on_defect_clicked(self, idx):
        r = self.results[self.current] if self.current >= 0 else None
        if r is None or not r.ready:
            return
        defects = r.visible_defects()
        if 0 <= idx < len(defects):
            self.table.selectRow(idx)
            self.view.focus_on(defects[idx])
            self.view.set_defects(defects, self.chk_show.isChecked(), idx)

    def table_menu(self, pos):
        row = self.table.rowAt(pos.y())
        if row < 0:
            return
        menu = QMenu(self)
        act = menu.addAction(f"删除缺陷 {row + 1}（误报）")
        if menu.exec_(self.table.viewport().mapToGlobal(pos)) == act:
            r = self.results[self.current]
            r.remove(r.visible_defects()[row])
            self.update_list_item(self.current)
            self.refresh_view()

    def keyPressEvent(self, e):
        if e.key() == Qt.Key_Delete and self.table.currentRow() >= 0 and self.current >= 0:
            r = self.results[self.current]
            vis = r.visible_defects()
            if self.table.currentRow() < len(vis):
                r.remove(vis[self.table.currentRow()])
                self.update_list_item(self.current)
                self.refresh_view()
                return
        super().keyPressEvent(e)

    # ------------------------------------------------------------ 导出
    def export(self):
        done = [r for r in self.results if r.ready]
        if not done:
            QMessageBox.information(self, "导出", "还没有检测完成的图像。")
            return
        d = QFileDialog.getExistingDirectory(self, "选择导出文件夹")
        if not d:
            return
        out = Path(d)
        rows = []
        for r in done:
            defects = r.visible_defects()
            vis = draw_defects(r.display, defects)
            ok, buf = cv2.imencode(".png", vis)
            if ok:
                buf.tofile(str(out / f"{r.path.stem}_检测结果.png"))
            if not defects:
                rows.append([r.path.name, 0, "", "", "", "", "", ""])
            for k, df in enumerate(defects, 1):
                rows.append([r.path.name, len(defects), k, f"{df.center[0]:.0f}", f"{df.center[1]:.0f}",
                             f"{df.length:.1f}", f"{df.width:.1f}", f"{df.contrast:.3f}"])
        with open(out / "检测清单.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["文件", "缺陷数", "编号", "中心X", "中心Y", "长度(px)", "宽度(px)", "相对暗度"])
            w.writerows(rows)
        self.status.setText(f"已导出 {len(done)} 张结果图和检测清单.csv 到 {out}")

    def closeEvent(self, e):
        if self.thread is not None and self.thread.isRunning():
            self.thread.stop()
            self.thread.wait(15000)
        super().closeEvent(e)


def main():
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    app = QApplication(sys.argv)
    app.setStyleSheet(STYLE)
    w = NeedleDemo()
    if len(sys.argv) > 1:
        paths = []
        for a in sys.argv[1:]:
            p = Path(a)
            paths += sorted(q for q in p.iterdir() if q.suffix.lower() in IMAGE_EXTS) if p.is_dir() else [p]
        w.add_paths(paths)
    w.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
