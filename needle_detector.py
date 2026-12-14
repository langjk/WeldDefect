"""
断针 / 金属夹杂检测算法（传统图像处理，无需深度学习模型）。

X 射线图中金属断针吸收强，表现为比周围暗的细长短线段。
流程：
  1. 工件区域分割（去掉空气背景）；
  2. 以局部背景归一化，得到相对暗度图；
  3. 多方向线状滤波，增强细长暗目标、抑制织物纹理和噪声；
  4. 阈值 + 连通域，按长度、长宽比、对比度筛选候选。
"""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
from PIL import Image


@dataclass
class DetectParams:
    line_len: int = 21          # 线状滤波核长度（像素）
    threshold: float = 0.05     # 线状响应阈值（相对暗度）；5 张样图在 0.04~0.07 间全部检出且无误检
    min_length: int = 15        # 最小缺陷长度（像素）
    max_length: int = 400       # 最大缺陷长度（像素）
    min_elongation: float = 2.5  # 最小长宽比
    min_width: float = 2.5      # 最小宽度（像素），排除 1 像素宽的条纹伪影
    max_width: float = 14.0     # 最大宽度（像素），排除像质计、铅字等粗大目标
    edge_band: int = 150        # 工件边缘带宽度（像素），带内与边缘平行的线状响应视为边缘伪影
    edge_angle: float = 10.0    # 与边缘夹角小于该值（度）视为平行
    blob_margin: int = 60       # 大块暗目标（像质计圆点、铅字等）周围该距离内的候选不报
    corner_radius: int = 160    # 工件拐角附近该半径内的候选不报（拐角处边缘方向不确定，易误检）
    min_contrast: float = 0.08  # 最小平均相对暗度


@dataclass
class Defect:
    contour: np.ndarray                 # Nx1x2 int32，原图坐标
    rect: tuple                         # cv2.minAreaRect 结果 ((cx, cy), (w, h), angle)
    center: tuple                       # cx, cy
    length: float                       # 像素
    width: float                        # 像素
    contrast: float                     # 平均相对暗度
    score: float                        # 平均线状响应


def load_image(path) -> np.ndarray:
    """读取 16 位 / 8 位灰度 TIF、PNG 等，返回 float32 原始灰度。"""
    path = str(path)
    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        img = np.array(Image.open(path))
    if img.ndim == 3:
        img = cv2.cvtColor(img[..., :3], cv2.COLOR_BGR2GRAY)
    return img.astype(np.float32)


def to_display(img: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
    """按工件区域的灰度百分位拉伸成 8 位用于显示。"""
    vals = img
    if mask is not None and mask.any():
        # 只用工件内部统计，避免边缘外扩带里的空气亮像素把图拉暗
        inner = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_RECT, (201, 201)))
        vals = img[inner > 0] if inner.any() else img[mask > 0]
    lo, hi = np.percentile(vals[::7], 0.5), np.percentile(vals[::7], 99.8)
    out = np.clip((img - lo) / max(hi - lo, 1e-6) * 255, 0, 255)
    return out.astype(np.uint8)


def specimen_mask(img: np.ndarray):
    """
    工件区域：比空气背景暗的部分。
    返回 (向外扩展后的掩膜, 边缘法向角, 到边缘的距离, 工件拐角点列表)。
    """
    small = cv2.resize(img, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), 3)
    u8 = cv2.normalize(small, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, m = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    # 保留最大连通域并填洞
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n > 1:
        k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        m = np.where(lab == k, 255, 0).astype(np.uint8)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    core = np.zeros_like(m)
    cv2.drawContours(core, cs, -1, 255, -1)
    size = (img.shape[1], img.shape[0])
    # 到边缘的距离（全分辨率像素）与边缘法向
    dist = cv2.distanceTransform(core, cv2.DIST_L2, 5) * 4.0
    soft = cv2.GaussianBlur(core.astype(np.float32), (0, 0), 12)
    gx = cv2.Sobel(soft, cv2.CV_32F, 1, 0, ksize=5)
    gy = cv2.Sobel(soft, cv2.CV_32F, 0, 1, ksize=5)
    normal = np.arctan2(gy, gx)
    # 向外扩一些，边缘渐变区的断针也要覆盖
    m = cv2.dilate(core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    m = cv2.resize(m, size, interpolation=cv2.INTER_NEAREST)
    # 角度不能直接插值，分别缩放 cos/sin
    c = cv2.resize(np.cos(normal), size, interpolation=cv2.INTER_LINEAR)
    sn = cv2.resize(np.sin(normal), size, interpolation=cv2.INTER_LINEAR)
    normal = np.arctan2(sn, c).astype(np.float32)
    dist = cv2.resize(dist, size, interpolation=cv2.INTER_LINEAR)
    return m, normal, dist, _corners(max(cs, key=cv2.contourArea), scale=4.0)


def _corners(contour: np.ndarray, scale: float, max_angle: float = 150.0):
    """工件轮廓多边形近似后，内角小于 max_angle 的顶点视为拐角。"""
    poly = cv2.approxPolyDP(contour, 0.01 * cv2.arcLength(contour, True), True).reshape(-1, 2)
    out = []
    n = len(poly)
    for i in range(n):
        a, b, c = poly[i - 1].astype(float), poly[i].astype(float), poly[(i + 1) % n].astype(float)
        v1, v2 = a - b, c - b
        cosang = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)
        if np.degrees(np.arccos(np.clip(cosang, -1, 1))) < max_angle:
            out.append((float(b[0] * scale), float(b[1] * scale)))
    return out


def _line_kernel(length: int, theta: float, offset: float, size: int) -> np.ndarray:
    """方向 theta、沿法向平移 offset 的归一化线段核（3 像素宽）。"""
    k = np.zeros((size, size), np.float32)
    c = size // 2
    dx, dy = np.cos(theta), np.sin(theta)
    nx, ny = -dy * offset, dx * offset
    h = length / 2
    p1 = (int(round(c + nx - dx * h)), int(round(c + ny - dy * h)))
    p2 = (int(round(c + nx + dx * h)), int(round(c + ny + dy * h)))
    cv2.line(k, p1, p2, 1.0, 3)
    return k / k.sum()


def line_response(rel: np.ndarray, length: int, offset: int = 9, n_angles: int = 12):
    """
    多方向线状响应：中线平均暗度 减去 两侧平行线中较暗一侧的平均暗度。
    只有比两侧都暗的细长目标才有响应；单侧暗的工件边缘、
    大面积缓变和孤立噪点都被抑制。
    """
    size = int(np.ceil(np.hypot(length, 2 * offset + 4))) | 1
    best = np.full(rel.shape, -np.inf, np.float32)
    best_ang = np.zeros(rel.shape, np.float32)
    for i in range(n_angles):
        th = np.pi * i / n_angles
        mid = cv2.filter2D(rel, -1, _line_kernel(length, th, 0, size), borderType=cv2.BORDER_REFLECT)
        s1 = cv2.filter2D(rel, -1, _line_kernel(length, th, offset, size), borderType=cv2.BORDER_REFLECT)
        s2 = cv2.filter2D(rel, -1, _line_kernel(length, th, -offset, size), borderType=cv2.BORDER_REFLECT)
        r = mid - np.maximum(s1, s2)
        better = r > best
        best[better] = r[better]
        best_ang[better] = th
    return best, best_ang


def relative_darkness(img: np.ndarray, mask: np.ndarray, bg_size: int = 41) -> np.ndarray:
    """(局部背景 - 像素) / 局部背景，越大越暗于周围。"""
    # 空气区域用工件中值填充，避免边缘处背景被拉高
    work = img.copy()
    if mask.any():
        work[mask == 0] = np.median(img[mask > 0])
    # 先去掉细小暗线再估计背景（灰度闭运算）
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    closed = cv2.morphologyEx(work, cv2.MORPH_CLOSE, se)
    bg = cv2.blur(closed, (bg_size, bg_size))
    bg = np.maximum(bg, 1.0)
    rel = (bg - work) / bg
    rel[mask == 0] = 0
    return rel.astype(np.float32)


def dark_blob_distance(img: np.ndarray, mask: np.ndarray, edge_dist: np.ndarray,
                       darkness: float = 0.28, edge_keepout: float = 90.0) -> np.ndarray:
    """
    到大块暗目标（像质计圆点、铅字、垫块等）的距离（全分辨率像素）。
    在 1/4 缩略图上用约 200 像素的大窗口估计背景，找出明显偏暗的区域，
    再用开运算去掉细针，只留下粗大目标。
    中心距工件边缘 < edge_keepout 的暗区是边缘衰减带，不算。
    """
    f = 0.25
    small = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    msk = cv2.resize(mask, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    work = small.copy()
    if msk.any():
        work[~msk] = np.median(small[msk])
    bg = cv2.morphologyEx(work, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
    bg = np.maximum(cv2.blur(bg, (51, 51)), 1.0)
    dark = (((bg - work) / bg > darkness) & msk).astype(np.uint8)
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    ed = cv2.resize(edge_dist, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_LINEAR)
    n, lab, st, cen = cv2.connectedComponentsWithStats(dark)
    keep = np.zeros(n, bool)
    for i in range(1, n):
        x, y, w, h, area = st[i]
        cx, cy = int(round(cen[i][0])), int(round(cen[i][1]))
        if ed[min(cy, ed.shape[0] - 1), min(cx, ed.shape[1] - 1)] < edge_keepout:
            continue
        # 只要紧凑的块（圆点、方块）；边缘衰减带的碎片是细长的
        if max(w, h) / max(min(w, h), 1) > 2.5 or area < 0.4 * w * h:
            continue
        keep[i] = True
    dark = keep[lab].astype(np.uint8)
    if not dark.any():
        return np.full(img.shape, 1e9, np.float32)
    d = cv2.distanceTransform(1 - dark, cv2.DIST_L2, 3) / f
    return cv2.resize(d, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)


class NeedleDetector:
    def __init__(self, params: Optional[DetectParams] = None):
        self.params = params or DetectParams()
        self.img = None
        self.mask = None
        self.rel = None
        self.resp = None
        self.ang = None
        self.normal = None
        self.dist = None
        self.corners = []

    def prepare(self, img: np.ndarray):
        """计算与阈值无关的中间结果（耗时部分），调阈值时无需重算。"""
        self.img = img
        self.mask, self.normal, self.dist, self.corners = specimen_mask(img)
        self.rel = relative_darkness(img, self.mask)
        self.resp, self.ang = line_response(self.rel, self.params.line_len)
        self.resp[self.mask == 0] = 0
        self.blob_dist = dark_blob_distance(img, self.mask, self.dist)
        # 线方向与边缘法向夹角的 |cos|：0 表示与边缘平行
        self.cos_to_normal = np.abs(np.cos(self.ang - self.normal)).astype(np.float32)
        self.excluded = None

    def compact(self):
        """
        按当前参数固定边缘 / 暗块排除区，释放其余中间结果（每张图约省 200 MB）。
        之后 detect() 只能调整阈值、长度、宽度等筛选参数。
        """
        p = self.params
        edge_parallel = (self.dist < p.edge_band) & (self.cos_to_normal < np.sin(np.radians(p.edge_angle)))
        self.excluded = edge_parallel | (self.blob_dist < p.blob_margin)
        self.img = self.ang = self.normal = self.dist = self.blob_dist = self.cos_to_normal = None

    def detect(self, params: Optional[DetectParams] = None) -> List[Defect]:
        p = params or self.params
        self.params = p
        if self.resp is None:
            raise RuntimeError("call prepare() first")
        if self.excluded is not None:
            excluded = self.excluded
        else:
            excluded = ((self.dist < p.edge_band)
                        & (self.cos_to_normal < np.sin(np.radians(p.edge_angle)))) \
                       | (self.blob_dist < p.blob_margin)
        binm = ((self.resp > p.threshold) & (self.rel > p.min_contrast * 0.5)
                & ~excluded).astype(np.uint8)
        binm = cv2.morphologyEx(binm, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        n, lab, st, cen = cv2.connectedComponentsWithStats(binm, connectivity=8)
        H, W = binm.shape
        out = []
        for i in range(1, n):
            x, y, w, h, area = st[i]
            if area < 8:
                continue
            # 图像最外一行/列的条带伪影
            if y == 0 and h <= 2 or x == 0 and w <= 2 or y + h >= H and h <= 2 or x + w >= W and w <= 2:
                continue
            ys, xs = np.nonzero(lab[y:y + h, x:x + w] == i)
            pts = np.stack([xs + x, ys + y], 1).astype(np.float32)
            rect = cv2.minAreaRect(pts)
            (cx, cy), (rw, rh), _ = rect
            length, width = max(rw, rh), max(min(rw, rh), 1.0)
            if any(np.hypot(cx - qx, cy - qy) < p.corner_radius for qx, qy in self.corners):
                continue
            if length < p.min_length or length > p.max_length:
                continue
            if width < p.min_width or width > p.max_width or length / width < p.min_elongation:
                continue
            region = lab[y:y + h, x:x + w] == i
            contrast = float(self.rel[y:y + h, x:x + w][region].mean())
            if contrast < p.min_contrast:
                continue
            score = float(self.resp[y:y + h, x:x + w][region].mean())
            m = np.zeros((h + 2, w + 2), np.uint8)
            m[1:-1, 1:-1] = region.astype(np.uint8)
            cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cnt = max(cs, key=cv2.contourArea) + np.array([x - 1, y - 1], np.int32)
            out.append(Defect(cnt, rect, (float(cx), float(cy)), float(length), float(width),
                              contrast, score))
        out.sort(key=lambda d: -d.score)
        return out


def defect_box(d: Defect, pad: int = 12) -> np.ndarray:
    """缺陷外扩 pad 像素后的旋转矩形四个角点（int32, 4x2）。"""
    (cx, cy), (w, h), a = d.rect
    return cv2.boxPoints(((cx, cy), (w + 2 * pad, h + 2 * pad), a)).astype(np.int32)


def draw_defects(display_u8: np.ndarray, defects: List[Defect], pad: int = 12,
                 color=(0, 0, 255), thickness: int = 4) -> np.ndarray:
    """在 8 位灰度图上用旋转框圈出缺陷并标编号，返回 BGR 图。"""
    vis = cv2.cvtColor(display_u8, cv2.COLOR_GRAY2BGR)
    for idx, d in enumerate(defects, 1):
        box = defect_box(d, pad)
        cv2.polylines(vis, [box], True, color, thickness, cv2.LINE_AA)
        tx, ty = int(box[:, 0].max()) + 8, int(box[:, 1].min()) + 12
        cv2.putText(vis, str(idx), (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 1.6, color, 4, cv2.LINE_AA)
    return vis
