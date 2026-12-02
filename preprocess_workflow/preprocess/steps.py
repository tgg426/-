# -*- coding: utf-8 -*-
"""
预处理步骤集合（由原项目 15 个脚本整理而来）。

约定（重要）：
    本模块内所有步骤都工作在“白底黑字”还是“黑底白字”上需要明确。
    这里统一采用：**黑底白字**（前景笔画为白色 255，背景为黑色 0）。
    这与原项目的骨架提取 / 去毛刺 / 轮廓平滑等核心步骤的约定一致
    （这些步骤都要求前景为白色）。

    CLI 在读取输入图片时会自动判断极性：若图片整体偏白（均值 >= 127，
    即白底黑字，如 photo/*.png），会自动反转成黑底白字再进入流水线。

每个步骤都是一个函数：img(np.uint8, HxW) -> np.uint8, HxW。
"""
from __future__ import annotations

import cv2
import numpy as np

try:
    from skimage.morphology import skeletonize as _skel
except Exception:  # pragma: no cover - skimage 缺失时降级
    _skel = None


# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------

def _as_gray(img: np.ndarray) -> np.ndarray:
    """把可能为彩色的输入转成单通道灰度图。"""
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    return img


def _normalize(img: np.ndarray) -> np.ndarray:
    """
    归一化为“黑底白字”。
    若整体偏白（白底黑字）则反色，否则视为已是黑底白字。
    """
    img = _as_gray(img)
    if float(np.mean(img)) >= 127.0:
        return cv2.bitwise_not(img)
    return img


def _struct_element(kernel_type: str, size: int) -> np.ndarray:
    ktype = kernel_type.lower()
    if ktype == "rect":
        shape = cv2.MORPH_RECT
    elif ktype == "ellipse":
        shape = cv2.MORPH_ELLIPSE
    elif ktype == "cross":
        shape = cv2.MORPH_CROSS
    else:
        raise ValueError("kernel_type 必须是 rect / ellipse / cross")
    size = max(1, int(size))
    return cv2.getStructuringElement(shape, (size, size))


# ---------------------------------------------------------------------------
# 步骤 1：二值化（Otsu）
# ---------------------------------------------------------------------------

def binarize(img: np.ndarray) -> np.ndarray:
    """Otsu 自适应阈值二值化（保持黑底白字）。"""
    img = _as_gray(img)
    _, th = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return th


# ---------------------------------------------------------------------------
# 步骤 2：反色
# ---------------------------------------------------------------------------

def invert(img: np.ndarray) -> np.ndarray:
    """反色：白↔黑（用于在“白底黑字”与“黑底白字”之间切换）。"""
    return cv2.bitwise_not(_as_gray(img))


# ---------------------------------------------------------------------------
# 步骤 3：形态学膨胀 / 腐蚀（xingtaixue.py / fenge.py / gujia.py）
# ---------------------------------------------------------------------------

def dilate(img: np.ndarray, kernel_size: int = 3, iterations: int = 1) -> np.ndarray:
    """膨胀：加粗白色前景笔画。"""
    img = _as_gray(img)
    kernel = _struct_element("rect", kernel_size)
    return cv2.dilate(img, kernel, iterations=max(1, int(iterations)))


def erode(img: np.ndarray, kernel_size: int = 3, iterations: int = 1) -> np.ndarray:
    """腐蚀：细化白色前景笔画。"""
    img = _as_gray(img)
    kernel = _struct_element("rect", kernel_size)
    return cv2.erode(img, kernel, iterations=max(1, int(iterations)))


# ---------------------------------------------------------------------------
# 步骤 4：笔画加粗（fushi.py 的 morph_bold_text 意图）
# ---------------------------------------------------------------------------

def bold(img: np.ndarray,
         iterations: int = 2,
         kernel_type: str = "ellipse",
         kernel_size: int = 3) -> np.ndarray:
    """
    笔画加粗：对白色前景做椭圆/矩形/十字结构元素膨胀，
    再用高斯模糊 + 阈值平滑边缘。
    """
    img = _as_gray(img)
    _, binary = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)
    kernel = _struct_element(kernel_type, kernel_size)
    grown = cv2.dilate(binary, kernel, iterations=max(1, int(iterations)))
    smoothed = cv2.GaussianBlur(grown, (3, 3), 0)
    _, smoothed = cv2.threshold(smoothed, 127, 255, cv2.THRESH_BINARY)
    return smoothed


# ---------------------------------------------------------------------------
# 步骤 5：毛笔效果（hwd.py 的 create_brush_stroke_effect）
# ---------------------------------------------------------------------------

def brush(img: np.ndarray, kernel_size: int = 15) -> np.ndarray:
    """
    毛笔笔画效果：大椭圆核闭运算填充缺口、圆滑笔画，再高斯模糊平滑边缘。
    """
    img = _as_gray(img)
    _, binary = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY_INV)  # 白笔画 -> 黑笔画（白底）
    kernel = _struct_element("ellipse", kernel_size)
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    smoothed = cv2.GaussianBlur(closed, (5, 5), 0)
    _, final = cv2.threshold(smoothed, 127, 255, cv2.THRESH_BINARY)
    return cv2.bitwise_not(final)  # 还原为黑底白字


# ---------------------------------------------------------------------------
# 步骤 6：骨架提取（skeleton.py / gujia.py）
# ---------------------------------------------------------------------------

def skeleton(img: np.ndarray) -> np.ndarray:
    """Otsu 二值化 -> 闭运算强化竖/斜线 -> 骨架化。"""
    if _skel is None:
        raise RuntimeError("缺少 scikit-image，无法使用骨架提取。请安装 scikit-image。")
    img = _as_gray(img)
    _, th = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = np.array([[0, 1, 1],
                       [0, 1, 0],
                       [1, 1, 0]], dtype=np.uint8)
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kernel)
    sk = _skel(th.astype(bool)).astype(np.uint8) * 255
    return sk


# ---------------------------------------------------------------------------
# 步骤 7：去毛刺（test.py / mian.py 的 8 连通 remove_burr）
# ---------------------------------------------------------------------------

def _neighbors(m: np.ndarray, pt) -> list:
    h, w = m.shape
    res = []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            x, y = pt[0] + dx, pt[1] + dy
            if 0 <= x < h and 0 <= y < w and m[x, y] == 255:
                res.append((x, y))
    return res


def _terminal_points(m: np.ndarray) -> list:
    ys, xs = np.where(m == 255)
    return [(int(y), int(x)) for y, x in zip(ys, xs) if len(_neighbors(m, (int(y), int(x)))) == 1]


def burr(img: np.ndarray, max_len: int = 2) -> np.ndarray:
    """
    去除骨架上的短毛刺：从每个端点沿单一邻域回溯，
    若到达分叉点前的路径长度 <= max_len，则删除该段。
    """
    m = _as_gray(img).copy()
    for terminal in _terminal_points(m):
        path = [terminal]
        prev = None
        cur = terminal
        while True:
            nbrs = [n for n in _neighbors(m, cur) if n != prev]
            if len(nbrs) == 1:
                prev, cur = cur, nbrs[0]
                path.append(cur)
                if len(path) - 1 > max_len:
                    break
            else:
                break
        if len(path) - 1 <= max_len:
            for p in path:
                m[p[0], p[1]] = 0
    return m


# ---------------------------------------------------------------------------
# 步骤 8：轮廓平滑（pinghua.py 的 smooth_raster_lines）
# ---------------------------------------------------------------------------

def _smooth_1d(vals: np.ndarray, ksize: int, sigma: float) -> np.ndarray:
    """对一维序列做高斯平滑（借助 OpenCV 的 GaussianBlur，ksize 需为奇数）。"""
    ksize = int(ksize)
    if ksize % 2 == 0:
        ksize += 1
    row = vals.reshape(1, -1).astype(np.float32)
    out = cv2.GaussianBlur(row, (1, ksize), sigma)
    return out.reshape(-1)


def smooth(img: np.ndarray,
           filter_radius: int = 1,
           filter_size: int = 31,
           sigma: float = 5.0) -> np.ndarray:
    """
    轮廓高斯平滑：对每条轮廓的 x/y 坐标分别做高斯平滑后再重绘填充，
    消除笔画边缘的锯齿。
    """
    img = _as_gray(img)
    contours, hierarchy = cv2.findContours(img, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    smoothed = np.zeros_like(img)
    if not contours:
        return smoothed
    hierarchy = hierarchy[0] if hierarchy is not None else []
    filter_radius = max(0, int(filter_radius))

    for idx, contour in enumerate(contours):
        pts = contour.reshape(-1, 2)
        n = pts.shape[0]
        if n == 0:
            continue
        xs = pts[:, 0].astype(np.float32)
        ys = pts[:, 1].astype(np.float32)
        # 环形扩展（wrap），使闭合轮廓首尾连续
        xw = np.concatenate([xs[-filter_radius:], xs, xs[:filter_radius]]) if filter_radius else xs
        yw = np.concatenate([ys[-filter_radius:], ys, ys[:filter_radius]]) if filter_radius else ys
        xf = _smooth_1d(xw, filter_size, sigma)
        yf = _smooth_1d(yw, filter_size, sigma)
        xf = xf[filter_radius:filter_radius + n]
        yf = yf[filter_radius:filter_radius + n]
        smooth_pts = np.stack([xf, yf], axis=1).astype(np.int32).reshape(-1, 1, 2)

        if len(hierarchy) > idx and hierarchy[idx][3] > 0:
            color = (0, 0, 0)
        else:
            color = (255, 255, 255)
        cv2.drawContours(smoothed, [smooth_pts], 0, color, -1)
    return smoothed


# ---------------------------------------------------------------------------
# 步骤 9：字符分割（fenge.py 的垂直投影法）—— 多输出
# ---------------------------------------------------------------------------

def segment(img: np.ndarray, min_gap: int = 10, black_thresh: int = None):
    """
    垂直投影字符分割（忠实于 fenge.py）。
    期望输入为 **白底黑字**（前景为黑色笔画）：统计每列黑色像素数，
    把连续黑像素列 > black_thresh 且宽度 >= min_gap 的区间切分为单字符。
    black_thresh 缺省时按图像高度的 1/8 自适应（原脚本为固定 80）。
    返回若干张白底黑字的字符切片。
    """
    img = _as_gray(img)
    _, th = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if black_thresh is None:
        black_thresh = max(3, th.shape[0] // 8)
    col_black = np.sum(th == 0, axis=0)  # 黑色笔画像素数

    intervals = []
    run = []
    for col, cnt in enumerate(col_black):
        if cnt > black_thresh:
            run.append(col)
        else:
            if run and len(run) >= min_gap:
                intervals.append(run)
            run = []
    if run and len(run) >= min_gap:
        intervals.append(run)

    chars = [th[:, r[0]:r[-1] + 1] for r in intervals if r[-1] - r[0] + 1 > 0]
    return chars


# ---------------------------------------------------------------------------
# 步骤注册表（供 CLI 使用）
# ---------------------------------------------------------------------------

STEPS = [
    {
        "id": "binarize",
        "name": "二值化 (Otsu)",
        "desc": "Otsu 自适应阈值二值化，统一为黑白图。",
        "fn": binarize,
        "multi": False,
    },
    {
        "id": "dilate",
        "name": "膨胀 (加粗)",
        "desc": "形态学膨胀，加粗前景笔画（xingtaixue.py）。",
        "fn": dilate,
        "multi": False,
    },
    {
        "id": "erode",
        "name": "腐蚀 (细化)",
        "desc": "形态学腐蚀，细化前景笔画。",
        "fn": erode,
        "multi": False,
    },
    {
        "id": "bold",
        "name": "笔画加粗 (fushi.py)",
        "desc": "膨胀 + 高斯平滑边缘，使笔画更粗更圆润。",
        "fn": bold,
        "multi": False,
    },
    {
        "id": "brush",
        "name": "毛笔效果 (hwd.py)",
        "desc": "大核闭运算 + 高斯平滑，模拟毛笔笔画。",
        "fn": brush,
        "multi": False,
    },
    {
        "id": "skeleton",
        "name": "骨架提取 (skeleton.py)",
        "desc": "闭运算后骨架化，得到单像素宽笔画。",
        "fn": skeleton,
        "multi": False,
    },
    {
        "id": "burr",
        "name": "去毛刺 (test.py)",
        "desc": "8 连通查找端点并删除短毛刺分支。",
        "fn": burr,
        "multi": False,
    },
    {
        "id": "smooth",
        "name": "轮廓平滑 (pinghua.py)",
        "desc": "对轮廓坐标做高斯平滑后重绘，去除锯齿。",
        "fn": smooth,
        "multi": False,
    },
    {
        "id": "invert",
        "name": "反色",
        "desc": "白↔黑反转（切换白底/黑底）。",
        "fn": invert,
        "multi": False,
    },
    {
        "id": "segment",
        "name": "字符分割 (fenge.py)",
        "desc": "垂直投影分割单字符（多输出，需白底黑字输入，通常放在反色之后）。",
        "fn": segment,
        "multi": True,
    },
]

_STEP_BY_ID = {s["id"]: s for s in STEPS}


def get_step(step_id: str):
    return _STEP_BY_ID.get(step_id)
