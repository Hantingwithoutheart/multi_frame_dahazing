"""
前景检测模块 ★ 独立可调用
==========================
提供 4 种前景分离算法，每种都能提取最多 K 个前景区域。

用法:
    from verify_code.foreground_detector import detect_foreground

    bboxes, fg_crops = detect_foreground(image, method='laplacian')
    for bbox, fg in zip(bboxes, fg_crops):
        print(bbox, fg.shape)

方法:
    laplacian   拉普拉斯方差 + 7x7 分块 + 连通聚类     [单帧]
    contour     显著性 + Otsu 二值化 + Top-K 轮廓      [单帧]
    saliency    显著性 + 5x5 分块 + 连通聚类           [单帧]
    framediff   帧差法 + Top-K 运动轮廓               [双帧]
"""

import cv2
import numpy as np

from . import config


# ================================================================
# 公共入口
# ================================================================

def detect_foreground(image, method='contour', prev_frame=None):
    """
    统一前景检测入口，返回最多 K 个前景区域。

    输入:
        image:      BGR 当前帧
        method:     算法选择 ('saliency' | 'contour' | 'laplacian' | 'framediff')
        prev_frame: 前一帧 BGR (仅 framediff 需要)

    输出:
        bboxes:    [(x,y,w,h), ...] 列表 (0~K 个)
        fg_crops:  [crop1, crop2, ...] 列表
    """
    if method == 'saliency':
        return _detect_multi_saliency(image)
    elif method == 'contour':
        return _detect_multi_contour(image)
    elif method == 'laplacian':
        return _detect_multi_laplacian(image)
    elif method == 'framediff':
        if prev_frame is None:
            print("[ERROR] method='framediff' requires prev_frame.")
            return [], []
        return _detect_multi_framediff(image, prev_frame)
    else:
        raise ValueError(f"Unknown method: {method}")


# ================================================================
# 方法 1: 显著性 + 5x5 网格 → 聚类 → Top-K
# ================================================================

def _detect_multi_saliency(image):
    """原网格方案升级: 前景块聚类后取 Top-K 个簇。"""
    h, w = image.shape[:2]

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, config.GAUSSIAN_BLUR_KSIZE, 0)

    saliency = cv2.saliency.StaticSaliencyFineGrained_create()
    success, saliency_map = saliency.computeSaliency(gray)
    if not success:
        saliency = cv2.saliency.StaticSaliencySpectralResidual_create()
        success, saliency_map = saliency.computeSaliency(gray)

    saliency_map = (saliency_map * 255).astype(np.uint8)

    block_h = h // config.GRID_ROWS
    block_w = w // config.GRID_COLS
    blocks = []
    for r in range(config.GRID_ROWS):
        for c in range(config.GRID_COLS):
            y1, y2 = r * block_h, (r + 1) * block_h if r < config.GRID_ROWS - 1 else h
            x1, x2 = c * block_w, (c + 1) * block_w if c < config.GRID_COLS - 1 else w
            mean_val = np.mean(saliency_map[y1:y2, x1:x2])
            blocks.append((mean_val, (x1, y1, x2 - x1, y2 - y1), r, c))

    blocks.sort(key=lambda x: x[0], reverse=True)
    num_fg = max(1, int(len(blocks) * config.FOREGROUND_BLOCK_RATIO))
    fg_blocks = blocks[:num_fg]
    fg_set = set((r, c) for _, _, r, c in fg_blocks)

    return _clusters_to_bboxes(image, fg_set, "saliency")


# ================================================================
# 方法 2: 显著性 + Otsu + Top-K 轮廓
# ================================================================

def _detect_multi_contour(image):
    """
    显著性 + 梯度增强 + 自适应二值化 + Top-K 轮廓。

    增强手段 (雾图关键):
      1. CLAHE 局部对比度增强 — 把雾中隐藏的边缘拉出来
      2. 梯度幅值加权 — 融合边缘强度，车道线/车辆轮廓更突出
      3. 可调核尺寸 + 最小面积过滤 — 保留小目标
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # ---- 增强 1: CLAHE 局部对比度 (雾图关键) ----
    if config.CONTOUR_USE_CLAHE:
        clahe = cv2.createCLAHE(clipLimit=config.CONTOUR_CLAHE_CLIP,
                                tileGridSize=config.CONTOUR_CLAHE_GRID)
        gray = clahe.apply(gray)

    gray = cv2.GaussianBlur(gray, config.GAUSSIAN_BLUR_KSIZE, 0)

    # ---- 显著度图 ----
    saliency = cv2.saliency.StaticSaliencyFineGrained_create()
    success, saliency_map = saliency.computeSaliency(gray)
    if not success:
        saliency = cv2.saliency.StaticSaliencySpectralResidual_create()
        success, saliency_map = saliency.computeSaliency(gray)

    saliency_map = (saliency_map * 255).astype(np.uint8)

    # ---- 增强 2: 融合梯度幅值 (强化边缘, 车道线/车辆轮廓) ----
    if config.CONTOUR_USE_GRADIENT:
        gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        gradient = np.sqrt(gx ** 2 + gy ** 2)
        gradient = (gradient / gradient.max() * 255).astype(np.uint8)
        saliency_map = (saliency_map.astype(np.float32) * (1 - config.CONTOUR_GRADIENT_WEIGHT)
                        + gradient.astype(np.float32) * config.CONTOUR_GRADIENT_WEIGHT)
        saliency_map = saliency_map.astype(np.uint8)

    # ---- Otsu 二值化 + 可调偏移 ----
    otsu_thresh, _ = cv2.threshold(saliency_map, 0, 255,
                                   cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # 偏移: 正值让阈值更高 → 更少像素判为前景 → bbox 更紧
    adjusted = max(0, min(255, otsu_thresh + config.CONTOUR_THRESH_BIAS * 255))
    _, binary = cv2.threshold(saliency_map, adjusted, 255, cv2.THRESH_BINARY)

    # ---- 形态学闭运算 (可调核尺寸) ----
    ksize = config.CONTOUR_MORPH_KERNEL
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, ksize)
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)

    # ---- 过滤小噪点 ----
    contours = [c for c in contours
                if cv2.contourArea(c) > config.CONTOUR_MIN_AREA]

    return _contours_to_bboxes(image, contours, "contour")


# ================================================================
# 方法 3: 拉普拉斯方差 + 7x7 网格 → 聚类 → Top-K
# ================================================================

def _detect_multi_laplacian(image):
    """拉普拉斯方差 + 细粒度分块 + 连通聚类。适合雾图。"""
    h, w = image.shape[:2]

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, config.GAUSSIAN_BLUR_KSIZE, 0)

    lap = cv2.Laplacian(gray, cv2.CV_64F)
    lap_abs = np.abs(lap)

    ROWS, COLS = config.LAPLACIAN_ROWS, config.LAPLACIAN_COLS
    block_h = h // ROWS
    block_w = w // COLS
    blocks = []

    for r in range(ROWS):
        for c in range(COLS):
            y1, y2 = r * block_h, (r + 1) * block_h if r < ROWS - 1 else h
            x1, x2 = c * block_w, (c + 1) * block_w if c < COLS - 1 else w
            local_var = np.var(lap_abs[y1:y2, x1:x2])
            blocks.append((local_var, (x1, y1, x2 - x1, y2 - y1), r, c))

    blocks.sort(key=lambda x: x[0], reverse=True)
    num_fg = max(1, int(len(blocks) * config.FOREGROUND_BLOCK_RATIO))
    fg_blocks = blocks[:num_fg]
    fg_set = set((r, c) for _, _, r, c in fg_blocks)

    return _clusters_to_bboxes(image, fg_set, "laplacian")


# ================================================================
# 方法 4: 帧差法 + Top-K 运动轮廓
# ================================================================

def _detect_multi_framediff(curr_frame, prev_frame):
    """帧差法: 检测运动变化区域，取 Top-K 个显著运动轮廓。"""
    if curr_frame.shape != prev_frame.shape:
        prev_frame = cv2.resize(prev_frame,
                                (curr_frame.shape[1], curr_frame.shape[0]))

    gray_curr = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY)
    gray_prev = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
    gray_curr = cv2.GaussianBlur(gray_curr, (5, 5), 0)
    gray_prev = cv2.GaussianBlur(gray_prev, (5, 5), 0)

    diff = cv2.absdiff(gray_curr, gray_prev)
    _, binary = cv2.threshold(diff, 0, 255,
                              cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)
    opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel, iterations=1)

    contours, _ = cv2.findContours(opened, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    # 过滤太小的
    contours = [c for c in contours if cv2.contourArea(c) > 100]

    return _contours_to_bboxes(curr_frame, contours, "framediff")


# ================================================================
# 内部工具函数
# ================================================================

def _clusters_to_bboxes(image, fg_set, method_name):
    """前景网格块 → 4-连通聚类 → Top-K 最大簇 → bbox 列表。"""
    clusters = _find_clusters(fg_set)
    if not clusters:
        print(f"[INFO] [{method_name}] No clusters found.")
        return [], []

    clusters.sort(key=len, reverse=True)
    # 取 Top-K 个最大连通簇
    top_clusters = clusters[:config.MAX_FOREGROUNDS]

    bboxes, fg_crops = [], []
    for i, cluster in enumerate(top_clusters):
        bbox, fg = _cluster_bbox(image, cluster)

        if bbox is not None:
            bboxes.append(bbox)
            fg_crops.append(fg)
            print(f"  [{method_name}] FG#{i+1}: {bbox}")

    if not bboxes:
        print(f"[INFO] [{method_name}] All regions too small.")
        return [], []

    return bboxes, fg_crops


def _cluster_bbox(image, cluster):
    """从单个连通簇计算 bbox。簇元素为 (r, c) 网格坐标。"""
    h, w = image.shape[:2]

    # 智能判断分块参数 (根据调用方)
    # 从 cluster 元素的 (r, c) 反推: 看最大 r/c 判断是 5x5 还是 7x7
    max_r = max(r for r, _ in cluster)
    max_c = max(c for _, c in cluster)

    if max_r <= config.GRID_ROWS and max_c <= config.GRID_COLS:
        # 5x5 (saliency)
        rows, cols = config.GRID_ROWS, config.GRID_COLS
    else:
        # 7x7 (laplacian)
        rows, cols = config.LAPLACIAN_ROWS, config.LAPLACIAN_COLS

    block_h = h // rows
    block_w = w // cols

    min_x, min_y = w, h
    max_x, max_y = 0, 0
    for r, c in cluster:
        y1 = r * block_h
        y2 = (r + 1) * block_h if r < rows - 1 else h
        x1 = c * block_w
        x2 = (c + 1) * block_w if c < cols - 1 else w
        min_x = min(min_x, x1)
        min_y = min(min_y, y1)
        max_x = max(max_x, x2)
        max_y = max(max_y, y2)

    bw = max_x - min_x
    bh = max_y - min_y

    if bw < 20 or bh < 20:
        return None, None

    bbox = (min_x, min_y, bw, bh)
    fg_crop = image[min_y:max_y, min_x:max_x].copy()
    return bbox, fg_crop


def _contours_to_bboxes(image, contours, method_name):
    """轮廓列表 → Top-K 面积排序 → bbox 列表。"""
    if not contours:
        print(f"[INFO] [{method_name}] No contours found.")
        return [], []

    # 按面积降序
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    top_contours = contours[:config.MAX_FOREGROUNDS]

    bboxes, fg_crops = [], []
    for i, c in enumerate(top_contours):
        x, y, bw, bh = cv2.boundingRect(c)
        if bw < 20 or bh < 20:
            continue
        bbox = (x, y, bw, bh)
        fg = image[y:y + bh, x:x + bw].copy()
        bboxes.append(bbox)
        fg_crops.append(fg)
        print(f"  [{method_name}] FG#{i+1}: {bbox}")

    if not bboxes:
        print(f"[INFO] [{method_name}] All contour boxes too small.")
        return [], []

    return bboxes, fg_crops


def _find_clusters(fg_set):
    """4-连通聚类。返回 List[Set[(r,c)]]。"""
    visited = set()
    clusters = []
    for (r, c) in fg_set:
        if (r, c) in visited:
            continue
        cluster = set()
        stack = [(r, c)]
        while stack:
            cr, cc = stack.pop()
            if (cr, cc) in visited or (cr, cc) not in fg_set:
                continue
            visited.add((cr, cc))
            cluster.add((cr, cc))
            for dr, dc in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
                stack.append((cr + dr, cc + dc))
        clusters.append(cluster)
    return clusters


# ================================================================
# 向后兼容包装
# ================================================================

def detect_foreground_saliency(image):
    """
    向后兼容: 返回单个前景 (取 Top-1)。
    返回 (bbox, fg_crop) 或 (None, None)。
    """
    bboxes, fg_crops = _detect_multi_laplacian(image)
    if bboxes:
        return bboxes[0], fg_crops[0]
    return None, None


if __name__ == "__main__":
    detect_foreground(cv2.imread(r"c:\code\pythonProject\ECE4512\project\1.png"), method='contour')