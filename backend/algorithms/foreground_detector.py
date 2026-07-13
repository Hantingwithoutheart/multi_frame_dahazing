"""
前景检测模块
============
提供 4 种前景分离算法，返回前景区域 + per-pixel 显著度 mask。
"""

import cv2
import numpy as np

from .fg_params import ForegroundParams


def detect_foreground(image, params=None, prev_frame=None):
    """
    统一前景检测入口。

    输出:
        bboxes:         [(x,y,w,h), ...]
        fg_crops:       [crop, ...]
        saliency_masks: [mask, ...]  float32 [0,1], 同fg尺寸
    """
    if params is None:
        params = ForegroundParams()

    if params.method == 'saliency':
        return _detect_multi_saliency(image, params)
    elif params.method == 'contour':
        return _detect_multi_contour(image, params)
    elif params.method == 'laplacian':
        return _detect_multi_laplacian(image, params)
    elif params.method == 'framediff':
        if prev_frame is None:
            print("[ERROR] method='framediff' requires prev_frame.")
            return [], [], []
        return _detect_multi_framediff(image, prev_frame, params)
    else:
        raise ValueError(f"Unknown method: {params.method}")


# ================================================================
# 工具
# ================================================================

def _make_mask(saliency_map, bbox):
    """从全图显著度图裁剪 bbox, 归一化 [0,1] + 高斯平滑。"""
    x, y, w, h = bbox
    mask = saliency_map[y:y+h, x:x+w].astype(np.float32) / 255.0
    mask = cv2.GaussianBlur(mask, (5, 5), 2.0)
    return np.clip(mask, 0, 1)


def _ones_mask(h, w):
    return np.ones((h, w), dtype=np.float32)


# ================================================================
# 方法 1: saliency + grid
# ================================================================

def _detect_multi_saliency(image, params):
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, params.gaussian_blur_ksize, 0)

    sal = cv2.saliency.StaticSaliencyFineGrained_create()
    ok, smap = sal.computeSaliency(gray)
    if not ok:
        sal = cv2.saliency.StaticSaliencySpectralResidual_create()
        ok, smap = sal.computeSaliency(gray)
    smap = (smap * 255).astype(np.uint8)

    bh, bw = h // params.grid_rows, w // params.grid_cols
    blocks = []
    for r in range(params.grid_rows):
        for c in range(params.grid_cols):
            y1 = r * bh; y2 = (r+1)*bh if r < params.grid_rows-1 else h
            x1 = c * bw; x2 = (c+1)*bw if c < params.grid_cols-1 else w
            blocks.append((np.mean(smap[y1:y2, x1:x2]), (x1,y1,x2-x1,y2-y1), r, c))
    blocks.sort(key=lambda x: x[0], reverse=True)
    num = max(1, int(len(blocks) * params.foreground_block_ratio))
    fg_set = set((r, c) for _, _, r, c in blocks[:num])
    return _clusters_to_bboxes(image, fg_set, "saliency", params, smap)


# ================================================================
# 方法 2: contour (默认)
# ================================================================

def _detect_multi_contour(image, params):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if params.use_clahe:
        gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8)).apply(gray)
    gray = cv2.GaussianBlur(gray, params.gaussian_blur_ksize, 0)

    sal = cv2.saliency.StaticSaliencyFineGrained_create()
    ok, smap = sal.computeSaliency(gray)
    if not ok:
        sal = cv2.saliency.StaticSaliencySpectralResidual_create()
        ok, smap = sal.computeSaliency(gray)
    smap = (smap * 255).astype(np.uint8)

    if params.use_gradient:
        gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        grad = np.sqrt(gx**2 + gy**2)
        grad = (grad / grad.max() * 255).astype(np.uint8)
        smap = (smap.astype(np.float32)*(1-params.gradient_weight)
                + grad.astype(np.float32)*params.gradient_weight).astype(np.uint8)

    if params.use_canny_fg:
        # Canny 边缘前景: 适合 glare/车道线等细长结构
        # CLAHE 增强弱边缘
        gray_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
        edges = cv2.Canny(gray_clahe, 15, 45)
        # 1. 轮廓前景
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, params.morph_kernel)
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, k)
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = [c for c in contours if cv2.contourArea(c) > params.min_area]
        # 2. 霍夫线: 找车道线等直线结构
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=15,
                                 minLineLength=20, maxLineGap=30)
        hough_contours = []
        if lines is not None:
            margin = 6
            for line in lines:
                x1, y1, x2, y2 = line[0]
                bx = max(0, min(x1, x2) - margin)
                by = max(0, min(y1, y2) - margin)
                bw = min(image.shape[1] - bx, abs(x2 - x1) + 2 * margin)
                bh = min(image.shape[0] - by, abs(y2 - y1) + 2 * margin)
                if bw >= 10 and bh >= 5:
                    hough_contours.append(
                        np.array([[bx, by], [bx + bw, by],
                                  [bx + bw, by + bh], [bx, by + bh]]))
        if hough_contours:
            hough_contours = _merge_overlapping_bboxes(hough_contours, iou_thresh=0.5)
            contours = hough_contours + contours
        return _contours_to_bboxes(image, contours, "canny+hough", params, saliency_map=smap)
    elif params.use_adaptive_thresh:
        # 自适应阈值: 每个局部区域独立算, 不受远处 glare 影响
        # Otsu 先做一遍粗过滤, 自适应做精提取
        block = 31
        C = 8 + int(abs(params.thresh_bias) * 100)  # C 越大越严格
        binary = cv2.adaptiveThreshold(smap, 255,
                                        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                        cv2.THRESH_BINARY, block, C)
        # 开运算去噪
        k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, k_open)
    else:
        ot, _ = cv2.threshold(smap, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        adj = max(0, min(255, ot + params.thresh_bias * 255))
        _, binary = cv2.threshold(smap, adj, 255, cv2.THRESH_BINARY)

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, params.morph_kernel)
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = [c for c in contours if cv2.contourArea(c) > params.min_area]

    return _contours_to_bboxes(image, contours, "contour", params, smap)


# ================================================================
# 方法 3: laplacian + grid
# ================================================================

def _detect_multi_laplacian(image, params):
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, params.gaussian_blur_ksize, 0)
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_64F))

    R, C = params.laplacian_rows, params.laplacian_cols
    bh, bw = h//R, w//C
    blocks = []
    for r in range(R):
        for c in range(C):
            y1 = r*bh; y2 = (r+1)*bh if r<R-1 else h
            x1 = c*bw; x2 = (c+1)*bw if c<C-1 else w
            blocks.append((np.var(lap[y1:y2, x1:x2]), (x1,y1,x2-x1,y2-y1), r, c))
    blocks.sort(key=lambda x: x[0], reverse=True)
    num = max(1, int(len(blocks) * params.foreground_block_ratio))
    fg_set = set((r, c) for _, _, r, c in blocks[:num])
    return _clusters_to_bboxes(image, fg_set, "laplacian", params)


# ================================================================
# 方法 4: framediff
# ================================================================

def _detect_multi_framediff(curr_frame, prev_frame, params):
    if curr_frame.shape != prev_frame.shape:
        prev_frame = cv2.resize(prev_frame, (curr_frame.shape[1], curr_frame.shape[0]))
    gc = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY)
    gp = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
    gc = cv2.GaussianBlur(gc, (5,5), 0); gp = cv2.GaussianBlur(gp, (5,5), 0)
    diff = cv2.absdiff(gc, gp)
    _, binary = cv2.threshold(diff, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7,7))
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k, iterations=2)
    opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, k, iterations=1)
    contours, _ = cv2.findContours(opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = [c for c in contours if cv2.contourArea(c) > 100]
    return _contours_to_bboxes(curr_frame, contours, "framediff", params)


# ================================================================
# 内部: cluster → bboxes
# ================================================================

def _clusters_to_bboxes(image, fg_set, method_name, params, saliency_map=None):
    clusters = _find_clusters(fg_set)
    if not clusters:
        print(f"[INFO] [{method_name}] No clusters found.")
        return [], [], []
    clusters.sort(key=len, reverse=True)
    top = clusters[:params.max_foregrounds]
    bboxes, fg_crops, masks = [], [], []
    for i, cl in enumerate(top):
        bbox, fg = _cluster_bbox(image, cl, params)
        if bbox is None:
            continue
        bboxes.append(bbox)
        fg_crops.append(fg)
        masks.append(_make_mask(saliency_map, bbox) if saliency_map is not None
                     else _ones_mask(bbox[3], bbox[2]))
        print(f"  [{method_name}] FG#{i+1}: {bbox}")
    if not bboxes:
        print(f"[INFO] [{method_name}] All regions too small.")
        return [], [], []
    return bboxes, fg_crops, masks


def _cluster_bbox(image, cluster, params):
    h, w = image.shape[:2]
    max_r = max(r for r, _ in cluster); max_c = max(c for _, c in cluster)
    rows = params.grid_rows if max_r <= params.grid_rows else params.laplacian_rows
    cols = params.grid_cols if max_c <= params.grid_cols else params.laplacian_cols
    bh, bw = h//rows, w//cols
    mx, my, Mx, My = w, h, 0, 0
    for r, c in cluster:
        y1 = r*bh; y2 = (r+1)*bh if r<rows-1 else h
        x1 = c*bw; x2 = (c+1)*bw if c<cols-1 else w
        mx=min(mx,x1); my=min(my,y1); Mx=max(Mx,x2); My=max(My,y2)
    bw2, bh2 = Mx-mx, My-my
    if bw2<20 or bh2<20: return None, None
    return (mx, my, bw2, bh2), image[my:My, mx:Mx].copy()


# ================================================================
# 内部: contours → bboxes
# ================================================================

def _contours_to_bboxes(image, contours, method_name, params, saliency_map=None):
    if not contours:
        print(f"[INFO] [{method_name}] No contours found.")
        return [], [], []
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    top = contours[:params.max_foregrounds]
    bboxes, fg_crops, masks = [], [], []
    for i, c in enumerate(top):
        x, y, bw, bh = cv2.boundingRect(c)
        if bw<20 or bh<20: continue
        bbox = (x, y, bw, bh)
        bboxes.append(bbox)
        fg_crops.append(image[y:y+bh, x:x+bw].copy())
        masks.append(_make_mask(saliency_map, bbox) if saliency_map is not None
                     else _ones_mask(bh, bw))
        print(f"  [{method_name}] FG#{i+1}: {bbox}")
    if not bboxes:
        print(f"[INFO] [{method_name}] All contour boxes too small.")
        return [], [], []
    return bboxes, fg_crops, masks


def _find_clusters(fg_set):
    visited = set(); clusters = []
    for (r, c) in fg_set:
        if (r, c) in visited: continue
        cluster = set(); stack = [(r, c)]
        while stack:
            cr, cc = stack.pop()
            if (cr, cc) in visited or (cr, cc) not in fg_set: continue
            visited.add((cr, cc)); cluster.add((cr, cc))
            for dr, dc in [(1,0),(-1,0),(0,1),(0,-1)]:
                stack.append((cr+dr, cc+dc))
        clusters.append(cluster)
    return clusters


def _merge_overlapping_bboxes(contours, iou_thresh=0.5):
    """IoU 去重: 合并重叠矩形。iou_thresh 越高=越不合并。"""
    if len(contours) <= 1:
        return contours
    rects = [cv2.boundingRect(c) for c in contours]
    areas = [w * h for (_, _, w, h) in rects]
    keep = list(range(len(rects)))
    keep.sort(key=lambda i: areas[i], reverse=True)
    result = []
    while keep:
        i = keep.pop(0)
        x1, y1, w1, h1 = rects[i]
        result.append(contours[i])
        survivors = []
        for j in keep:
            x2, y2, w2, h2 = rects[j]
            ix = max(0, min(x1+w1, x2+w2) - max(x1, x2))
            iy = max(0, min(y1+h1, y2+h2) - max(y1, y2))
            inter = ix * iy
            iou = inter / min(areas[i], areas[j]) if min(areas[i], areas[j]) > 0 else 0
            if iou < iou_thresh:
                survivors.append(j)
        keep = survivors
    return result
