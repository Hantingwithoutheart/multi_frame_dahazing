"""
双帧多帧去雾算法 — 简化版
============================================================
核心方案:
  5x5 粗分块定位前景 + 静态显著性检测 + 模板匹配像素级对齐 + 前后景分层融合

依赖: opencv-python, numpy  (无其他第三方库)

作者: ECE4512 Project
日期: 2026-06-18
============================================================
"""

import cv2
import numpy as np
import os
import sys

# ============================================================
# 全局可调参数
# ============================================================

GRID_ROWS = 5                # 分块行数
GRID_COLS = 5                # 分块列数
FOREGROUND_BLOCK_RATIO = 0.2 # 前景块比例 (top 20%)
GAUSSIAN_BLUR_KSIZE = (3, 3) # 显著图前置高斯模糊核尺寸

FUSION_WEIGHT_CURR = 0.6     # 融合时当前帧权重
FUSION_WEIGHT_PREV = 0.4     # 融合时前一帧权重

SEARCH_EXPAND = 50           # 模板匹配搜索扩展像素
MATCH_METHOD = cv2.TM_CCOEFF_NORMED  # 模板匹配方法

FEATHER_RADIUS = 3           # 羽化半径 (像素)

# ============================================================
# 1. 独立前景检测模块
# ============================================================

def detect_foreground_saliency(image):
    """
    基于静态显著性 + 5x5 分块的前景检测

    输入:
        image: BGR 格式图像 (numpy array)

    输出:
        bbox:         前景外接矩形 (x, y, w, h)，若未检测到则返回 None
        foreground_crop: 从原图裁剪的前景区域，若未检测到则返回 None
    """
    h, w = image.shape[:2]

    # 1.1 转灰度 + 高斯模糊抑制噪声
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, GAUSSIAN_BLUR_KSIZE, 0)

    # 1.2 静态显著性检测 (FineGrained: 基于中心-周边对比)
    saliency = cv2.saliency.StaticSaliencyFineGrained_create()
    success, saliency_map = saliency.computeSaliency(gray)
    if not success:
        # 退化: 使用 Spectral Residual 作为备选
        saliency = cv2.saliency.StaticSaliencySpectralResidual_create()
        success, saliency_map = saliency.computeSaliency(gray)

    # 归一化到 0-255
    saliency_map = (saliency_map * 255).astype(np.uint8)

    # 1.3 5x5 均匀分块，统计每块平均显著值
    block_h = h // GRID_ROWS
    block_w = w // GRID_COLS
    blocks = []  # 每个元素: (mean_saliency, (x, y, w, h), row, col)

    for r in range(GRID_ROWS):
        for c in range(GRID_COLS):
            y1 = r * block_h
            y2 = (r + 1) * block_h if r < GRID_ROWS - 1 else h
            x1 = c * block_w
            x2 = (c + 1) * block_w if c < GRID_COLS - 1 else w
            block_sal = saliency_map[y1:y2, x1:x2]
            mean_val = np.mean(block_sal)
            blocks.append((mean_val, (x1, y1, x2 - x1, y2 - y1), r, c))

    # 1.4 按显著值降序排序，取前 20% 为前景块
    blocks.sort(key=lambda x: x[0], reverse=True)
    num_fg_blocks = max(1, int(len(blocks) * FOREGROUND_BLOCK_RATIO))
    fg_blocks = blocks[:num_fg_blocks]

    # 1.5 计算前景块的最小外接矩形
    min_x, min_y = w, h
    max_x, max_y = 0, 0
    for _, (bx, by, bw_, bh_), _, _ in fg_blocks:
        min_x = min(min_x, bx)
        min_y = min(min_y, by)
        max_x = max(max_x, bx + bw_)
        max_y = max(max_y, by + bh_)

    bbox = (min_x, min_y, max_x - min_x, max_y - min_y)

    # 验证 bbox 有效性: 面积太小视为无前景
    if bbox[2] < 20 or bbox[3] < 20:
        print("[INFO] Foreground region too small (< 20px), degrading to global average.")
        return None, None

    # 1.6 裁剪前景区域
    foreground_crop = image[min_y:max_y, min_x:max_x].copy()

    # 1.7 可视化: 弹窗 + 打印信息
    print(f"[FOREGROUND DETECTED]  bbox: x={bbox[0]}, y={bbox[1]}, "
          f"w={bbox[2]}, h={bbox[3]}  |  size={bbox[2]}x{bbox[3]}")

    return bbox, foreground_crop


def show_foreground_result(image, bbox, foreground_crop):
    """
    附加展示: 原始图(标注前景框) | 裁剪出的前景区域
    """
    if bbox is None:
        print("[INFO] No foreground to display.")
        return

    x, y, w, h = bbox
    annotated = image.copy()
    cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 0, 255), 2)
    cv2.putText(annotated, "Foreground", (x, y - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    # 横向拼接: 统一高度后拼接
    target_h = 400
    scale_ann = target_h / annotated.shape[0]
    ann_display = cv2.resize(annotated, (int(annotated.shape[1] * scale_ann), target_h))
    scale_fg = target_h / foreground_crop.shape[0]
    fg_display = cv2.resize(foreground_crop, (int(foreground_crop.shape[1] * scale_fg), target_h))
    # 给前景图加标题方便区分
    cv2.putText(fg_display, "FG Crop", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    comparison = np.hstack([ann_display, fg_display])

    cv2.imshow("Foreground Detection Result | Left: Annotated  Right: Crop", comparison)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


# ============================================================
# 2. 背景区域双帧融合
# ============================================================

def fuse_background(curr_frame, prev_frame, bbox):
    """
    对 bbox 框外区域做加权平均融合

    输入:
        curr_frame: 当前帧 (BGR)
        prev_frame: 前一帧 (BGR, 已与 curr 尺寸对齐)
        bbox:       前景矩形 (x, y, w, h)

    输出:
        fused_bg: 背景融合图像 (与 curr_frame 同尺寸)
    """
    h, w = curr_frame.shape[:2]
    fused_bg = curr_frame.astype(np.float32) * FUSION_WEIGHT_CURR + \
               prev_frame.astype(np.float32) * FUSION_WEIGHT_PREV
    fused_bg = fused_bg.astype(np.uint8)

    # 仅返回背景部分 — foreground 区域保留原始当前帧
    # 注意: 这里先做整图融合，前景区域在 blend 时再覆盖
    return fused_bg


# ============================================================
# 3. 前景区域模板匹配像素级对齐
# ============================================================

def align_foreground_template(curr_frame, prev_frame, bbox):
    """
    以当前帧前景为模板，在前一帧中搜索最佳匹配位置

    输入:
        curr_frame: 当前帧 (BGR)
        prev_frame: 前一帧 (BGR, 与 curr 尺寸一致)
        bbox:       前景矩形 (x, y, w, h)

    输出:
        aligned_prev_fg: 对齐后的前一帧前景区域 (与当前 bbox 尺寸一致)
        best_loc:        最佳匹配的左上角坐标 (在 prev_frame 中)
    """
    x, y, w, h = bbox

    # 3.1 提取当前帧前景作为模板
    template = curr_frame[y:y + h, x:x + w]

    # 3.2 确定搜索范围: bbox 中心向四周扩展 SEARCH_EXPAND 像素
    search_x1 = max(0, x - SEARCH_EXPAND)
    search_y1 = max(0, y - SEARCH_EXPAND)
    search_x2 = min(prev_frame.shape[1], x + w + SEARCH_EXPAND)
    search_y2 = min(prev_frame.shape[0], y + h + SEARCH_EXPAND)

    search_region = prev_frame[search_y1:search_y2, search_x1:search_x2]

    # 边界保护: 搜索区域必须 ≥ 模板
    if search_region.shape[0] < h or search_region.shape[1] < w:
        print("[WARNING] Search region smaller than template, using original bbox.")
        aligned_prev_fg = prev_frame[y:y + h, x:x + w].copy()
        return aligned_prev_fg, (x, y)

    # 3.3 模板匹配
    result = cv2.matchTemplate(search_region, template, MATCH_METHOD)
    _, max_val, _, max_loc = cv2.minMaxLoc(result)

    # max_loc 是在 search_region 中的相对坐标
    best_loc = (search_x1 + max_loc[0], search_y1 + max_loc[1])

    # 3.4 裁剪对齐后的前一帧前景
    aligned_prev_fg = prev_frame[best_loc[1]:best_loc[1] + h,
                                 best_loc[0]:best_loc[0] + w].copy()

    print(f"[ALIGN] Best match at ({best_loc[0]}, {best_loc[1]}), "
          f"score={max_val:.4f}")

    return aligned_prev_fg, best_loc


# ============================================================
# 4. 前后景软拼接 (羽化)
# ============================================================

def blend_foreground_background(bg_fused, curr_frame, prev_frame, bbox,
                                aligned_prev_fg):
    """
    羽化掩码 + 前景融合 + 拼接回背景

    输入:
        bg_fused:         背景融合图 (整图)
        curr_frame:       当前帧
        prev_frame:       前一帧
        bbox:             前景矩形 (x, y, w, h)
        aligned_prev_fg:  对齐后的前一帧前景

    输出:
        result: 最终融合图像
    """
    x, y, w, h = bbox
    curr_fg = curr_frame[y:y + h, x:x + w].astype(np.float32)

    # 4.1 生成羽化掩码 (中心 = 1, 边缘 3px 高斯过渡)
    mask = np.ones((h, w), dtype=np.float32)

    if FEATHER_RADIUS > 0 and h > 2 * FEATHER_RADIUS and w > 2 * FEATHER_RADIUS:
        # 对掩码边缘做高斯模糊实现羽化
        # 先创建边缘为 0 的过渡带
        edge_mask = np.zeros((h, w), dtype=np.float32)
        edge_mask[FEATHER_RADIUS:h - FEATHER_RADIUS,
                  FEATHER_RADIUS:w - FEATHER_RADIUS] = 1.0
        # 高斯模糊边缘过渡
        ksize = FEATHER_RADIUS * 2 + 1
        mask = cv2.GaussianBlur(edge_mask, (ksize, ksize), FEATHER_RADIUS)

    # 4.2 前景融合 (加权平均)
    fg_fused = curr_fg * FUSION_WEIGHT_CURR + \
               aligned_prev_fg.astype(np.float32) * FUSION_WEIGHT_PREV

    # 4.3 通过羽化掩码拼接前后景
    result = bg_fused.copy().astype(np.float32)
    mask_3ch = np.stack([mask, mask, mask], axis=-1)
    result[y:y + h, x:x + w] = result[y:y + h, x:x + w] * (1 - mask_3ch) + \
                                fg_fused * mask_3ch

    return result.astype(np.uint8)


# ============================================================
# 5. 后处理: 对比度拉伸
# ============================================================

def contrast_stretch(image):
    """
    线性对比度拉伸: 将像素值拉伸到 0-255 范围
    """
    img_min = image.min()
    img_max = image.max()
    if img_max - img_min < 1e-6:
        return image.astype(np.uint8)
    stretched = (image.astype(np.float32) - img_min) / (img_max - img_min) * 255
    return stretched.astype(np.uint8)


# ============================================================
# 绘制可视化的分块网格 + bbox 框
# ============================================================

def draw_grid_and_bbox(image, bbox):
    """
    在图像上绘制 5x5 分块网格线和红色前景 bbox
    """
    annotated = image.copy()
    h, w = annotated.shape[:2]
    block_h = h // GRID_ROWS
    block_w = w // GRID_COLS

    # 绘制网格线 (半透明绿色)
    overlay = annotated.copy()
    for r in range(1, GRID_ROWS):
        y_line = r * block_h
        cv2.line(overlay, (0, y_line), (w, y_line), (0, 255, 0), 1)
    for c in range(1, GRID_COLS):
        x_line = c * block_w
        cv2.line(overlay, (x_line, 0), (x_line, h), (0, 255, 0), 1)
    annotated = cv2.addWeighted(overlay, 0.4, annotated, 0.6, 0)

    # 绘制前景 bbox (红色)
    if bbox is not None:
        x, y, bw, bh = bbox
        cv2.rectangle(annotated, (x, y), (x + bw, y + bh), (0, 0, 255), 2)

    return annotated


# ============================================================
# 6. 主处理流程
# ============================================================

def process_dehaze(curr_path, prev_path, output_dir=None):
    """
    双帧去雾主流程

    输入:
        curr_path: 当前帧图像路径
        prev_path: 前一帧图像路径
        output_dir: 结果保存目录 (默认与当前帧同目录)

    输出:
        保存三张结果图到 output_dir
    """
    if output_dir is None:
        output_dir = os.path.dirname(curr_path)

    # 6.0 读取图像
    curr_frame = cv2.imread(curr_path, cv2.IMREAD_COLOR)
    prev_frame = cv2.imread(prev_path, cv2.IMREAD_COLOR)

    if curr_frame is None:
        raise FileNotFoundError(f"Cannot read current frame: {curr_path}")
    if prev_frame is None:
        raise FileNotFoundError(f"Cannot read previous frame: {prev_path}")

    # 统一尺寸 (以当前帧为准)
    if curr_frame.shape != prev_frame.shape:
        print(f"[INFO] Resizing prev frame {prev_frame.shape[:2]} -> {curr_frame.shape[:2]}")
        prev_frame = cv2.resize(prev_frame,
                                (curr_frame.shape[1], curr_frame.shape[0]))

    print(f"[INFO] Image size: {curr_frame.shape[1]}x{curr_frame.shape[0]}")

    # 6.1 独立前景检测
    print("\n" + "=" * 60)
    print("STEP 1: Foreground Detection (Saliency + 5x5 Blocks)")
    print("=" * 60)
    bbox, foreground_crop = detect_foreground_saliency(curr_frame)

    # 6.2 若未检测到前景 → 退化全局平均
    if bbox is None:
        print("[FALLBACK] No valid foreground, using global weighted average.")
        result = (curr_frame.astype(np.float32) * FUSION_WEIGHT_CURR +
                  prev_frame.astype(np.float32) * FUSION_WEIGHT_PREV).astype(np.uint8)
        result = contrast_stretch(result)
        bbox_dummy = None
    else:
        # 6.3 背景融合
        print("\n" + "=" * 60)
        print("STEP 2: Background Fusion")
        print("=" * 60)
        bg_fused = fuse_background(curr_frame, prev_frame, bbox)
        print(f"[BG FUSION] Weighted average: curr={FUSION_WEIGHT_CURR}, prev={FUSION_WEIGHT_PREV}")

        # 6.4 前景模板匹配对齐
        print("\n" + "=" * 60)
        print("STEP 3: Foreground Template Alignment")
        print("=" * 60)
        aligned_prev_fg, best_loc = align_foreground_template(curr_frame, prev_frame, bbox)

        # 6.5 前后景羽化拼接
        print("\n" + "=" * 60)
        print("STEP 4: Feathered Blending")
        print("=" * 60)
        result = blend_foreground_background(bg_fused, curr_frame, prev_frame,
                                              bbox, aligned_prev_fg)
        bbox_dummy = bbox

    # 6.6 后处理: 对比度拉伸
    print("\n" + "=" * 60)
    print("STEP 5: Post-processing (Contrast Stretch)")
    print("=" * 60)
    result = contrast_stretch(result)

    # 6.7 全局直接平均 (对照)
    global_avg = (curr_frame.astype(np.float32) * 0.5 +
                  prev_frame.astype(np.float32) * 0.5).astype(np.uint8)
    global_avg = contrast_stretch(global_avg)

    # ========================================================
    # 可视化 & 保存
    # ========================================================

    # 图1: 三幅对比图
    print("\n" + "=" * 60)
    print("Generating comparison visualization...")
    print("=" * 60)

    result_annotated = draw_grid_and_bbox(result, bbox_dummy)

    h_target = min(curr_frame.shape[0], 500)  # 统一高度便于查看
    scale = h_target / curr_frame.shape[0]
    w_target = int(curr_frame.shape[1] * scale)

    curr_resized = cv2.resize(curr_frame, (w_target, h_target))
    avg_resized = cv2.resize(global_avg, (w_target, h_target))
    result_resized = cv2.resize(result_annotated, (w_target, h_target))

    # 添加标题
    def add_title(img, title):
        titled = img.copy()
        cv2.putText(titled, title, (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 255, 255), 2)
        return titled

    comparison = np.hstack([
        add_title(curr_resized, "Original Current Frame"),
        add_title(avg_resized, "Global Average (Baseline)"),
        add_title(result_resized, "Ours (w/ Grid + Bbox)")
    ])

    comp_path = os.path.join(output_dir, "dehaze_comparison.png")
    cv2.imwrite(comp_path, comparison)
    print(f"[SAVED] Comparison: {comp_path}")

    # 图2: 前景提取结果
    if bbox is not None and foreground_crop is not None:
        x, y, w, h = bbox
        annotated_orig = curr_frame.copy()
        cv2.rectangle(annotated_orig, (x, y), (x + w, y + h), (0, 0, 255), 2)
        cv2.putText(annotated_orig, f"FG: {w}x{h}", (x, y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

        h_fg = 200
        scale_fg = h_fg / h
        annotated_resized = cv2.resize(annotated_orig,
                                       (int(curr_frame.shape[1] * scale_fg * h_fg / curr_frame.shape[0]), h_fg))
        fg_crop_resized = cv2.resize(foreground_crop, (int(w * scale_fg * 2), h_fg))

        fg_comparison = np.hstack([
            add_title(annotated_resized, "Original with Bbox"),
            add_title(fg_crop_resized, "Cropped Foreground")
        ])
        fg_path = os.path.join(output_dir, "foreground_extraction.png")
        cv2.imwrite(fg_path, fg_comparison)
        print(f"[SAVED] Foreground extraction: {fg_path}")

        # 弹窗展示前景检测效果
        show_foreground_result(curr_frame, bbox, foreground_crop)

    # 保存最终结果原图
    result_path = os.path.join(output_dir, "dehaze_result.png")
    cv2.imwrite(result_path, result_annotated)
    print(f"[SAVED] Final result: {result_path}")

    # 弹窗展示三幅对比
    print("\nDisplaying comparison (press any key to close)...")
    cv2.imshow("Dehaze Result Comparison | Left: Original | Mid: Global Avg | Right: Ours",
               comparison)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    print("\n[DONE] All processing complete!")
    return result, comparison, bbox


# ============================================================
# 入口
# ============================================================

if __name__ == "__main__":
    # 指定输入图片路径
    PROJECT_DIR = r"c:\code\pythonProject\ECE4512\project"

    # 使用 1.png 作为当前帧, 2.png 作为前一帧
    curr_image_path = os.path.join(PROJECT_DIR, "1.png")
    prev_image_path = os.path.join(PROJECT_DIR, "2.png")
    output_directory = PROJECT_DIR

    # 检查文件是否存在
    for p in [curr_image_path, prev_image_path]:
        if not os.path.exists(p):
            print(f"[ERROR] File not found: {p}")
            sys.exit(1)

    result_img, comp_img, detected_bbox = process_dehaze(
        curr_image_path, prev_image_path, output_directory
    )

    # ========================================================
    # 额外演示: 独立调用前景检测模块
    # ========================================================
    print("\n" + "=" * 60)
    print("BONUS: Standalone Foreground Detection Demo on 3.png")
    print("=" * 60)

    demo_path = os.path.join(PROJECT_DIR, "3.png")
    if os.path.exists(demo_path):
        demo_img = cv2.imread(demo_path, cv2.IMREAD_COLOR)
        if demo_img is not None:
            demo_bbox, demo_fg = detect_foreground_saliency(demo_img)
            if demo_bbox is not None:
                show_foreground_result(demo_img, demo_bbox, demo_fg)
    else:
        print(f"[SKIP] 3.png not found, skipping standalone demo.")
