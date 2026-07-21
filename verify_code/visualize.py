"""
可视化工具
==========
多色网格线绘制、对比图生成、弹窗展示。
支持单个或多个前景 bbox。
"""

import cv2
import numpy as np
import os

from . import config

# 多前景显示颜色表 (BGR)
_BBOX_COLORS = [
    (0, 0, 255),     # 红色  FG #1
    (0, 255, 0),     # 绿色  FG #2
    (255, 0, 0),     # 蓝色  FG #3
]


def draw_grid_and_bbox(image, bboxes):
    """
    在图像上绘制 5x5 分块网格线 + 多色前景 bbox。

    输入:
        image: BGR 图像
        bboxes: 单个 (x,y,w,h) 或 [(x,y,w,h), ...] 或 None
    """
    annotated = image.copy()
    h, w = annotated.shape[:2]
    block_h = h // config.GRID_ROWS
    block_w = w // config.GRID_COLS

    # 半透明绿色网格线
    overlay = annotated.copy()
    for r in range(1, config.GRID_ROWS):
        y_line = r * block_h
        cv2.line(overlay, (0, y_line), (w, y_line), (0, 255, 0), 1)
    for c in range(1, config.GRID_COLS):
        x_line = c * block_w
        cv2.line(overlay, (x_line, 0), (x_line, h), (0, 255, 0), 1)
    annotated = cv2.addWeighted(overlay, 0.4, annotated, 0.6, 0)

    # 前景 bbox(es)
    if bboxes is not None:
        if isinstance(bboxes, tuple) and len(bboxes) == 4 and isinstance(bboxes[0], int):
            bboxes = [bboxes]  # 单 bbox → 列表
        for i, (x, y, bw, bh) in enumerate(bboxes):
            color = _BBOX_COLORS[i % len(_BBOX_COLORS)]
            cv2.rectangle(annotated, (x, y), (x + bw, y + bh), color, 2)
            cv2.putText(annotated, f"FG{i+1}", (x, y - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

    return annotated


def add_title(img, title):
    """在图像左上角叠加标题文字。"""
    titled = img.copy()
    cv2.putText(titled, title, (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 255, 255), 2)
    return titled


def save_dehaze_comparison(curr_frame, prev_frame, global_avg, result,
                           bboxes, output_path):
    """
    2x2 四宫格对比图:
      上行: 前一帧(prev) | 当前帧(curr)         ← 输入
      下行: 全局平均对照  | 本算法输出(网格+框)  ← 输出
    """
    result_annotated = draw_grid_and_bbox(result, bboxes)

    h_target = min(curr_frame.shape[0], 400)
    scale = h_target / curr_frame.shape[0]
    w_target = int(curr_frame.shape[1] * scale)

    # 前一帧也统一尺寸
    if prev_frame.shape != curr_frame.shape:
        prev_frame = cv2.resize(prev_frame, (curr_frame.shape[1], curr_frame.shape[0]))
    prev_r = cv2.resize(prev_frame, (w_target, h_target))
    curr_r = cv2.resize(curr_frame, (w_target, h_target))
    avg_r = cv2.resize(global_avg, (w_target, h_target))
    res_r = cv2.resize(result_annotated, (w_target, h_target))

    top_row = np.hstack([
        add_title(prev_r, "Previous Frame"),
        add_title(curr_r, "Current Frame"),
    ])
    bottom_row = np.hstack([
        add_title(avg_r, "Global Average (Baseline)"),
        add_title(res_r, "Ours (w/ Grid + Bbox)"),
    ])

    comparison = np.vstack([top_row, bottom_row])
    cv2.imwrite(output_path, comparison)
    print(f"[SAVED] Comparison: {output_path}")


def save_foreground_extraction(curr_frame, bboxes, fg_crops, output_path):
    """
    保存前景提取结果图 (支持多个前景纵向堆叠):
      左侧: 原图标注所有前景框
      右侧: 所有裁剪前景纵向堆叠
    """
    annotated = curr_frame.copy()
    for i, (x, y, w, h) in enumerate(bboxes):
        color = _BBOX_COLORS[i % len(_BBOX_COLORS)]
        cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)
        cv2.putText(annotated, f"FG{i+1}", (x, y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

    h_target = 200
    scale_ann = h_target / annotated.shape[0]
    ann_r = cv2.resize(annotated,
                       (int(annotated.shape[1] * scale_ann), h_target))

    # 所有前景纵向堆叠
    fg_h_each = h_target // max(len(fg_crops), 1)
    fg_resized = []
    for fg in fg_crops:
        fg_r = cv2.resize(fg, (max(1, int(fg.shape[1] * fg_h_each / fg.shape[0])), fg_h_each))
        cv2.putText(fg_r, f"FG{len(fg_resized)+1}", (5, 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        fg_resized.append(fg_r)

    # 统一宽度
    fg_width = max(f.shape[1] for f in fg_resized)
    fg_stack = []
    for f in fg_resized:
        if f.shape[1] < fg_width:
            pad = np.zeros((f.shape[0], fg_width - f.shape[1], 3), dtype=np.uint8)
            f = np.hstack([f, pad])
        fg_stack.append(f)

    fg_panel = np.vstack(fg_stack) if fg_stack else np.zeros((h_target, fg_width, 3), dtype=np.uint8)

    # 补齐高度差
    if fg_panel.shape[0] < h_target:
        pad_h = h_target - fg_panel.shape[0]
        pad = np.zeros((pad_h, fg_panel.shape[1], 3), dtype=np.uint8)
        fg_panel = np.vstack([fg_panel, pad])

    comparison = np.hstack([ann_r, fg_panel])
    cv2.imwrite(output_path, comparison)
    print(f"[SAVED] Foreground extraction: {output_path}")


def show_foreground_result(image, bboxes, fg_crops):
    """
    弹窗展示前景检测效果。

    输入:
        image:   原图
        bboxes:  [(x,y,w,h), ...]
        fg_crops: [crop1, ...]
    """
    if not bboxes:
        print("[INFO] No foreground to display.")
        return

    annotated = image.copy()
    for i, (x, y, w, h) in enumerate(bboxes):
        color = _BBOX_COLORS[i % len(_BBOX_COLORS)]
        cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)
        cv2.putText(annotated, f"FG{i+1}", (x, y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    target_h = 400
    scale_ann = target_h / annotated.shape[0]
    ann_display = cv2.resize(annotated,
                             (int(annotated.shape[1] * scale_ann), target_h))

    # 前景堆叠
    fg_count = len(fg_crops)
    fg_h_each = target_h // max(fg_count, 1)
    fg_panels = []
    for i, fg in enumerate(fg_crops):
        fg_r = cv2.resize(fg, (max(1, int(fg.shape[1] * fg_h_each / fg.shape[0])), fg_h_each))
        cv2.putText(fg_r, f"FG{i+1}", (5, 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        fg_panels.append(fg_r)

    # 统一右侧面板宽度
    fg_width = max(f.shape[1] for f in fg_panels)
    fg_stack = []
    for f in fg_panels:
        if f.shape[1] < fg_width:
            pad = np.zeros((f.shape[0], fg_width - f.shape[1], 3), dtype=np.uint8)
            f = np.hstack([f, pad])
        fg_stack.append(f)
    fg_panel = np.vstack(fg_stack)

    # 补齐高度差 (整数除法可能产生1px偏差)
    if fg_panel.shape[0] < target_h:
        pad_h = target_h - fg_panel.shape[0]
        pad = np.zeros((pad_h, fg_panel.shape[1], 3), dtype=np.uint8)
        fg_panel = np.vstack([fg_panel, pad])

    comparison = np.hstack([ann_display, fg_panel])

    cv2.imshow("Foreground Detection | Left: Annotated  Right: Crops", comparison)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def show_alignment_result(prev_frame, curr_frame, bboxes_prev, aligned_curr_fgs):
    """
    弹窗展示对齐效果:
      左: 从 prev 帧检测到的清晰前景 (模板)
      右: 在 curr 帧中匹配到的对应区域
    """
    if not bboxes_prev:
        return

    panels = []
    for i, (bbox, aligned_curr_fg) in enumerate(zip(bboxes_prev, aligned_curr_fgs)):
        x, y, w, h = bbox
        prev_fg = prev_frame[y:y + h, x:x + w]

        target_h = 150
        prev_r = cv2.resize(prev_fg,
                            (int(w * target_h / h), target_h))
        curr_r = cv2.resize(aligned_curr_fg,
                            (int(w * target_h / h), target_h))

        cv2.putText(prev_r, f"FG{i+1} PREV (clear)", (5, 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        cv2.putText(curr_r, f"FG{i+1} CURR (matched)", (5, 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        pair = np.hstack([prev_r, curr_r])
        panels.append(pair)

    if panels:
        max_w = max(p.shape[1] for p in panels)
        for i, p in enumerate(panels):
            if p.shape[1] < max_w:
                pad = np.zeros((p.shape[0], max_w - p.shape[1], 3), dtype=np.uint8)
                panels[i] = np.hstack([p, pad])
        comparison = np.vstack(panels)
        cv2.imshow("Alignment | Left: PREV FG (clear)  Right: CURR FG (matched)",
                   comparison)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
