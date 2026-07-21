"""
主流程编排器
============
核心思路:
  1. 在前一帧(清晰)检测前景 → 前一帧目标看得更清
  2. 以 prev 前景为模板 → 在当前帧(有雾)中搜索对应位置
  3. 将 prev 的清晰前景覆盖到当前帧对应位置 → 消除雾的遮挡
"""

import cv2
import numpy as np
import os

from . import config
from .foreground_detector import detect_foreground
from .alignment import align_foreground_template
from .fusion import fuse_background, blend_multi_foregrounds_v2
from .postprocess import contrast_stretch
from .visualize import (
    save_dehaze_comparison,
    save_foreground_extraction,
    show_foreground_result,
    show_alignment_result,
    draw_grid_and_bbox,
)


def process_dehaze(curr_path, prev_path, output_dir=None,
                   fg_method='contour'):
    """
    双帧去雾主流程。

    逻辑:
      - 在 prev 帧(前一帧, 较清晰)上检测前景 (车辆等目标)
      - 以 prev 前景为模板, 在 curr 帧(当前帧, 有雾)中匹配对应位置
      - 将 prev 清晰前景覆盖到 curr 匹配位置, 羽化拼接

    输入:
        curr_path:  当前帧(有雾)图像路径
        prev_path:  前一帧(较清晰)图像路径
        output_dir: 结果保存目录
        fg_method:  前景检测算法
    """
    if output_dir is None:
        output_dir = os.path.dirname(curr_path)

    # ---- 读取图像 ----
    curr_frame = cv2.imread(curr_path, cv2.IMREAD_COLOR)
    prev_frame = cv2.imread(prev_path, cv2.IMREAD_COLOR)

    if curr_frame is None:
        raise FileNotFoundError(f"Cannot read current frame: {curr_path}")
    if prev_frame is None:
        raise FileNotFoundError(f"Cannot read previous frame: {prev_path}")

    # 统一尺寸
    if curr_frame.shape != prev_frame.shape:
        print(f"[INFO] Resizing prev {prev_frame.shape[:2]} -> {curr_frame.shape[:2]}")
        prev_frame = cv2.resize(prev_frame,
                                (curr_frame.shape[1], curr_frame.shape[0]))

    print(f"[INFO] Image size: {curr_frame.shape[1]}x{curr_frame.shape[0]}")
    print(f"[INFO] Foreground detection runs on PREV frame (clearer).")

    # ================================================================
    # Step 1: 在 PREV 帧上检测前景 (前一帧物体更清晰)
    # ================================================================
    print("\n" + "=" * 60)
    print(f"STEP 1: Detect Foreground on PREV Frame "
          f"(method={fg_method}, max={config.MAX_FOREGROUNDS})")
    print("=" * 60)
    prev_for_fd = curr_frame if fg_method == 'framediff' else None
    bboxes_prev, fg_crops_prev = detect_foreground(prev_frame,
                                                    method=fg_method,
                                                    prev_frame=prev_for_fd)
    print(f"  Detected {len(bboxes_prev)} foreground(s) on PREV frame.")

    # ================================================================
    # Step 2-4: 分层融合
    # ================================================================
    if not bboxes_prev:
        print("[FALLBACK] No valid foreground, using global weighted average.")
        result = (curr_frame.astype(np.float32) * config.FUSION_WEIGHT_CURR
                  + prev_frame.astype(np.float32) * config.FUSION_WEIGHT_PREV)
        result = result.astype(np.uint8)
        result = contrast_stretch(result)
        bbox_out = None
        best_locs = []
        fg_crops_prev = []
    else:
        # Step 2: 背景融合 (整图)
        print("\n" + "=" * 60)
        print("STEP 2: Background Fusion")
        print("=" * 60)
        bg_fused = fuse_background(curr_frame, prev_frame)
        print(f"[BG] Weighted avg: curr={config.FUSION_WEIGHT_CURR}, "
              f"prev={config.FUSION_WEIGHT_PREV}")

        # Step 3: 模板匹配 —— prev 前景 → 搜索在 curr 中的位置
        print("\n" + "=" * 60)
        print(f"STEP 3: Align PREV foregrounds → CURR frame x{len(bboxes_prev)}")
        print("=" * 60)
        aligned_curr_fgs = []   # curr 帧中匹配到的区域
        best_locs = []          # 匹配位置 (在 curr 坐标系下)

        for i, bbox in enumerate(bboxes_prev):
            print(f"\n  --- FG #{i+1} (from PREV) ---")
            # 以 prev 前景为模板，在 curr 中搜索
            aligned_curr_fg, best_loc = align_foreground_template(
                prev_frame,      # 模板来源: prev 帧
                curr_frame,      # 搜索范围: curr 帧
                bbox)
            aligned_curr_fgs.append(aligned_curr_fg)
            best_locs.append(best_loc)

            # 打印位移信息
            dx = best_loc[0] - bbox[0]
            dy = best_loc[1] - bbox[1]
            print(f"  [MATCH] prev_bbox={bbox[:2]}  →  curr_pos={best_loc}  "
                  f"displacement=({dx:+d}, {dy:+d})px")

        # 弹窗: prev 清晰前景 vs curr 匹配到的区域
        print("\n  Displaying alignment: PREV FG (clear) vs CURR match (foggy)...")
        show_alignment_result(prev_frame, curr_frame, bboxes_prev, aligned_curr_fgs)

        # Step 4: 羽化拼接 —— prev 清晰前景覆盖到 curr 匹配位置
        print("\n" + "=" * 60)
        print("STEP 4: Overlay PREV foregrounds onto CURR positions")
        print("=" * 60)
        result = blend_multi_foregrounds_v2(
            bg_fused, prev_frame, bboxes_prev, aligned_curr_fgs, best_locs)
        # 构造完整 bbox: (x, y) + 尺寸来自 bboxes_prev
        bbox_out = [(px, py, pw, ph)
                    for (px, py), (_, _, pw, ph)
                    in zip(best_locs, bboxes_prev)]

    # ================================================================
    # Step 5: 后处理
    # ================================================================
    print("\n" + "=" * 60)
    print("STEP 5: Post-processing (Contrast Stretch)")
    print("=" * 60)
    result = contrast_stretch(result)

    # 对照组: 全局直接平均
    global_avg = (curr_frame.astype(np.float32) * 0.5
                  + prev_frame.astype(np.float32) * 0.5).astype(np.uint8)
    global_avg = contrast_stretch(global_avg)

    # ================================================================
    # 可视化 & 保存
    # ================================================================
    print("\n" + "=" * 60)
    print("Saving results...")
    print("=" * 60)

    # 三幅对比图 (2x2)
    comp_path = os.path.join(output_dir, "dehaze_comparison.png")
    save_dehaze_comparison(curr_frame, prev_frame, global_avg,
                           result, bbox_out, comp_path)

    # 前景提取图 (prev 帧 + 检测到的前景)
    if bboxes_prev:
        fg_path = os.path.join(output_dir, "foreground_extraction.png")
        save_foreground_extraction(prev_frame, bboxes_prev, fg_crops_prev, fg_path)
        show_foreground_result(prev_frame, bboxes_prev, fg_crops_prev)

    # 最终结果
    result_annotated = draw_grid_and_bbox(result, bbox_out)
    res_path = os.path.join(output_dir, "dehaze_result.png")
    cv2.imwrite(res_path, result_annotated)
    print(f"[SAVED] Final result: {res_path}")

    print("\n[DONE] All processing complete!")
    return result, bbox_out
