"""
双图对齐测试脚本
================
提取 picturePrev 的所有前景, 对齐到 pictureCurr, 可视化展示。
模拟 frame_gap=20 的参数 (search_expand=160px)。
"""

import sys
from pathlib import Path
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "backend"))

from algorithms.fg_params import ForegroundParams
from algorithms.foreground_detector import detect_foreground
from algorithms.alignment import align_foreground_template

SAMPLES = Path(__file__).resolve().parent.parent / "samples"
PREV_PATH = SAMPLES / "picturePrev.png"
CURR_PATH = SAMPLES / "pictureCurr.png"
OUT_PATH = SAMPLES / "alignment_result.png"

# —— 模拟 gap=20 的参数 ——
params = ForegroundParams(
    method="contour",
    max_foregrounds=6,
    thresh_bias=0.10,
    search_expand=max(50, 20 * 8),  # 160px
    edge_match_weight=0.4,
)

BBOX_COLORS = [(0, 0, 255), (0, 255, 0), (255, 0, 0),
               (0, 255, 255), (255, 0, 255), (255, 255, 0)]


def main():
    prev = cv2.imread(str(PREV_PATH))
    curr = cv2.imread(str(CURR_PATH))
    if prev is None or curr is None:
        print(f"[ERROR] Cannot read images. prev={prev is not None} curr={curr is not None}")
        sys.exit(1)

    # 统一尺寸
    if prev.shape != curr.shape:
        print(f"[INFO] Resizing curr {curr.shape[:2]} -> {prev.shape[:2]}")
        curr = cv2.resize(curr, (prev.shape[1], prev.shape[0]))

    print(f"Prev: {PREV_PATH} {prev.shape[1]}x{prev.shape[0]}")
    print(f"Curr: {CURR_PATH} {curr.shape[1]}x{curr.shape[0]}")
    print(f"Params: search_expand={params.search_expand}px  "
          f"edge_weight={params.edge_match_weight}  max_fg={params.max_foregrounds}")
    print("=" * 60)

    # —— Step 1: 前景检测 ——
    print("\n[Step 1] Detecting foregrounds on PREV...")
    bboxes, fg_crops, sal_masks = detect_foreground(prev, params=params)
    print(f"  Found {len(bboxes)} foreground(s).")

    # —— Step 2: 逐前景对齐 ——
    print("\n[Step 2] Aligning each foreground to CURR...")
    alignments = []   # (bbox_prev, fg_prev, best_loc_curr, aligned_curr_fg)
    for i, bbox in enumerate(bboxes):
        print(f"\n  --- FG#{i+1} ---")
        aligned_curr, best_loc, score = align_foreground_template(prev, curr, bbox, params)
        x, y, w, h = bbox
        fg_prev = prev[y:y+h, x:x+w]
        px, py = best_loc
        dx, dy = px - x, py - y
        print(f"  prev_bbox=({x},{y})  ->  curr_match=({px},{py})  "
              f"displacement=({dx:+d},{dy:+d})px")
        alignments.append((bbox, fg_prev, best_loc, aligned_curr))

    # —— Step 3: 可视化 ——
    print("\n[Step 3] Generating visualization...")

    # 3a: 上半部分 — prev 标注所有前景框 + curr 标注匹配位置
    prev_ann = prev.copy()
    curr_ann = curr.copy()
    for i, (bbox, _, best_loc, _) in enumerate(alignments):
        x, y, w, h = bbox
        px, py = best_loc
        color = BBOX_COLORS[i % len(BBOX_COLORS)]
        # prev: 实线 bbox
        cv2.rectangle(prev_ann, (x, y), (x+w, y+h), color, 2)
        cv2.putText(prev_ann, f"FG{i+1}", (x, y-5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        # curr: 虚线 bbox (用 broken line 模拟)
        cv2.rectangle(curr_ann, (px, py), (px+w, py+h), color, 2)
        cv2.putText(curr_ann, f"FG{i+1}'", (px, py-5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    # 统一缩放
    TH = 480
    scale = TH / prev_ann.shape[0]
    TW = int(prev_ann.shape[1] * scale)
    pv = cv2.resize(prev_ann, (TW, TH))
    cv = cv2.resize(curr_ann, (TW, TH))
    cv2.putText(pv, "PREV (detected)", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(cv, "CURR (matched)", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    top_row = np.hstack([pv, cv])

    # 3b: 下半部分 — 每个前景: prev_fg | aligned_curr_fg
    fg_rows = []
    for i, (bbox, fg_prev, best_loc, aligned_curr) in enumerate(alignments):
        _, _, w, h = bbox
        color = BBOX_COLORS[i % len(BBOX_COLORS)]

        # 统一高度
        fg_h = 120
        fg_prev_r = cv2.resize(fg_prev, (max(1, int(w*fg_h/h)), fg_h))
        fg_curr_r = cv2.resize(aligned_curr, (max(1, int(w*fg_h/h)), fg_h))

        # 标注坐标
        label = f"FG{i+1}: prev({bbox[0]},{bbox[1]}) -> curr({best_loc[0]},{best_loc[1]})"
        cv2.putText(fg_prev_r, f"FG{i+1} prev", (3, 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
        cv2.putText(fg_curr_r, f"FG{i+1} curr", (3, 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

        pair = np.hstack([fg_prev_r, fg_curr_r])

        # 坐标文字行
        txt = np.full((20, pair.shape[1], 3), 40, dtype=np.uint8)
        cv2.putText(txt, label, (5, 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

        fg_rows.append(np.vstack([pair, txt]))

    # 统一下半部分宽度
    max_w = max(r.shape[1] for r in fg_rows)
    for i, row in enumerate(fg_rows):
        if row.shape[1] < max_w:
            pad = np.zeros((row.shape[0], max_w - row.shape[1], 3), dtype=np.uint8)
            fg_rows[i] = np.hstack([row, pad])

    bottom_panel = np.vstack(fg_rows)

    # 如果下半部分比上半宽，pad 上半
    total_w = max(top_row.shape[1], bottom_panel.shape[1])
    if top_row.shape[1] < total_w:
        pad = np.zeros((top_row.shape[0], total_w - top_row.shape[1], 3), dtype=np.uint8)
        top_row = np.hstack([top_row, pad])
    if bottom_panel.shape[1] < total_w:
        pad = np.zeros((bottom_panel.shape[0], total_w - bottom_panel.shape[1], 3), dtype=np.uint8)
        bottom_panel = np.hstack([bottom_panel, pad])

    # 分隔线
    sep = np.full((3, total_w, 3), 100, dtype=np.uint8)
    result = np.vstack([top_row, sep, bottom_panel])

    cv2.imwrite(str(OUT_PATH), result)
    print(f"\n[SAVED] {OUT_PATH}  ({result.shape[1]}x{result.shape[0]})")

    # 弹窗
    cv2.imshow("Alignment Test | Top: prev+curr  Bottom: per-FG comparison", result)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
