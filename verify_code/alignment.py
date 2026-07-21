"""
模板匹配像素级对齐
==================
以当前帧前景为模板，在前一帧中搜索最佳匹配位置，
实现前后帧前景区域的像素级平移对齐。
"""

import cv2

from . import config


def align_foreground_template(curr_frame, prev_frame, bbox):
    """
    以当前帧前景为模板，在前一帧搜索范围内匹配最佳位置。

    输入:
        curr_frame: 当前帧 (BGR)
        prev_frame: 前一帧 (BGR, 已与 curr 尺寸对齐)
        bbox:       前景矩形 (x, y, w, h)

    输出:
        aligned_prev_fg: 对齐后的前一帧前景 (与当前 bbox 尺寸一致)
        best_loc:        最佳匹配左上角坐标 (在 prev_frame 中)
    """
    x, y, w, h = bbox

    # 1. 提取当前帧前景作为匹配模板
    template = curr_frame[y:y + h, x:x + w]

    # 2. 确定搜索范围: bbox 向四周各扩展 SEARCH_EXPAND 像素
    search_x1 = max(0, x - config.SEARCH_EXPAND)
    search_y1 = max(0, y - config.SEARCH_EXPAND)
    search_x2 = min(prev_frame.shape[1], x + w + config.SEARCH_EXPAND)
    search_y2 = min(prev_frame.shape[0], y + h + config.SEARCH_EXPAND)

    search_region = prev_frame[search_y1:search_y2, search_x1:search_x2]

    # 边界保护: 搜索区域必须 >= 模板
    if search_region.shape[0] < h or search_region.shape[1] < w:
        print("[WARNING] Search region smaller than template, using original bbox.")
        aligned_prev_fg = prev_frame[y:y + h, x:x + w].copy()
        return aligned_prev_fg, (x, y)

    # 3. 模板匹配
    result = cv2.matchTemplate(search_region, template, config.MATCH_METHOD)
    _, max_val, _, max_loc = cv2.minMaxLoc(result)

    # max_loc 是 search_region 中的相对坐标 → 换算到全图
    best_loc = (search_x1 + max_loc[0], search_y1 + max_loc[1])

    # 4. 裁剪对齐后的前一帧前景
    aligned_prev_fg = prev_frame[best_loc[1]:best_loc[1] + h,
                                 best_loc[0]:best_loc[0] + w].copy()

    print(f"[ALIGN] Best match at ({best_loc[0]}, {best_loc[1]}), "
          f"score={max_val:.4f}")

    return aligned_prev_fg, best_loc
