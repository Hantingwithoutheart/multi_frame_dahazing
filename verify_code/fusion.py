"""
前后景分层融合
==============
背景区域加权平均 + 多前景羽化逐层拼接。
"""

import cv2
import numpy as np

from . import config


def fuse_background(curr_frame, prev_frame):
    """
    对整图做加权平均融合（背景区域）。

    输入:
        curr_frame: 当前帧 (BGR)
        prev_frame: 前一帧 (BGR, 已与 curr 尺寸对齐)

    输出:
        fused_bg: 背景融合图像 (与 curr_frame 同尺寸)
    """
    fused_bg = curr_frame.astype(np.float32) * config.FUSION_WEIGHT_CURR + \
               prev_frame.astype(np.float32) * config.FUSION_WEIGHT_PREV
    return fused_bg.astype(np.uint8)


def _make_feather_mask(h, w):
    """生成单通道羽化掩码: 中心=1, 边缘高斯过渡。"""
    mask = np.ones((h, w), dtype=np.float32)
    r = config.FEATHER_RADIUS
    if r > 0 and h > 2 * r and w > 2 * r:
        edge_mask = np.zeros((h, w), dtype=np.float32)
        edge_mask[r:h - r, r:w - r] = 1.0
        ksize = r * 2 + 1
        mask = cv2.GaussianBlur(edge_mask, (ksize, ksize), r)
    return mask


def blend_multi_foregrounds(bg_fused, curr_frame, bboxes, aligned_prev_fgs):
    """
    多个前景区域逐层羽化融合到背景中。

    输入:
        bg_fused:        背景融合图 (整图)
        curr_frame:      当前帧
        bboxes:          [(x,y,w,h), ...] 前景矩形列表
        aligned_prev_fgs: [crop1, crop2, ...] 对齐后的前一帧前景列表

    输出:
        result: 最终融合图像 (uint8)
    """
    result = bg_fused.copy().astype(np.float32)

    for bbox, aligned_prev_fg in zip(bboxes, aligned_prev_fgs):
        x, y, w, h = bbox
        curr_fg = curr_frame[y:y + h, x:x + w].astype(np.float32)

        # 羽化掩码
        mask = _make_feather_mask(h, w)

        # 前景加权融合
        fg_fused = (curr_fg * config.FUSION_WEIGHT_CURR
                    + aligned_prev_fg.astype(np.float32) * config.FUSION_WEIGHT_PREV)

        # 逐层覆盖 (后续前景覆盖前一个的结果)
        mask_3ch = np.stack([mask, mask, mask], axis=-1)
        result[y:y + h, x:x + w] = (result[y:y + h, x:x + w] * (1 - mask_3ch)
                                    + fg_fused * mask_3ch)

    return result.astype(np.uint8)


def blend_multi_foregrounds_v2(bg_fused, prev_frame, bboxes_prev,
                                aligned_curr_fgs, best_locs):
    """
    将 prev 帧的清晰前景覆盖到 curr 帧的匹配位置。

    输入:
        bg_fused:          背景融合图 (curr+prev 加权平均, 整图)
        prev_frame:        前一帧 (前景来源, 较清晰)
        bboxes_prev:       prev 帧上检测到的前景 [(x,y,w,h), ...]
        aligned_curr_fgs:  curr 帧中匹配到的对应区域 [crop, ...]
        best_locs:         在 curr 帧中的匹配位置 [(x,y), ...]

    输出:
        result: 最终融合图像 (uint8)

    融合逻辑:
        fg = prev_clear_foreground * W_CURR  +  curr_matched * W_PREV
        将 fg 以羽化掩码覆盖到 best_loc 位置 (curr 中的位置)
    """
    result = bg_fused.copy().astype(np.float32)

    for bbox, aligned_curr_fg, (px, py) in zip(bboxes_prev,
                                                aligned_curr_fgs,
                                                best_locs):
        x, y, w, h = bbox  # prev 中的 bbox (尺寸)

        # 从 prev 取清晰前景
        prev_fg = prev_frame[y:y + h, x:x + w].astype(np.float32)
        curr_fg = aligned_curr_fg.astype(np.float32)

        # 羽化掩码
        mask = _make_feather_mask(h, w)

        # prev 清晰前景 权重更高 (把清晰的贴过来)
        fg_fused = (prev_fg * config.FUSION_WEIGHT_CURR
                    + curr_fg * config.FUSION_WEIGHT_PREV)

        # 覆盖到 curr 中的匹配位置
        mask_3ch = np.stack([mask, mask, mask], axis=-1)
        result[py:py + h, px:px + w] = (
            result[py:py + h, px:px + w] * (1 - mask_3ch)
            + fg_fused * mask_3ch)

    return result.astype(np.uint8)


# ---- 向后兼容: 单前景版本 ----
def blend_foreground_background(bg_fused, curr_frame, bbox, aligned_prev_fg):
    """向后兼容: 单前景融合 (内部转调多前景版本)。"""
    return blend_multi_foregrounds(bg_fused, curr_frame,
                                   [bbox], [aligned_prev_fg])
