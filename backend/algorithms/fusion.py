"""
前后景分层融合
==============
背景加权平均 + 前景 saliency mask 羽化覆盖。
"""

import cv2
import numpy as np

from .fg_params import ForegroundParams


def fuse_background(curr_frame, prev_frame, params=None):
    """整图加权平均。"""
    if params is None:
        params = ForegroundParams()
    fused = (curr_frame.astype(np.float32) * params.fusion_weight_foggy
             + prev_frame.astype(np.float32) * params.fusion_weight_clear)
    return fused.astype(np.uint8)


def blend_multi_foregrounds(bg_fused, prev_frame, bboxes_prev,
                             aligned_curr_fgs, best_locs,
                             saliency_masks=None, params=None):
    """
    将 prev 帧清晰前景逐层覆盖到 bg 对应位置。

    若有 saliency_masks: 只融合物体像素 (mask>0 的像素)
    若无: 矩形羽化融合 (兼容旧行为)

    输入:
        bg_fused:         背景融合图 (整图 uint8)
        prev_frame:       前景来源帧
        bboxes_prev:      [(x,y,w,h), ...]
        aligned_curr_fgs: [crop, ...]
        best_locs:        [(x,y), ...]
        saliency_masks:   [mask, ...]  float32 [0,1], 可选
        params:           ForegroundParams
    """
    if params is None:
        params = ForegroundParams()

    result = bg_fused.copy().astype(np.float32)
    has_masks = saliency_masks is not None and len(saliency_masks) == len(bboxes_prev)

    for i, (bbox, aligned_curr_fg, (px, py)) in enumerate(
            zip(bboxes_prev, aligned_curr_fgs, best_locs)):
        x, y, w, h = bbox
        prev_fg = prev_frame[y:y+h, x:x+w].astype(np.float32)
        curr_fg = aligned_curr_fg.astype(np.float32)

        # 尺寸对齐 (防止 1px 偏差)
        if curr_fg.shape[:2] != (h, w):
            curr_fg = cv2.resize(curr_fg, (w, h))
        if prev_fg.shape[:2] != (h, w):
            prev_fg = cv2.resize(prev_fg, (w, h))

        # 前景融合
        fg_fused = (prev_fg * params.fusion_weight_clear
                    + curr_fg * params.fusion_weight_foggy)

        # alpha mask
        if has_masks:
            alpha = saliency_masks[i]
            if alpha.shape[:2] != (h, w):
                alpha = cv2.resize(alpha, (w, h))
        else:
            # fallback: 矩形羽化掩码
            alpha = np.ones((h, w), dtype=np.float32)
            r = params.feather_radius
            if r > 0 and h > 2*r and w > 2*r:
                edge = np.zeros((h, w), dtype=np.float32)
                edge[r:h-r, r:w-r] = 1.0
                alpha = cv2.GaussianBlur(edge, (r*2+1, r*2+1), r)

        alpha_3ch = np.stack([alpha, alpha, alpha], axis=-1)
        # 尺寸对齐 (防止浮点舍入差 1px)
        rh, rw = result[py:py+h, px:px+w].shape[:2]
        if alpha_3ch.shape[:2] != (rh, rw):
            alpha_3ch = cv2.resize(alpha_3ch, (rw, rh))
        if fg_fused.shape[:2] != (rh, rw):
            fg_fused = cv2.resize(fg_fused, (rw, rh))
        result[py:py+h, px:px+w] = (
            result[py:py+h, px:px+w] * (1 - alpha_3ch)
            + fg_fused * alpha_3ch)

    return result.astype(np.uint8)
