"""
模板匹配像素级对齐
==================
像素匹配 + 边缘匹配加权融合，抵抗雾的非均匀干扰。

原理:
  雾模型: P_curr = P_prev * t(x) + A*(1-t(x))
  由于 ∂t/∂x ≈ 0 (雾缓变), 边缘梯度方向不变:
  Gx_curr ≈ t(x) * Gx_prev
  Canny 非极大值抑制 → 边缘位置完全一致
"""

import cv2
import numpy as np

from .fg_params import ForegroundParams


def _match_one(search_region, template):
    """单次 TM_CCOEFF_NORMED 匹配, 返回 (score, loc, result_matrix)。"""
    result = cv2.matchTemplate(search_region, template, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(result)
    return max_val, max_loc, result


def _canny(gray):
    """Canny 边缘提取, 自适应阈值。"""
    median = np.median(gray)
    low = int(max(0, 0.66 * median))
    high = int(min(255, 1.33 * median))
    return cv2.Canny(gray, low, high)


def align_foreground_template(template_frame, target_frame, bbox, params=None,
                               saliency_mask=None):
    """
    以 template_frame 的 bbox 区域为模板，在 target_frame 中匹配最佳位置。
    像素匹配 + 边缘匹配加权融合。

    输入:
        template_frame: 模板帧 (前景来源, 较清晰)
        target_frame:   目标帧 (搜索范围)
        bbox:           前景矩形 (x, y, w, h)
        params:         ForegroundParams
        saliency_mask:  可选, 同尺寸显著度图 [0,1]. 低显著度像素被中性化

    输出:
        aligned_fg: 对齐后的 target 帧前景
        best_loc:   最佳匹配左上角坐标
    """
    if params is None:
        params = ForegroundParams()

    x, y, w, h = bbox
    template = template_frame[y:y + h, x:x + w]

    # ── saliency mask: 背景像素中性化 ──
    if saliency_mask is not None and saliency_mask.shape[:2] == (h, w):
        bg = saliency_mask < 0.15
        if bg.any() and not bg.all():
            template = template.copy()
            template[bg] = template[bg].mean()

    # ── 搜索范围 ──
    sx1 = max(0, x - params.search_expand)
    sy1 = max(0, y - params.search_expand)
    sx2 = min(target_frame.shape[1], x + w + params.search_expand)
    sy2 = min(target_frame.shape[0], y + h + params.search_expand)
    search = target_frame[sy1:sy2, sx1:sx2]

    if search.shape[0] < h or search.shape[1] < w:
        aligned = target_frame[y:y + h, x:x + w].copy()
        return aligned, (x, y), 0.0

    # ── 通道 1: 像素匹配 (含多尺度) ──
    score_p, loc_p, res_p = _match_one(search, template)

    # 多尺度: 原尺度分数 <0.4 时, 尝试 0.6x 和 1.4x
    if score_p < 0.4:
        best_ms_score, best_ms_loc = score_p, loc_p
        for scale in [0.6, 1.4]:
            sw, sh = int(w * scale), int(h * scale)
            if sw < 15 or sh < 15 or sw > search.shape[1] or sh > search.shape[0]:
                continue
            tpl_s = cv2.resize(template, (sw, sh))
            sr_s = cv2.resize(search, (int(search.shape[1] * scale), int(search.shape[0] * scale)))
            sc_s, loc_s, _ = _match_one(sr_s, tpl_s)
            # 映射回原坐标
            lx = int(loc_s[0] / scale)
            ly = int(loc_s[1] / scale)
            # 裁剪 aligned 并在原尺寸搜索窗中验证分数
            if (ly + h <= search.shape[0] and lx + w <= search.shape[1]):
                check = _match_one(search[ly:ly+h, lx:lx+w], template)[0]
            else:
                check = sc_s  # 边界情况, 用缩放分数代替
            if check > best_ms_score:
                best_ms_score = check
                best_ms_loc = (lx, ly)
            print(f"[ALIGN] scale={scale:.1f}x  tpl={sw}x{sh}  "
                  f"scaled_score={sc_s:.3f}  mapped_check={check:.3f}@{lx},{ly}")
        if best_ms_score > score_p:
            print(f"[ALIGN] multi-scale improved: {score_p:.3f} -> {best_ms_score:.3f}")
            score_p, loc_p = best_ms_score, best_ms_loc

    # ── 通道 2: 边缘匹配 ──
    w_edge = params.edge_match_weight
    if w_edge > 0 and min(w, h) > 30:
        t_gray = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
        s_gray = cv2.cvtColor(search, cv2.COLOR_BGR2GRAY)
        t_edge = _canny(t_gray)
        s_edge = _canny(s_gray)

        score_e, loc_e, res_e = _match_one(s_edge, t_edge)

        # 检查边缘图是否太稀疏 (全是黑的就没有匹配意义)
        if t_edge.sum() > 100 and s_edge.sum() > 100:
            # 归一化到 [0, 1] 再加权
            res_p_n = (res_p - res_p.min()) / (res_p.max() - res_p.min() + 1e-8)
            res_e_n = (res_e - res_e.min()) / (res_e.max() - res_e.min() + 1e-8)
            combined = (1 - w_edge) * res_p_n + w_edge * res_e_n

            _, max_val, _, max_loc = cv2.minMaxLoc(combined)
            best_loc = (sx1 + max_loc[0], sy1 + max_loc[1])
            print(f"[ALIGN] pixel={score_p:.3f}@{loc_p}  "
                  f"edge={score_e:.3f}@{loc_e}  "
                  f"combined={max_val:.3f}@{max_loc}")
        else:
            max_val, best_loc = score_p, (sx1 + loc_p[0], sy1 + loc_p[1])
            print(f"[ALIGN] edge map too sparse, pixel-only: "
                  f"score={score_p:.3f}@{loc_p}")
    else:
        max_val = score_p
        best_loc = (sx1 + loc_p[0], sy1 + loc_p[1])
        print(f"[ALIGN] pixel-only: score={score_p:.3f}@{loc_p}")

    # ── 裁剪 + 置信度 (用原始像素相关系数, 不用归一化分数) ──
    aligned = target_frame[best_loc[1]:best_loc[1] + h,
                           best_loc[0]:best_loc[0] + w].copy()

    # score_p 是 TM_CCOEFF_NORMED 原始相关系数, [-1,1]
    # <0.4 表示匹配几乎随机, 应该跳过
    if score_p < 0.4:
        print(f"[ALIGN] SKIP: score={score_p:.3f}<0.4, not fusing.")
    elif score_p < 0.5:
        print(f"[ALIGN] WEAK: score={score_p:.3f}, fusing with caution.")

    return aligned, best_loc, score_p
