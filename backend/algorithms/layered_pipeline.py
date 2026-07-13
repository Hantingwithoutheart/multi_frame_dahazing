"""
Phase 3: 前景分层融合编排器
===========================
将 prev 帧检测到的清晰前景，模板匹配到 curr 帧对应位置，
羽化融合后覆盖回 curr，保护运动目标不重影。
"""

import cv2

from .fg_params import ForegroundParams
from .foreground_detector import detect_foreground
from .alignment import align_foreground_template
import cv2
import numpy as np
from .fusion import blend_multi_foregrounds


def layered_enhance(prev_frame, curr_frame, params=None):
    """
    输入: prev_frame (较清晰), curr_frame (当前有雾)
    输出: fused (前景对齐融合后的 BGR 帧)

    若未检测到前景，降级为返回 curr_frame 原图。
    """
    if params is None:
        params = ForegroundParams()

    prev_for_fd = curr_frame if params.method == 'framediff' else None

    # 1. 在 prev (清晰帧) 上检测前景 (含 saliency masks)
    bboxes, fg_crops, saliency_masks = detect_foreground(
        prev_frame, params=params, prev_frame=prev_for_fd)

    # 过滤巨型前景 (>80% 画幅 = 检测伪影)
    img_area = prev_frame.shape[0] * prev_frame.shape[1]
    valid = [(b, c, m) for b, c, m in zip(bboxes, fg_crops, saliency_masks)
             if b[2] * b[3] < img_area * 0.8]
    if not valid:
        print("[Phase3] No foreground (all filtered), returning curr as-is.")
        return curr_frame
    bboxes, fg_crops, saliency_masks = zip(*valid)
    bboxes, fg_crops, saliency_masks = list(bboxes), list(fg_crops), list(saliency_masks)

    # 2. 背景: 扣掉前景后的加权融合
    if params.fuse_background:
        bg = curr_frame.astype(np.float32) * params.fusion_weight_foggy \
             + prev_frame.astype(np.float32) * params.fusion_weight_clear
        fg_mask = np.zeros(curr_frame.shape[:2], dtype=np.float32)
        for x, y, w, h in bboxes:
            fg_mask[y:y+h, x:x+w] = 1.0
        fg_mask = cv2.GaussianBlur(fg_mask, (21, 21), 10)
        fg_mask_3ch = np.stack([fg_mask, fg_mask, fg_mask], axis=-1)
        bg = bg * (1 - fg_mask_3ch) + curr_frame.astype(np.float32) * fg_mask_3ch
        bg = bg.astype(np.uint8)
    else:
        bg = curr_frame

    # 3. 逐前景: prev → curr 模板匹配, 低分跳过, 收集诊断信息
    aligned = []
    best_locs = []
    valid_bboxes = []
    valid_masks = []
    fg_info = []  # 每条: (bbox_on_prev, best_loc, score, status, displacement)
    for i, bbox in enumerate(bboxes):
        print(f"  Phase3 align FG#{i+1} ...")
        aligned_fg, best_loc, score = align_foreground_template(
            prev_frame, curr_frame, bbox, params,
            saliency_mask=saliency_masks[i])
        dx, dy = best_loc[0] - bbox[0], best_loc[1] - bbox[1]
        if score < 0.4:
            if params.hold_skip:
                x, y, w, h = bbox
                aligned.append(curr_frame[y:y+h, x:x+w])
                best_locs.append((x, y))
                valid_bboxes.append(bbox)
                valid_masks.append(saliency_masks[i])
                fg_info.append((bbox, (x, y), score, 'HOLD', (0, 0)))
                print(f"  Phase3 HOLD FG#{i+1}: score={score:.3f}<0.4")
            else:
                fg_info.append((bbox, best_loc, score, 'SKIP', (dx, dy)))
                print(f"  Phase3 SKIP FG#{i+1}: score={score:.3f}<0.4")
            continue
        aligned.append(aligned_fg)
        best_locs.append(best_loc)
        valid_bboxes.append(bbox)
        valid_masks.append(saliency_masks[i])
        fg_info.append((bbox, best_loc, score, 'OK' if score >= 0.5 else 'WEAK', (dx, dy)))

    if not valid_bboxes:
        print("[Phase3] All FGs skipped (low score), returning bg.")
        if params.show_log:
            bg = _draw_overlay(bg, fg_info, params)
        return bg

    # 4. 羽化覆盖 (仅高分前景)
    result = blend_multi_foregrounds(bg, prev_frame, valid_bboxes,
                                      aligned, best_locs,
                                      valid_masks, params)

    if params.show_log:
        result = _draw_overlay(result, fg_info, params)

    return result


def _draw_overlay(img, fg_info, params):
    """在图像上叠加前景框 + 参数信息。"""
    out = img.copy()
    H, W = out.shape[:2]
    scene = getattr(params, '_scene', '')
    n_ok = sum(1 for _, _, _, s, _ in fg_info if s == 'OK')
    n_held = sum(1 for _, _, _, s, _ in fg_info if s == 'HOLD')
    n_skip = sum(1 for _, _, _, s, _ in fg_info if s == 'SKIP')

    # ── 左上: 参数信息 ──
    lines = [
        f"SCENE:{scene} gap:{getattr(params,'_gap','?')} bias:{params.thresh_bias:.2f} fw:{params.fusion_weight_clear:.1f}/{params.fusion_weight_foggy:.1f}",
        f"se:{params.search_expand}px  FGs:{len(fg_info)}  OK:{n_ok} HOLD:{n_held} SKIP:{n_skip}",
    ]
    for li, txt in enumerate(lines):
        cv2.putText(out, txt, (8, 42 + li * 22), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (255, 255, 255), 1, cv2.LINE_AA)

    # ── 前景框 + 标签 ──
    for i, (bbox, loc, sc, status, (dx, dy)) in enumerate(fg_info):
        x, y, w, h = bbox
        px, py = loc
        if status == 'OK':
            color = (0, 255, 0)      # 绿色 = 融合成功
        elif status == 'WEAK' or status == 'HOLD':
            color = (0, 255, 255)    # 黄色 = 弱匹配/保留
        else:
            color = (0, 0, 255)      # 红色 = 跳过

        thickness = 2 if status in ('OK', 'WEAK') else 1
        # 匹配位置 (绿色实线)
        if status in ('OK', 'WEAK', 'HOLD'):
            cv2.rectangle(out, (px, py), (px + w, py + h), color, thickness)
            label = f"FG{i+1} ({dx:+d},{dy:+d}) {sc:.2f}"
        else:
            label = f"FG{i+1} SKIP {sc:.2f}"
        # 原位置 (虚线 = 彩色细线)
        cv2.rectangle(out, (x, y), (x + w, y + h), color, 1)
        cv2.putText(out, label, (px, py - 5), cv2.FONT_HERSHEY_SIMPLEX,
                    0.35, color, 1, cv2.LINE_AA)

    return out
