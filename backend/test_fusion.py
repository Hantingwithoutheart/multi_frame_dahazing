"""
双帧融合诊断脚本
================
从视频中取两帧 (index, index+gap), 运行 Phase 3 前景检测+对齐+融合,
生成 4 张诊断图到项目根目录 data/ 下。

用法:
    python backend/test_fusion.py <视频路径> <帧索引> [--gap 20] [--fg-max 6] [--bias 0.10]

示例:
    python backend/test_fusion.py "samples/driving in rain2.mp4" 100
    python backend/test_fusion.py "samples/driving in rain2.mp4" 200 --gap 15 --fg-max 10
    python ./fog_drive_enhancer/backend/test_fusion.py "samples/driving in rain2.mp4" 200 --gap 15 --fg-max 10
"""

import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from algorithms.fg_params import ForegroundParams
from algorithms.foreground_detector import detect_foreground
from algorithms.alignment import align_foreground_template
from algorithms.fusion import blend_multi_foregrounds
from algorithms.scene_analyzer import SceneAnalyzer
from algorithms.auto_params import apply_scene_preset

# ── 常量 ────────────────────────────────────────────

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "data"
BBOX_COLORS = [(0, 0, 255), (0, 255, 0), (255, 0, 0),
               (0, 255, 255), (255, 0, 255), (255, 255, 0),
               (128, 0, 255), (255, 128, 0)]


# ── 工具 ────────────────────────────────────────────

def _resize_to_height(img, h):
    s = h / img.shape[0]
    return cv2.resize(img, (int(img.shape[1] * s), h))


def _read_frame_pair(video_path, idx, gap):
    """读取视频中 idx 和 idx+gap 两帧。"""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open: {video_path}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    def _read(target):
        cap.set(cv2.CAP_PROP_POS_FRAMES, target)
        ok, frame = cap.read()
        if not ok:
            cap.release()
            raise RuntimeError(f"Failed to read frame {target} (total={total})")
        return frame

    prev = _read(idx)
    curr = _read(idx + gap)
    cap.release()
    return prev, curr


# ── 主流程 ──────────────────────────────────────────

def run(video_path, frame_idx, gap, fg_params):
    """运行诊断并保存结果图。"""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. 读取帧对
    print(f"Reading frames [{frame_idx}, {frame_idx + gap}] from {video_path} ...")
    prev, curr = _read_frame_pair(video_path, frame_idx, gap)
    if prev.shape != curr.shape:
        curr = cv2.resize(curr, (prev.shape[1], prev.shape[0]))
    H, W = prev.shape[:2]
    print(f"  Resolution: {W}x{H}")

    # 场景自适应 (原始分数判定)
    if getattr(fg_params, '_auto', False):
        analyzer = SceneAnalyzer()
        raw = analyzer.analyze_raw(prev, prev_frame=curr)
        # 用原始分数直接判定场景
        scene = analyzer._classify(raw['glare_raw'], raw['fog_raw'], raw['rain_raw'])
        info = {'scene': scene, **raw}
        fg_params, _ = apply_scene_preset(fg_params, info, gap)
        print(f"  [AUTO] scene={scene}  "
              f"raw: glare={raw['glare_raw']:.2f} fog={raw['fog_raw']:.2f} rain={raw['rain_raw']:.2f}")

    # 2. 参数 (search_expand 自动缩放 if 未手动指定)
    if fg_params.search_expand == 50:
        fg_params.search_expand = max(50, gap * 15)
    params = fg_params
    print(f"  method={params.method}  max_fg={params.max_foregrounds}  "
          f"bias={params.thresh_bias}  se={params.search_expand}px  "
          f"edge_w={params.edge_match_weight}")

    # 3. 前景检测
    print("\n[Step 1] Detecting foregrounds on PREV ...")
    bboxes, fg_crops, sal_masks = detect_foreground(prev, params=params)
    # 过滤巨型前景 (>80% 画幅)
    img_area = H * W
    bboxes = [b for b in bboxes if b[2] * b[3] < img_area * 0.8]
    print(f"  Found {len(bboxes)} foreground(s) (after size filter).")

    if not bboxes:
        print("[ABORT] No foregrounds detected.")
        return

    # 4. 对齐
    print("\n[Step 2] Aligning foregrounds to CURR ...")
    aligned_fgs, best_locs = [], []
    scores, displacements = [], []

    for i, bbox in enumerate(bboxes):
        afg, loc, sc = align_foreground_template(prev, curr, bbox, params,
                                                   saliency_mask=sal_masks[i])
        aligned_fgs.append(afg)
        best_locs.append(loc)
        scores.append(sc)
        displacements.append((loc[0] - bbox[0], loc[1] - bbox[1]))

    # 5. 融合 (过滤低分前景, --hold-skip 时保留原位)
    print("\n[Step 3] Fusing ...")
    if fg_params.fuse_background:
        bg = curr.astype(np.float32) * fg_params.fusion_weight_foggy \
             + prev.astype(np.float32) * fg_params.fusion_weight_clear
        fg_mask = np.zeros((H, W), dtype=np.float32)
        for x, y, w, h in bboxes:
            fg_mask[y:y+h, x:x+w] = 1.0
        fg_mask = cv2.GaussianBlur(fg_mask, (21, 21), 10)
        fg_mask_3ch = np.stack([fg_mask]*3, axis=-1)
        bg = bg * (1 - fg_mask_3ch) + curr.astype(np.float32) * fg_mask_3ch
        bg = bg.astype(np.uint8)
        print(f"  Background: fused (FG regions excluded)")
    else:
        bg = curr
        print(f"  Background: curr only")
    valid_b, valid_a, valid_l = [], [], []
    n_held = 0
    for i, sc in enumerate(scores):
        if sc >= 0.4:
            valid_b.append(bboxes[i])
            valid_a.append(aligned_fgs[i])
            valid_l.append(best_locs[i])
        elif fg_params.hold_skip:
            x, y, w, h = bboxes[i]
            valid_b.append(bboxes[i])
            valid_a.append(curr[y:y+h, x:x+w])
            valid_l.append((x, y))
            n_held += 1
    n_fused = len(valid_b)
    held_msg = f" (held={n_held})" if n_held > 0 else ""
    print(f"  Fusing {n_fused}/{len(bboxes)} foregrounds (skipped {len(bboxes) - n_fused}){held_msg}")
    bg = curr
    result = blend_multi_foregrounds(bg, prev, valid_b, valid_a, valid_l,
                                      params=params) if valid_b else bg

    # ── 6. 生成输出图 ──
    print("\n[Step 4] Generating output images ...")
    TH = 600
    SW = int(W * TH / H)

    # 6a. FGs_of_Prev (虚线=跳过, 实线=融合)
    prev_mk = prev.copy()
    for i, (x, y, w, h) in enumerate(bboxes):
        c = BBOX_COLORS[i % len(BBOX_COLORS)]
        thickness = 2 if scores[i] >= 0.4 else 1
        cv2.rectangle(prev_mk, (x, y), (x + w, y + h), c, thickness)
        label = f"FG{i + 1}" if scores[i] >= 0.4 else f"FG{i + 1} SKIP"
        cv2.putText(prev_mk, label, (x, y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 1)
    p1 = OUTPUT_DIR / "FGs_of_Prev.png"
    cv2.imwrite(str(p1), _resize_to_height(prev_mk, TH))
    print(f"  [{p1}]")

    # 6b. aligning_targets (搜索范围=虚线框, bbox=细线, 匹配位置=粗线)
    curr_mk = curr.copy()
    se = params.search_expand
    for i, (bbox, (px, py)) in enumerate(zip(bboxes, best_locs)):
        x, y, w, h = bbox
        c = BBOX_COLORS[i % len(BBOX_COLORS)]
        t = 2 if scores[i] >= 0.4 else 1
        cv2.rectangle(curr_mk, (x, y), (x + w, y + h), c, t)               # bbox 原位置
        cv2.rectangle(curr_mk, (px, py), (px + w, py + h), c, t)            # 匹配位置
        # 搜索范围虚线框
        sx1 = max(0, x - se); sy1 = max(0, y - se)
        sx2 = min(W, x + w + se); sy2 = min(H, y + h + se)
        cv2.rectangle(curr_mk, (sx1, sy1), (sx2, sy2), (180, 180, 180), 1)
        dx, dy = displacements[i]
        s = f"FG{i+1} ({dx:+d},{dy:+d}) sc={scores[i]:.2f}"
        cv2.putText(curr_mk, s, (sx1, sy1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.3, c, 1)
    # 图例
    cv2.putText(curr_mk, f"search=+/-{se}px  fused={n_fused}/{len(bboxes)}",
                (10, H-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
    p2 = OUTPUT_DIR / "aligning_targets.png"
    cv2.imwrite(str(p2), _resize_to_height(curr_mk, TH))
    print(f"  [{p2}]")

    # 6c. fusion_result
    p3 = OUTPUT_DIR / "fusion_result.png"
    cv2.imwrite(str(p3), _resize_to_height(result, TH))
    print(f"  [{p3}]")

    # 6d. diff图
    diff = cv2.absdiff(result, curr) * 4
    p4 = OUTPUT_DIR / "fusion_diff.png"
    cv2.imwrite(str(p4), _resize_to_height(diff, TH))
    print(f"  [{p4}]")

    # ── 7. 打印对齐数据 ──
    print("\n" + "=" * 100)
    print(f"Alignment Report  |  video: {Path(video_path).name}  "
          f"frames: {frame_idx} -> {frame_idx + gap}  gap={gap}")
    print("=" * 100)
    print(f"{'FG':>4s}  {'bbox_prev':>28s}  {'match_curr':>28s}  "
          f"{'displ':>10s}  {'score':>6s}  {'verdict':>8s}")
    print("-" * 100)
    for i, (bbox, loc, sc, (dx, dy)) in enumerate(
            zip(bboxes, best_locs, scores, displacements)):
        x, y, w, h = bbox
        px, py = loc
        v = "SKIP" if sc < 0.4 else ("WEAK" if sc < 0.5 else "OK")
        print(f"FG{i + 1:>3d}  ({x:4d},{y:4d},{w:4d}x{h:4d})  "
              f"({px:4d},{py:4d},{w:4d}x{h:4d})  ({dx:+4d},{dy:+4d})  "
              f"{sc:.3f}  {v:>8s}")
    print("-" * 100)

    n_ok = sum(1 for s in scores if s >= 0.5)
    n_weak = sum(1 for s in scores if 0.4 <= s < 0.5)
    n_skip = sum(1 for s in scores if s < 0.4)
    print(f"OK={n_ok}  WEAK={n_weak}  SKIP={n_skip}  "
          f"avg_score={np.mean(scores):.3f}  "
          f"max_disp={max(max(abs(dx),abs(dy)) for (dx,dy) in displacements):.0f}px")

    print(f"\nOutput -> {OUTPUT_DIR}/")


# ── 入口 ────────────────────────────────────────────

def main():
    _d = ForegroundParams()  # 从 fg_params.py 读取所有默认值

    parser = argparse.ArgumentParser(
        description="双帧融合诊断 — 从视频取两帧, 检测+对齐+融合并生成诊断图")
    parser.add_argument("video", help="输入视频路径")
    parser.add_argument("index", type=int, help="prev 帧索引")
    parser.add_argument("--gap", type=int, default=20,
                        help="帧间隔 (默认 20)")
    # ── 前景检测 ──
    parser.add_argument("--fg-method", default=_d.method,
                        choices=["contour","laplacian","saliency","framediff"])
    parser.add_argument("--fg-max", type=int, default=_d.max_foregrounds)
    parser.add_argument("--bias", type=float, default=_d.thresh_bias)
    parser.add_argument("--gradient-weight", type=float, default=_d.gradient_weight)
    parser.add_argument("--min-area", type=int, default=_d.min_area)
    parser.add_argument("--no-clahe", action="store_true")
    parser.add_argument("--no-gradient", action="store_true")
    parser.add_argument("--adaptive", action="store_true",
                        help="使用自适应阈值 (glare/不均匀光照场景)")
    parser.add_argument("--canny", action="store_true",
                        help="使用 Canny 边缘前景 (车道线/细长物体)")
    parser.add_argument("--hold-skip", action="store_true",
                        help="低分前景保留原位 (不移动)")
    parser.add_argument("--fuse-bg", action="store_true",
                        help="扣掉前景的背景融合")
    parser.add_argument("--auto", action="store_true",
                        help="场景自适应参数")
    # ── 对齐 ──
    parser.add_argument("--search-expand", type=int, default=_d.search_expand,
                        help="搜索范围 (默认50=自动: max(50,gap*15))")
    parser.add_argument("--edge-weight", type=float, default=_d.edge_match_weight)
    # ── 融合 ──
    parser.add_argument("--fw-clear", type=float, default=_d.fusion_weight_clear)
    parser.add_argument("--fw-foggy", type=float, default=_d.fusion_weight_foggy)
    parser.add_argument("--feather", type=int, default=_d.feather_radius)
    args = parser.parse_args()

    fg_params = ForegroundParams(
        method=args.fg_method,
        max_foregrounds=args.fg_max,
        thresh_bias=args.bias,
        gradient_weight=args.gradient_weight,
        min_area=args.min_area,
        use_clahe=not args.no_clahe,
        use_gradient=not args.no_gradient,
        search_expand=args.search_expand,
        edge_match_weight=args.edge_weight,
        fusion_weight_clear=args.fw_clear,
        fusion_weight_foggy=args.fw_foggy,
        feather_radius=args.feather,
        use_adaptive_thresh=args.adaptive,
        use_canny_fg=args.canny,
        hold_skip=args.hold_skip,
        fuse_background=args.fuse_bg,
    )
    if args.auto:
        fg_params._auto = True
    run(args.video, args.index, args.gap, fg_params)


if __name__ == "__main__":
    main()
