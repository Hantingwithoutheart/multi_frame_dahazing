"""Phase 消融测试: fog.mp4, 5帧, 4个Phase单独作用"""
import sys; sys.path.insert(0, 'backend')
import cv2, numpy as np, os
from algorithms import TemporalFogEstimator, dehaze, enhance_frame
from algorithms.fg_params import ForegroundParams
from algorithms.foreground_detector import detect_foreground
from algorithms.alignment import align_foreground_template
from algorithms.fusion import blend_multi_foregrounds

VIDEO = "C:/code/pythonProject/ECE4512/project/samples/fog.mp4"
OUT = "C:/code/pythonProject/ECE4512/project/data/test_output"
FRAMES = [50, 150, 250, 350, 450]
GAP = 30

cap = cv2.VideoCapture(VIDEO)
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
fps = cap.get(cv2.CAP_PROP_FPS)
print(f"fog.mp4: {total} frames, {fps:.0f}fps")

# 初始化 Phase 1 (需要连续帧)
fog_est = TemporalFogEstimator(window_size=15, percentile=10.0)

for fidx in FRAMES:
    # 读当前帧 + gap前的帧
    cap.set(cv2.CAP_PROP_POS_FRAMES, fidx); _, curr = cap.read()
    prev_idx = max(0, fidx - GAP)
    cap.set(cv2.CAP_PROP_POS_FRAMES, prev_idx); _, prev = cap.read()
    # 上一个原始帧 (Phase 4需要)
    cap.set(cv2.CAP_PROP_POS_FRAMES, fidx - 1); _, prev_raw = cap.read()
    if prev_raw is None: prev_raw = curr

    if curr is None or prev is None: continue

    # ===== Phase 1: 时域雾层 =====
    # 预热: 从帧0跑到当前帧
    fog_est.reset()
    for warm_idx in range(max(0, fidx - 30), fidx + 1):
        cap.set(cv2.CAP_PROP_POS_FRAMES, warm_idx)
        _, wf = cap.read()
        if wf is not None:
            p1_out = fog_est.update(wf)
    if p1_out is None or not fog_est.is_ready():
        p1_out = curr

    # ===== Phase 2: DCP =====
    p2_out = dehaze(curr, omega=0.95, use_fast=True)

    # ===== Phase 3: 前景融合 =====
    if prev.shape != curr.shape:
        prev = cv2.resize(prev, (curr.shape[1], curr.shape[0]))
    H, W = curr.shape[:2]
    params = ForegroundParams(method='contour', max_foregrounds=10, thresh_bias=0.10,
                               search_expand=max(50, GAP * 15))
    bboxes, _, masks = detect_foreground(prev, params=params)
    bboxes = [b for b in bboxes if b[2] * b[3] < H * W * 0.8]
    if bboxes:
        aligned, locs = [], []
        for i, b in enumerate(bboxes):
            afg, loc, sc = align_foreground_template(prev, curr, b, params,
                                                      saliency_mask=masks[i] if i < len(masks) else None)
            if sc >= 0.4:
                aligned.append(afg); locs.append(loc)
        if aligned:
            bg_vals = [b for b, a in zip(bboxes, aligned)]
            bg_locs = [l for l, a in zip(locs, aligned) if True]
            # 简化: 直接用curr做bg
            p3_out = blend_multi_foregrounds(curr, prev, bg_vals[:len(aligned)],
                                              aligned, locs, params=params)
        else:
            p3_out = curr
    else:
        p3_out = curr

    # ===== Phase 4: 增强 =====
    p4_out = enhance_frame(
        current_frame=curr, previous_frame=prev_raw,
        temporal_frame=p1_out, dcp_frame=p2_out,
        clahe_clip=2.0, sharpen_sigma=1.0, sharpen_strength=0.8,
        do_clahe=True, do_sharpen=True, do_gamma=True,
    )

    # ===== 拼接: 2x2 grid =====
    TH = 320; S = TH / H; SW = int(W * S)

    def label(img, title, params_str):
        r = cv2.resize(img, (SW, TH))
        cv2.rectangle(r, (0, 0), (SW, 30), (0, 0, 0), -1)
        cv2.putText(r, title, (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
        cv2.putText(r, params_str, (SW - 200, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
        return r

    p1_l = label(p1_out, "Phase 1: Temporal Fog Layer", "window=15 decay=0.90")
    p2_l = label(p2_out, "Phase 2: DCP Dehazing", "omega=0.95 fast=True")
    p3_l = label(p3_out, "Phase 3: Foreground Fusion", f"gap={GAP} FGs={len(bboxes)}")
    p4_l = label(p4_out, "Phase 4: Enhancement", "CLAHE=2.0 sharpen=0.8")

    row1 = np.hstack([p1_l, p2_l])
    row2 = np.hstack([p3_l, p4_l])

    # 加原始图在最左边
    orig = label(curr, f"ORIGINAL frame {fidx}", f"{W}x{H}")
    orig_r = cv2.resize(orig, (SW//2, TH))
    # 标题行
    title = np.full((28, SW*2, 3), 30, dtype=np.uint8)
    cv2.putText(title, f"Phase Ablation — fog.mp4 Frame {fidx}",
                (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 1)
    result = np.vstack([title, row1, row2])

    path = f"{OUT}/ablation_fog_f{fidx:04d}.png"
    cv2.imwrite(path, result)
    print(f"  Saved: {path}")

cap.release()
print("Done")
