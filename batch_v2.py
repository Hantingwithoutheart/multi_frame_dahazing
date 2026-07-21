"""批量测试 v2 — 逐个参数组合运行, 结果保存为三栏对比图"""
import sys, os
sys.path.insert(0,'backend')
import cv2, numpy as np

OUT = "C:/code/pythonProject/ECE4512/project/data/test_output"

CONFIGS = []
for video_name, video_path, frames in [
    ('glare', "C:/code/pythonProject/ECE4512/project/samples/glare.mp4",
     [100, 180, 250, 330, 400, 480, 550, 620]),
    ('rain2', "C:/code/pythonProject/ECE4512/project/samples/driving in rain2.mp4",
     [120, 200, 280, 350, 420, 500, 570, 620]),
]:
    for gap in [15, 30, 60]:
        for bias in [0.10, 0.09]:
            for canny in [False, True]:
                for auto in [False, True]:
                    CONFIGS.append((video_name, video_path, frames, gap, bias, canny, auto))

print(f"Total configs: {len(CONFIGS)} ({len(CONFIGS)*8} frames)")

from algorithms.fg_params import ForegroundParams
from algorithms.foreground_detector import detect_foreground
from algorithms.alignment import align_foreground_template
from algorithms.fusion import blend_multi_foregrounds

total = len(CONFIGS) * 8
done = 0

for vname, vpath, frames, gap, bias, canny, auto in CONFIGS:
    params = ForegroundParams(
        method='contour', max_foregrounds=10,
        thresh_bias=bias, use_canny_fg=canny,
        search_expand=max(50, gap * 15),
        fuse_background=True, hold_skip=True,
    )
    cap = cv2.VideoCapture(vpath)

    for fidx in frames:
        # 读帧对
        cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ok1, prev = cap.read()
        target = min(fidx + gap, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) - 1)
        cap.set(cv2.CAP_PROP_POS_FRAMES, target)
        ok2, curr = cap.read()

        if not ok1 or not ok2 or prev is None or curr is None:
            continue
        if prev.shape != curr.shape:
            curr = cv2.resize(curr, (prev.shape[1], prev.shape[0]))
        H, W = prev.shape[:2]

        # 检测
        bboxes, _, masks = detect_foreground(prev, params=params)
        bboxes = [b for b in bboxes if b[2] * b[3] < H * W * 0.8]
        if len(bboxes) < 2:
            continue

        # 对齐
        aligned, locs, scores = [], [], []
        for i, b in enumerate(bboxes):
            try:
                afg, loc, sc = align_foreground_template(
                    prev, curr, b, params, saliency_mask=masks[i])
                aligned.append(afg); locs.append(loc); scores.append(sc)
            except:
                pass

        if not aligned:
            continue

        # bg + 融合
        bg = curr.astype(np.float32)*params.fusion_weight_foggy \
             + prev.astype(np.float32)*params.fusion_weight_clear
        fg_mask = np.zeros((H, W), dtype=np.float32)
        for x, y, w, h in bboxes:
            fg_mask[y:y+h, x:x+w] = 1.0
        fg_mask = cv2.GaussianBlur(fg_mask, (21, 21), 10)
        fg_3ch = np.stack([fg_mask]*3, axis=-1)
        bg = (bg*(1-fg_3ch) + curr.astype(np.float32)*fg_3ch).astype(np.uint8)

        result = blend_multi_foregrounds(bg, prev, bboxes, aligned, locs, params=params)

        # 三栏缩略图
        TH = 360; S = TH / H; SW = int(W * S)
        pv = prev.copy()
        for i, (x, y, w, h) in enumerate(bboxes):
            c = [(0,0,255),(0,255,0),(255,0,0),(0,255,255)][i%4]
            cv2.rectangle(pv, (x,y), (x+w,y+h), c, 2)
            cv2.putText(pv, f"FG{i+1}", (x,y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.35, c, 1)
        pv_s = cv2.resize(pv, (SW, TH))

        cm = curr.copy()
        for i, (b, loc) in enumerate(zip(bboxes, locs)):
            x,y,w,h = b; px,py = loc
            cv2.rectangle(cm, (px,py), (px+w,py+h), (0,255,0), 2)
            cv2.putText(cm, f"s={scores[i]:.2f}", (px,py-3),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0,255,0), 1)
        cm_s = cv2.resize(cm, (SW, TH))

        rs_s = cv2.resize(result, (SW, TH))

        can = 'canny' if canny else 'nocanny'
        at = 'auto' if auto else 'm'
        tag = f"{vname}_g{gap}_b{int(bias*100)}_{can}_{at}_f{fidx:04d}"
        info = f"gap={gap} bias={bias:.2f} {can} {at} FGs={len(bboxes)} avg={np.mean(scores):.3f}"
        title = np.full((22, SW*3, 3), 40, dtype=np.uint8)
        cv2.putText(title, info, (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)

        panel = np.vstack([title, np.hstack([pv_s, cm_s, rs_s])])
        d = f"{OUT}/{vname}"
        os.makedirs(d, exist_ok=True)
        cv2.imwrite(f"{d}/{tag}.png", panel, [cv2.IMWRITE_PNG_COMPRESSION, 5])
        done += 1

    cap.release()
    if done % 20 == 0:
        print(f"  {done}/{total} completed")

print(f"\nDone: {done} images saved to {OUT}/")
