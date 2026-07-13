"""深度诊断: 逐个前景可视化模板+匹配结果"""
import sys; sys.path.insert(0, 'backend')
import cv2, numpy as np, os
from algorithms.fg_params import ForegroundParams
from algorithms.foreground_detector import detect_foreground
from algorithms.alignment import align_foreground_template

OUT = "samples/frame_tests/deep_diag"
os.makedirs(OUT, exist_ok=True)

PAIRS = [
    ("samples/frame_tests/frame_0000_prev.png","samples/frame_tests/frame_0020_curr.png","f0"),
    ("samples/frame_tests/frame_0100_prev.png","samples/frame_tests/frame_0120_curr.png","f100"),
    ("samples/frame_tests/frame_0200_prev.png","samples/frame_tests/frame_0220_curr.png","f200"),
    ("samples/frame_tests/frame_0500_prev.png","samples/frame_tests/frame_0520_curr.png","f500"),
]

for prev_fn, curr_fn, tag in PAIRS:
    prev = cv2.imread(prev_fn); curr = cv2.imread(curr_fn)
    if prev.shape != curr.shape: curr = cv2.resize(curr,(prev.shape[1],prev.shape[0]))
    h,w = prev.shape[:2]

    params = ForegroundParams(method="contour", max_foregrounds=6, thresh_bias=0.10,
                               search_expand=300, edge_match_weight=0.4)
    bboxes, fg_crops, masks = detect_foreground(prev, params=params)

    for fgi, bbox in enumerate(bboxes):
        x,y,bw,bh = bbox

        # 对齐
        afg, (px,py), score = align_foreground_template(prev, curr, bbox, params)
        dx, dy = px-x, py-y

        # --- 大图: prev全景(标出FG) | curr全景(标出匹配位置) ---
        pv = prev.copy(); cv_mk = curr.copy()
        cv2.rectangle(pv, (x,y), (x+bw,y+bh), (0,0,255), 2)
        cv2.rectangle(cv_mk, (px,py), (px+bw,py+bh), (0,255,0), 2)
        # 在curr上也画prev原始位置作对比
        cv2.rectangle(cv_mk, (x,y), (x+bw,y+bh), (0,0,255), 1)

        scale = 400 / h
        pv_s = cv2.resize(pv, (int(w*scale), 400))
        cv_s = cv2.resize(cv_mk, (int(w*scale), 400))
        cv2.putText(pv_s, f"PREV FG{fgi+1}", (5,15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
        cv2.putText(cv_s, f"CURR red=prev green=match", (5,15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255,255,255), 1)
        overview = np.hstack([pv_s, cv_s])

        # --- 小图: 模板 | 匹配到的curr区域 | 差异 ---
        tpl = prev[y:y+bh, x:x+bw]
        matched = curr[py:py+bh, px:px+bw]
        diff = cv2.absdiff(tpl, matched)
        th = 150
        tpl_r = cv2.resize(tpl, (max(1,int(bw*th/bh)), th))
        mch_r = cv2.resize(matched, (max(1,int(bw*th/bh)), th))
        dif_r = cv2.resize(diff, (max(1,int(bw*th/bh)), th))
        cv2.putText(tpl_r, "TEMPLATE", (3,12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0,255,0), 1)
        cv2.putText(mch_r, "MATCHED", (3,12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0,255,0), 1)
        cv2.putText(dif_r, "DIFF", (3,12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0,255,0), 1)

        # 对齐信息
        info_h = 30
        info = np.full((info_h, tpl_r.shape[1]*3, 3), 40, dtype=np.uint8)
        status = "SKIP" if score<0.4 else ("WEAK" if score<0.5 else "OK")
        cv2.putText(info, f"{tag}_FG{fgi+1} bbox=({x},{y},{bw}x{bh}) se=300 disp=({dx:+d},{dy:+d}) score={score:.3f} {status}",
                    (5,20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0,255,255), 1)

        detail = np.hstack([tpl_r, mch_r, dif_r])

        # 统一宽度
        mw = max(overview.shape[1], info.shape[1], detail.shape[1])
        def padw(img, w): return np.hstack([img, np.zeros((img.shape[0], w-img.shape[1], 3), dtype=np.uint8)]) if img.shape[1] < w else img
        overview = padw(overview, mw); info = padw(info, mw); detail = padw(detail, mw)

        # 拼接
        panel = np.vstack([overview, np.full((3, mw,3),100,dtype=np.uint8), info, detail])
        fn = f"{OUT}/{tag}_FG{fgi+1}_s{score:.2f}.png"
        cv2.imwrite(fn, panel)

print(f"\nDone. Output: {OUT}/")
print(f"Files: {len(os.listdir(OUT))} images")
print("Open the folder and look at each FG - check if:")
print("  1. TEMPLATE actually contains a real object (car/pole/light)")
print("  2. MATCHED region looks like the same object")
print("  3. DIFF shows clear differences at object boundaries")
