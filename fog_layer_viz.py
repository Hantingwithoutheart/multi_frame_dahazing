"""Phase 1 雾层可视化: 原图 | 雾图 | 去雾结果"""
import sys; sys.path.insert(0, 'backend')
import cv2, numpy as np, os
from algorithms import TemporalFogEstimator

VIDEO = "C:/code/pythonProject/ECE4512/project/samples/fog.mp4"
OUT = "C:/code/pythonProject/ECE4512/project/data/test_output"
FRAMES = [50, 150, 250, 350, 450]

cap = cv2.VideoCapture(VIDEO)

for fidx in FRAMES:
    fog_est = TemporalFogEstimator(window_size=15, percentile=10.0)
    p1_out = None

    # 预热: 从帧0跑到当前帧
    for warm_idx in range(0, fidx + 1):
        cap.set(cv2.CAP_PROP_POS_FRAMES, warm_idx)
        _, wf = cap.read()
        if wf is not None:
            p1_out = fog_est.update(wf)

    # 读当前原始帧
    cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
    _, curr = cap.read()

    # 取雾层
    fog = fog_est.get_fog_layer()
    if fog is None:
        continue

    # 去雾结果
    dehazed = p1_out if p1_out is not None else curr
    # 雾层可视化 (乘以3让雾更明显)
    fog_viz = np.clip(fog * 2, 0, 255).astype(np.uint8)

    H, W = curr.shape[:2]
    TH = 320; S = TH / H; SW = int(W * S)

    def label(img, t):
        r = cv2.resize(img, (SW, TH))
        cv2.rectangle(r, (0, 0), (SW, 28), (0, 0, 0), -1)
        cv2.putText(r, t, (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
        return r

    panel = np.hstack([
        label(curr, f"ORIGINAL Frame {fidx}"),
        label(fog_viz, f"FOG LAYER (x2) Frame {fidx}"),
        label(dehazed, f"DEHAZED (frame - fog) Frame {fidx}"),
    ])

    path = f"{OUT}/fog_layer_f{fidx:04d}.png"
    cv2.imwrite(path, panel)
    # 也保存单独的雾层灰度图
    fog_gray = np.clip(fog, 0, 255).astype(np.uint8)
    cv2.imwrite(f"{OUT}/fog_layer_raw_f{fidx:04d}.png", fog_gray)
    print(f"  Saved: {path}")

cap.release()
print("Done")
