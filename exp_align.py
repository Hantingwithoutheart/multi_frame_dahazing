"""对齐实验: picturePrev → pictureCurr"""
import sys; sys.path.insert(0, 'backend')
import cv2, numpy as np
from algorithms.fg_params import ForegroundParams
from algorithms.foreground_detector import detect_foreground
from algorithms.alignment import align_foreground_template

prev = cv2.imread('c:/code/pythonProject/ECE4512/project/samples/picturePrev.png')
curr = cv2.imread('c:/code/pythonProject/ECE4512/project/samples/pictureCurr.png')
if prev.shape != curr.shape: curr = cv2.resize(curr, (prev.shape[1], prev.shape[0]))
H, W = prev.shape[:2]

# 检测前景
params = ForegroundParams(method='contour', max_foregrounds=8, thresh_bias=0.10)
bboxes, fg_crops, masks = detect_foreground(prev, params=params)
print(f'Detected {len(bboxes)} foregrounds\n')

# 找对齐结果
results = []
for i, bbox in enumerate(bboxes):
    x, y, w, h = bbox
    tpl = prev[y:y+h, x:x+w]

    # 不同搜索范围
    for se in [50, 150, 300]:
        p = ForegroundParams(search_expand=se, edge_match_weight=0.4)
        afg, (px, py), sc = align_foreground_template(prev, curr, bbox, p)
        dx, dy = px-x, py-y
        results.append((i, se, sc, dx, dy, px, py, tpl, afg))

# 可视化
ROWS = []
scale = 500 / H
SW = int(W * scale)

for i, bbox in enumerate(bboxes[:6]):  # 只展示前6个
    x, y, w, h = bbox
    row_panels = []

    # 全景标注
    pv = prev.copy(); cv2.rectangle(pv, (x,y), (x+w,y+h), (0,0,255), 2)
    cv2.putText(pv, f'FG{i+1}', (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 1)
    pv_s = cv2.resize(pv, (SW, 500))
    cv2.putText(pv_s, 'PREV', (5,20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1)
    row_panels.append(pv_s)

    for se in [50, 150, 300]:
        p = ForegroundParams(search_expand=se, edge_match_weight=0.4)
        afg, (px, py), sc = align_foreground_template(prev, curr, bbox, p)

        cv_mk = curr.copy()
        cv2.rectangle(cv_mk, (px,py), (px+w,py+h), (0,255,0), 2)  # 匹配位置
        cv2.rectangle(cv_mk, (x,y), (x+w,y+h), (0,0,255), 1)       # 原位置
        cv_s = cv2.resize(cv_mk, (SW, 500))
        lbl = f'CURR se={se} sc={sc:.2f} d=({px-x:+d},{py-y:+d})'
        cv2.putText(cv_s, lbl, (5,20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255,255,255), 1)
        row_panels.append(cv_s)

    # 拼一行
    row = np.hstack(row_panels)
    ROWS.append(row)

FINAL = np.vstack(ROWS)
OUT = 'c:/code/pythonProject/ECE4512/project/samples/alignment_experiment.png'
cv2.imwrite(OUT, FINAL)
print(f'Saved: {OUT} ({FINAL.shape[1]}x{FINAL.shape[0]})')
print('Each row = PREV | CURR se=50 | CURR se=150 | CURR se=300')
print('Green box = matched position, Red outline = original bbox position')
