"""批量控制变量测试 — 自动生成所有组合的对比图"""
import sys, os, itertools, time
sys.path.insert(0, 'backend')
import cv2, numpy as np
from algorithms.fg_params import ForegroundParams
from algorithms.foreground_detector import detect_foreground
from algorithms.alignment import align_foreground_template
from algorithms.fusion import blend_multi_foregrounds

OUT = "C:/code/pythonProject/ECE4512/project/data/test_output"
VIDEOS = {
    'glare': "C:/code/pythonProject/ECE4512/project/samples/glare.mp4",
    'rain2': "C:/code/pythonProject/ECE4512/project/samples/driving in rain2.mp4",
}
FRAMES = {
    'glare': [50, 100, 180, 250, 330, 400, 480, 550, 620, 700],
    'rain2': [50, 120, 200, 280, 350, 420, 500, 570, 620, 680],
}
GAPS = [15, 30, 60]
BIASES = [0.10, 0.09]
CANNYS = [False, True]
AUTOS = [False, True]

total = 0; done = 0
for vname in ['glare','rain2']:
    for gap in GAPS:
        for bias in BIASES:
            for canny in CANNYS:
                for auto in AUTOS:
                    total += len(FRAMES[vname])
print(f"Total jobs: {total} (est. {total*25/60:.0f} min)")

cap = {}
for vname, vpath in VIDEOS.items():
    cap[vname] = cv2.VideoCapture(vpath)

t0 = time.time()
for vname in ['glare', 'rain2']:
    vpath = VIDEOS[vname]
    for gap in GAPS:
        for bias in BIASES:
            for canny in CANNYS:
                for auto in AUTOS:
                    params = ForegroundParams(method='contour', max_foregrounds=10,
                                               thresh_bias=bias, use_canny_fg=canny,
                                               search_expand=max(50, gap * 15),
                                               fuse_background=True)

                    for fidx in FRAMES[vname]:
                        # 读帧
                        cap[vname].set(cv2.CAP_PROP_POS_FRAMES, fidx)
                        _, prev = cap[vname].read()
                        cap[vname].set(cv2.CAP_PROP_POS_FRAMES, fidx + gap)
                        _, curr = cap[vname].read()
                        if prev is None or curr is None:
                            continue
                        if prev.shape != curr.shape:
                            curr = cv2.resize(curr, (prev.shape[1], prev.shape[0]))
                        H, W = prev.shape[:2]

                        # 检测
                        bboxes, _, masks = detect_foreground(prev, params=params)
                        bboxes = [b for b in bboxes if b[2]*b[3] < H*W*0.8]

                        if not bboxes:
                            continue

                        # 对齐
                        aligned, locs, scores = [], [], []
                        for i, b in enumerate(bboxes):
                            afg, loc, sc = align_foreground_template(prev, curr, b, params,
                                                                      saliency_mask=masks[i])
                            aligned.append(afg); locs.append(loc); scores.append(sc)

                        # bg
                        bg = curr.astype(np.float32)*params.fusion_weight_foggy \
                             + prev.astype(np.float32)*params.fusion_weight_clear
                        fg_mask = np.zeros((H,W), dtype=np.float32)
                        for x,y,w,h in bboxes:
                            fg_mask[y:y+h, x:x+w] = 1.0
                        fg_mask = cv2.GaussianBlur(fg_mask, (21,21), 10)
                        fg_3ch = np.stack([fg_mask]*3, axis=-1)
                        bg = (bg*(1-fg_3ch) + curr.astype(np.float32)*fg_3ch).astype(np.uint8)

                        # 融合
                        result = blend_multi_foregrounds(bg, prev, bboxes, aligned, locs,
                                                          params=params)

                        # 文件命名
                        can = 'canny' if canny else 'nocanny'
                        at = 'auto' if auto else 'manual'
                        tag = f"{vname}_gap{gap}_bias{int(bias*100)}_{can}_{at}_f{fidx:04d}"
                        d = f"{OUT}/{vname}/{tag}"

                        # 生成缩略图: prev标注 + curr标注 + result 三栏
                        TH = 360; S = TH/max(H,1); SW = int(W*S)
                        pv = prev.copy()
                        for i,(x,y,w,h) in enumerate(bboxes):
                            cv2.rectangle(pv,(x,y),(x+w,y+h),[(0,0,255),(0,255,0),(255,0,0),(0,255,255)][i%4],2)
                            cv2.putText(pv,f"FG{i+1}",(x,y-5),cv2.FONT_HERSHEY_SIMPLEX,0.4,(0,255,0),1)
                        pv_s = cv2.resize(pv,(SW,TH))

                        cv_mk = curr.copy()
                        for i,(b,loc) in enumerate(zip(bboxes,locs)):
                            x,y,w,h = b; px,py = loc
                            cv2.rectangle(cv_mk,(px,py),(px+w,py+h),(0,255,0),2)
                            dx,dy = px-x, py-y
                            cv2.putText(cv_mk,f"s={scores[i]:.2f}",(px,py-3),cv2.FONT_HERSHEY_SIMPLEX,0.3,(0,255,0),1)
                        cv_s = cv2.resize(cv_mk,(SW,TH))

                        rs_s = cv2.resize(result,(SW,TH))
                        # 标题
                        info = f"gap={gap} bias={bias:.2f} {can} {at} FGs={len(bboxes)} avg={np.mean(scores):.3f}"
                        title = np.full((25,SW*3,3),40,dtype=np.uint8)
                        cv2.putText(title,info,(5,18),cv2.FONT_HERSHEY_SIMPLEX,0.5,(255,255,0),1)
                        panel = np.vstack([title,np.hstack([pv_s,cv_s,rs_s])])

                        os.makedirs(os.path.dirname(d), exist_ok=True)
                        cv2.imwrite(d+".png", panel, [cv2.IMWRITE_PNG_COMPRESSION,5])
                        done += 1

                        if done % 20 == 0:
                            elapsed = time.time()-t0
                            eta = elapsed/done*(total-done)
                            print(f"  {done}/{total} ({100*done//total}%)  ETA:{eta/60:.0f}min")

for c in cap.values(): c.release()
print(f"\nDone: {done} images in {(time.time()-t0)/60:.0f} min\nOutput: {OUT}/")
