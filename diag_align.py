"""对齐诊断: 对不同帧对、不同搜索范围测试匹配效果。"""
import sys, os
sys.path.insert(0, 'backend')
import cv2, numpy as np
from algorithms.fg_params import ForegroundParams
from algorithms.foreground_detector import detect_foreground
from algorithms.alignment import align_foreground_template

TEST_DIR = "samples/frame_tests"
FRAME_PAIRS = [
    ("frame_0000_prev.png", "frame_0020_curr.png", "frame0->20"),
    ("frame_0100_prev.png", "frame_0120_curr.png", "frame100->120"),
    ("frame_0200_prev.png", "frame_0220_curr.png", "frame200->220"),
    ("frame_0500_prev.png", "frame_0520_curr.png", "frame500->520"),
]
SEARCH_SIZES = [50, 100, 200, 300, 500]
OUTPUT = "samples/frame_tests/diag_result.png"


def run_diag():
    rows = []
    for prev_fn, curr_fn, label in FRAME_PAIRS:
        prev = cv2.imread(os.path.join(TEST_DIR, prev_fn))
        curr = cv2.imread(os.path.join(TEST_DIR, curr_fn))
        if prev is None or curr is None:
            print(f"SKIP {label}: file missing"); continue
        if prev.shape != curr.shape:
            curr = cv2.resize(curr, (prev.shape[1], prev.shape[0]))

        # 前景检测
        params_base = ForegroundParams(method="contour", max_foregrounds=6, thresh_bias=0.10,
                                        edge_match_weight=0.4)
        bboxes, _, _ = detect_foreground(prev, params=params_base)
        if not bboxes:
            print(f"SKIP {label}: no fg"); continue

        # 取最大前景
        best_bbox = max(bboxes, key=lambda b: b[2]*b[3])

        # 尝试不同 search_expand
        scores = []
        for se in SEARCH_SIZES:
            p = ForegroundParams(method="contour", max_foregrounds=6, thresh_bias=0.10,
                                  search_expand=se, edge_match_weight=0.4)
            afg, (px, py) = align_foreground_template(prev, curr, best_bbox, p)
            # 读日志中的 combined score (没法直接拿到, 重新算)
            tpl = prev[best_bbox[1]:best_bbox[1]+best_bbox[3], best_bbox[0]:best_bbox[0]+best_bbox[2]]
            sx1 = max(0, best_bbox[0]-se); sy1 = max(0, best_bbox[1]-se)
            sx2 = min(curr.shape[1], best_bbox[0]+best_bbox[2]+se)
            sy2 = min(curr.shape[0], best_bbox[1]+best_bbox[3]+se)
            sr = curr[sy1:sy2, sx1:sx2]
            res = cv2.matchTemplate(sr, tpl, cv2.TM_CCOEFF_NORMED)
            _, score, _, loc = cv2.minMaxLoc(res)
            mx, my = sx1+loc[0], sy1+loc[1]
            dx, dy = mx-best_bbox[0], my-best_bbox[1]
            scores.append((se, score, dx, dy))

        # 打印
        print(f"\n{label}  FG_bbox={best_bbox}  (area={best_bbox[2]*best_bbox[3]}px)")
        for se, sc, dx, dy in scores:
            flag = "<<<" if se == SEARCH_SIZES[0] or abs(dx) >= se-10 or abs(dy) >= se-10 else ""
            print(f"  search=±{se:4d}px  score={sc:.3f}  disp=({dx:+4d},{dy:+4d}) {flag}")

        # 可视化: 只展示 search=50 和 search=200 对比
        se_vis = [50, 200]
        vis_crops = []
        for se in se_vis:
            p = ForegroundParams(search_expand=se, edge_match_weight=0.4)
            afg, (px, py) = align_foreground_template(prev, curr, best_bbox, p)
            curr_marked = curr.copy()
            cv2.rectangle(curr_marked, (px, py), (px+best_bbox[2], py+best_bbox[3]), (0,0,255), 2)
            x1=max(0,px-40); y1=max(0,py-40)
            x2=min(curr.shape[1],px+best_bbox[2]+40); y2=min(curr.shape[0],py+best_bbox[3]+40)
            crop = curr_marked[y1:y2, x1:x2]
            h=160; rw=max(1,int(crop.shape[1]*h/crop.shape[0]))
            crop_r=cv2.resize(crop,(rw,h))
            cv2.putText(crop_r,f"se={se} d=({px-best_bbox[0]},{py-best_bbox[1]})",(5,14),
                        cv2.FONT_HERSHEY_SIMPLEX,0.4,(0,255,0),1)
            vis_crops.append(crop_r)
        # unify width
        mw=max(v.shape[1] for v in vis_crops)
        for i in range(len(vis_crops)):
            if vis_crops[i].shape[1]<mw:
                vis_crops[i]=np.hstack([vis_crops[i],np.zeros((vis_crops[i].shape[0],mw-vis_crops[i].shape[1],3),dtype=np.uint8)])
        title=np.full((20,mw,3),50,dtype=np.uint8)
        cv2.putText(title,label,(5,14),cv2.FONT_HERSHEY_SIMPLEX,0.4,(255,255,0),1)
        rows.append(np.vstack([title,np.hstack(vis_crops)]))

    if rows:
        mw=max(r.shape[1] for r in rows)
        out_rows=[]
        for r in rows:
            if r.shape[1]<mw:
                r=np.hstack([r,np.zeros((r.shape[0],mw-r.shape[1],3),dtype=np.uint8)])
            out_rows.append(r)
        result=np.vstack(out_rows)
        cv2.imwrite(OUTPUT,result)
        print(f"\n[SAVED] {OUTPUT} ({result.shape[1]}x{result.shape[0]})")


if __name__ == "__main__":
    run_diag()
