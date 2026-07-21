"""
入口 & 演示脚本
===============
1. 双帧去雾主流程: 1.png + 2.png (使用 laplacian 前景检测)
2. 四种前景检测算法对比: 对 2.png 依次跑 4 种算法
"""

import cv2
import os
import sys

# 兼容两种运行方式
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

try:
    from .pipeline import process_dehaze
    from .foreground_detector import detect_foreground
    from .visualize import show_foreground_result
except ImportError:
    from verify_code.pipeline import process_dehaze
    from verify_code.foreground_detector import detect_foreground
    from verify_code.visualize import show_foreground_result


def main():
    PROJECT_DIR = r"c:\code\pythonProject\ECE4512\project\samples"

    curr_path = os.path.join(PROJECT_DIR, "pictureCurr.png")
    prev_path = os.path.join(PROJECT_DIR, "picturePrev.png")
    fg_method = 'contour'  # 可选: 'laplacian', 'contour', 'saliency', 'framediff'

    for p in [curr_path, prev_path]:
        if not os.path.exists(p):
            print(f"[ERROR] File not found: {p}")
            sys.exit(1)

    # ============================================================
    # Demo 1: 双帧去雾主流程
    # ============================================================
    print("=" * 60)
    print(f"DEMO 1: Dual-Frame Dehazing Pipeline (method='{fg_method}')")
    print("=" * 60)
    result_img, detected_bbox = process_dehaze(curr_path, prev_path,
                                               fg_method=fg_method)

    # ============================================================
    # Demo 2: 四种前景检测算法对比
    # ============================================================
    # print("\n\n" + "=" * 60)
    # print("DEMO 2: 4 Foreground Detection Methods on 2.png")
    # print("=" * 60)

    # demo_path = os.path.join(PROJECT_DIR, "2.png")
    # if not os.path.exists(demo_path):
    #     print(f"[SKIP] 2.png not found.")
    #     return

    # demo_img = cv2.imread(demo_path, cv2.IMREAD_COLOR)
    # if demo_img is None:
    #     print("[ERROR] Cannot read 2.png.")
    #     return

    # prev_for_fd = cv2.imread(curr_path)  # 用 1.png 做 framediff 的前一帧

    # methods = ['laplacian', 'contour', 'saliency', 'framediff']
    # for method in methods:
    #     print(f"\n--- method='{method}' ---")
    #     if method == 'framediff':
    #         bboxes, fg_crops = detect_foreground(demo_img, method=method,
    #                                               prev_frame=prev_for_fd)
    #     else:
    #         bboxes, fg_crops = detect_foreground(demo_img, method=method)

    #     if bboxes:
    #         for i, (bbox, fg) in enumerate(zip(bboxes, fg_crops)):
    #             print(f"  FG#{i+1}: {bbox}  area={bbox[2]*bbox[3]}")
    #         show_foreground_result(demo_img, bboxes, fg_crops)
    #     else:
    #         print(f"  No foreground detected.")


if __name__ == "__main__":
    main()
