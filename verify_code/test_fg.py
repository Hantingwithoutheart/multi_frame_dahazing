"""
前景检测模块 — 独立测试脚本
============================
用法:
    python verify_code/test_fg.py <图片路径> [method]

方法 (method):
    laplacian   拉普拉斯方差 + 7x7 分块  [默认，适合雾图]
    contour     显著性 + 自适应阈值 + 轮廓 [bbox 紧贴目标]
    saliency    显著性 + 5x5 分块         [原方案]
    framediff   帧差法运动检测            [需 --prev 指定前一帧]

示例:
    python verify_code/test_fg.py 1.png
    python verify_code/test_fg.py 1.png laplacian
    python verify_code/test_fg.py 1.png contour
    python verify_code/test_fg.py 2.png framediff --prev 1.png
"""

import cv2
import sys
import os

# 确保项目根目录在 sys.path 中
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from verify_code.foreground_detector import detect_foreground
from verify_code.visualize import show_foreground_result


def main():

    img_path = "c:\\code\\pythonProject\\ECE4512\\project\\3.png"  # 默认路径
    method = 'contour'  # 默认
    prev_frame = None
   

    if not os.path.exists(img_path):
        print(f"[ERROR] 文件不存在: {img_path}")
        sys.exit(1)

    img = cv2.imread(img_path, cv2.IMREAD_COLOR)
    if img is None:
        print(f"[ERROR] 无法读取图片: {img_path}")
        sys.exit(1)

    print(f"图片: {img_path}  (尺寸: {img.shape[1]}x{img.shape[0]})")
    print(f"算法: {method}")
    if method == 'framediff':
        print(f"前一帧: {prev_frame.shape if prev_frame is not None else 'N/A'}")
    print("-" * 50)

    # ★ 核心调用 (返回列表)
    bboxes, fg_crops = detect_foreground(img, method=method,
                                          prev_frame=prev_frame)

    if bboxes:
        print(f"\n检测到 {len(bboxes)} 个前景区域:")
        for i, (bbox, fg) in enumerate(zip(bboxes, fg_crops)):
            print(f"  FG#{i+1}: {bbox}  size={fg.shape[1]}x{fg.shape[0]}")
        show_foreground_result(img, bboxes, fg_crops)
    else:
        print("未检测到前景区域。")


if __name__ == "__main__":
    main()
