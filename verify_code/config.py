"""
全局可调参数
============
所有算法参数集中在此处修改，一处改动全局生效。
"""

import cv2

# ---- 前景检测 ----
MAX_FOREGROUNDS = 10             # 最多提取的前景数量
GRID_ROWS = 5                   # 分块行数  (仅 saliency/laplacian)
GRID_COLS = 5                   # 分块列数  (仅 saliency/laplacian)
LAPLACIAN_ROWS = 7              # laplacian 专用: 细粒度分块行数
LAPLACIAN_COLS = 7              # laplacian 专用: 细粒度分块列数
FOREGROUND_BLOCK_RATIO = 0.2    # 前景块比例 (top 20%)
GAUSSIAN_BLUR_KSIZE = (3, 3)    # 显著图前置高斯模糊核尺寸

# ---- 双帧融合 ----
FUSION_WEIGHT_CURR = 0.6        # 融合时当前帧权重
FUSION_WEIGHT_PREV = 0.4        # 融合时前一帧权重

# ---- 模板匹配对齐 ----
SEARCH_EXPAND = 50              # 搜索范围扩展像素
MATCH_METHOD = cv2.TM_CCOEFF_NORMED  # 模板匹配方法

# ---- 羽化拼接 ----
FEATHER_RADIUS = 3              # 羽化半径 (像素)

# ---- contour 算法增强 ----
CONTOUR_USE_CLAHE = True        # CLAHE 局部对比度增强 (雾图关键)
CONTOUR_CLAHE_CLIP = 2.0        # CLAHE 对比度限幅
CONTOUR_CLAHE_GRID = (8, 8)     # CLAHE 网格大小
CONTOUR_USE_GRADIENT = True     # 融合梯度幅值 (强化边缘, 利于检测车道线/车辆)
CONTOUR_GRADIENT_WEIGHT = 0.3   # 梯度权重 (0=纯显著度, 1=纯梯度)
CONTOUR_MORPH_KERNEL = (9, 9)   # 形态学闭运算核尺寸 (越大连通越强但越粗)
CONTOUR_MIN_AREA = 80           # 最小轮廓面积 (过滤噪点)
CONTOUR_THRESH_BIAS = 0.05      # 阈值偏移 [-0.3, 0.3]: 正值=更严=更少前景, 负值=更松
