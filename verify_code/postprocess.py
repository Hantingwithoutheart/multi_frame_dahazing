"""
后处理: 对比度拉伸
"""

import numpy as np


def contrast_stretch(image):
    """
    线性对比度拉伸: 将像素值拉伸到 0-255 范围，提升画面通透感。

    输入:
        image: numpy array (任意 dtype)

    输出:
        uint8 拉伸后的图像
    """
    img_min = image.min()
    img_max = image.max()
    if img_max - img_min < 1e-6:
        return image.astype(np.uint8)
    stretched = (image.astype(np.float32) - img_min) / (img_max - img_min) * 255
    return stretched.astype(np.uint8)
