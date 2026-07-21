"""
verify_code — 双帧多帧去雾算法
===============================
5x5 粗分块定位前景 + 静态显著性检测 + 模板匹配像素级对齐 + 前后景分层融合

公共 API:
    from verify_code import (
        detect_foreground,              # 统一前景检测 (支持 4 种算法)
        detect_foreground_saliency,     # 向后兼容别名
        process_dehaze,                 # 双帧去雾主流程
    )
"""

from .foreground_detector import detect_foreground, detect_foreground_saliency
from .pipeline import process_dehaze

__all__ = [
    "detect_foreground",
    "detect_foreground_saliency",
    "process_dehaze",
]
