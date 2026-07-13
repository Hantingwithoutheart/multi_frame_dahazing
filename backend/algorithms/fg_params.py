"""
前景检测 + 分层融合参数
=======================
集中管理，支持从命令行 / API / Web 前端传入覆盖默认值。
"""

from dataclasses import dataclass, field
from typing import Tuple


@dataclass
class ForegroundParams:
    """前景检测 + 融合全部可调参数。"""

    # ── 检测方法 ──
    method: str = 'contour'
    max_foregrounds: int = 15
    thresh_bias: float = 0.10
    gradient_weight: float = 0.30
    use_clahe: bool = True
    use_gradient: bool = True
    morph_kernel: Tuple[int, int] = (9, 9)
    min_area: int = 80
    use_adaptive_thresh: bool = False  # 自适应阈值 (glare/不均匀光照)
    use_canny_fg: bool = False          # Canny 边缘前景 (车道线/细长物体)
    hold_skip: bool = False              # 低分前景保留原位不移动
    fuse_background: bool = False        # 扣掉前景的背景融合
    show_log: bool = False               # 叠加前景框+参数信息

    # ── 分块参数 (仅 saliency / laplacian) ──
    grid_rows: int = 5
    grid_cols: int = 5
    laplacian_rows: int = 7
    laplacian_cols: int = 7
    foreground_block_ratio: float = 0.2
    gaussian_blur_ksize: Tuple[int, int] = (3, 3)

    # ── 模板匹配对齐 ──
    search_expand: int = 30
    edge_match_weight: float = 0.0   # 边缘匹配权重 (0=纯像素, 1=纯边缘)

    # ── 融合 ──
    fusion_weight_clear: float = 0.6   # 清晰帧(prev)权重
    fusion_weight_foggy: float = 0.4   # 有雾帧(curr)权重
    feather_radius: int = 3
