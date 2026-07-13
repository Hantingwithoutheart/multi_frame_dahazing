"""
场景自适应参数映射
==================
根据场景分析结果, 覆盖 ForegroundParams 为最优预设。
"""

from .fg_params import ForegroundParams

_PRESETS = {
    'glare': {
        'use_canny_fg': False,
        'hold_skip': True,
        'fuse_background': True,
        'gradient_weight': 0.30,
        'thresh_bias': 0.09,
        'fusion_weight_clear': 0.8,
        'fusion_weight_foggy': 0.2,
        'frame_gap_override': 60,
    },
    'fog': {
        'use_canny_fg': True,         # 边缘比显著度稳定
        'gradient_weight': 0.7,       # 偏重边缘
        'thresh_bias': 0.05,          # 弱目标也要
        'fusion_weight_clear': 0.6,   # 均衡
        'fusion_weight_foggy': 0.4,
        'frame_gap_override': 20,     # 雾变化慢
    },
    'rain': {
        'gradient_weight': 0.5,       # 平衡
        'thresh_bias': 0.15,          # 高门槛过滤雨滴噪声
        'hold_skip': True,            # 雨滴干扰匹配
        'frame_gap_override': 10,     # 雨变化快, 短间隔
    },
    'clear': {},
}


def apply_scene_preset(params, scene_info, user_gap):
    """
    用场景预设覆盖 ForegroundParams。

    输入:
        params:     ForegroundParams 对象 (会被原地修改)
        scene_info: {'scene': str, 'glare': float, ...}
        user_gap:   用户设定的帧间隔

    输出:
        修改后的 params (同一个对象)
    """
    scene = scene_info.get('scene', 'clear')
    preset = _PRESETS.get(scene, {})

    if 'use_canny_fg' in preset:
        params.use_canny_fg = preset['use_canny_fg']
    if 'hold_skip' in preset:
        params.hold_skip = preset['hold_skip']
    if 'fuse_background' in preset:
        params.fuse_background = preset['fuse_background']
    if 'gradient_weight' in preset:
        params.gradient_weight = preset['gradient_weight']
    if 'thresh_bias' in preset:
        params.thresh_bias = preset['thresh_bias']
    if 'fusion_weight_clear' in preset:
        params.fusion_weight_clear = preset['fusion_weight_clear']
    if 'fusion_weight_foggy' in preset:
        params.fusion_weight_foggy = preset['fusion_weight_foggy']

    # 帧间隔: 预设可覆盖用户值
    gap = preset.get('frame_gap_override', user_gap)
    params.search_expand = max(50, gap * 15)
    return params, gap
