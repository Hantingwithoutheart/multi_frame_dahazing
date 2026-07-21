# Integration Report — 2026-07-13

## 今日工作

### 一、场景自适应系统实施与校准

实现了 `scene_analyzer.py` + `auto_params.py`，集成到 `run_local.py` 和 `test_fusion.py`。

#### Glare 检测从过曝改为低对比度

```
v1 (废弃): V 通道饱和像素占比 → 无效 (glare 不是过曝, 是散射光)
v2 (当前): 32×32 分块局部对比度 → <15std 块占比 → glare=0.87~0.94
```

#### Glare 预设经过 3 次迭代校准

| 版本 | 问题 | 修正 |
|------|------|------|
| v1 | Canny+Hough 产生巨型边缘团块 (FG1=71%画幅) | 改回 contour (显著性) |
| v2 | 帧差跳过策略错误 (静态=跳过 Phase3) | 移除, Phase3 本为眩光设计 |
| v3 | gap=60 对 126 帧视频太长, 仅 52% 帧处理 | 保留 gap=60, 用户可手动调 |

**最终 glare 预设:**

```
use_canny_fg: False       ← 显著性找真实物体
hold_skip: True           ← 低分保留原位
fuse_background: True     ← 扣前景背景融合
thresh_bias: 0.09         ← 适中门槛
fw_clear: 0.8             ← 更信任prev
fw_foggy: 0.2
gradient_weight: 0.30
frame_gap_override: 60    ← 大间隔
```

#### Fog 预设 (未变)

```
use_canny_fg: True, gradient_weight: 0.7, bias: 0.05, gap: 20
```

#### Rain 预设 (未变)

```
gradient_weight: 0.5, bias: 0.15, hold_skip: True, gap: 10
```

### 二、巨型前景过滤

检测后过滤 >80% 画幅的前景 (Canny 边缘团块伪影)。同时在 `layered_pipeline.py` 和 `test_fusion.py` 中生效。

### 三、对齐算法修复

- `align_foreground_template` 边界保护返回 2 值 → 3 值崩溃修复
- 多尺度匹配映射回原坐标提取分数验证

### 四、Glare.mp4 完整时间线分析

**视频**: 884 帧, 30fps, 29.5 秒

**Glare 激活:**

```
帧30  1.0s  clear  glare=0.449
帧45  1.5s  clear  glare=0.581
帧60  2.0s  clear  glare=0.676
帧75  2.5s  clear  glare=0.741
帧90  3.0s  clear  glare=0.785
帧105 3.5s  glare  glare=0.817  ← 激活
...
帧870 29.0s glare  glare=0.873
```

0~3.0 秒无眩光, 3.5 秒起持续到结尾。

**各帧融合质量 (gap=60, auto):**

```
帧:      30    75    105   200   400   600
FGs:     10    9      6     9     6    10
avg_sc: 0.81  0.79  0.75  0.86  0.79  0.79
SKIP:    0    0      1     0     0     1
HOLD:    0    0      1     0     0     1
```

6 帧全部被 auto 判定为 glare。前景 6~10 个, 平均分 0.75~0.86。对比图保存在 `data/glare_analysis/`。

### 五、新增/修改文件

| 文件 | 改动 |
|------|------|
| `algorithms/scene_analyzer.py` | +快速 EMA (前30次 alpha=0.3), +`analyze_raw()`, +低对比度glare检测 |
| `algorithms/auto_params.py` | glare预设经3次迭代校准, fog/rain 预设不变 |
| `algorithms/layered_pipeline.py` | +巨型前景过滤 (>80%), +hold-skip逻辑, +`--show-log` 可视化 |
| `algorithms/alignment.py` | +边界返回3值, +多尺度匹配 |
| `algorithms/fg_params.py` | +hold_skip, +fuse_background, +use_adaptive_thresh, +use_canny_fg, +show_log |
| `run_local.py` | +所有 CLI 开关, +`--show-log`, +scene/gap 传递 |
| `algorithms/fusion.py` | +尺寸对齐保护 |
| `algorithms/fg_params.py` | +hold_skip, +fuse_background, +use_adaptive_thresh, +use_canny_fg |
| `run_local.py` | +`--auto`, +`--hold-skip`, +`--fuse-bg`, +`--canny`, +`--adaptive` |
| `backend/test_fusion.py` | 同步所有 CLI 开关, +auto, +前景过滤 |

### 六、`--show-log` 可视化

新增 `--show-log` 开关，每帧叠加前景框和参数信息：

```
左上角: SCENE:glare gap:60 bias:0.09 fw:0.8/0.2 se:900px FGs:9 OK:8 HOLD:1

绿色粗框 = FUSED (score≥0.5)  黄色粗框 = HOLD/WEAK  红色细框 = SKIP
标注: 位移 (dx,dy) + 分数
```

### 七、全参数参考

#### Phase 1 — 时域雾层
| CLI | 默认 | 说明 |
|-----|------|------|
| `--window` | 15 | 时域窗口大小 |
| `--percentile` | 10.0 | 雾层分位数 |

#### Phase 2 — DCP
| CLI | 默认 | 说明 |
|-----|------|------|
| `--omega` | 0.95 | 去雾强度 |

#### Phase 3 — 前景检测
| CLI | 默认 | 说明 |
|-----|------|------|
| `--fg-method` | contour | contour / laplacian / saliency / framediff |
| `--fg-max` | 6 | 最多前景数 |
| `--bias` | 0.10 | 二值化阈值偏移 |
| `--gradient-weight` | 0.30 | 梯度权重 |
| `--min-area` | 80 | 最小轮廓面积 |
| `--no-clahe` | — | 关CLAHE |
| `--no-gradient` | — | 关梯度 |
| `--canny` | — | Canny+Hough车道线 |
| `--adaptive` | — | 自适应阈值 |

#### Phase 3 — 对齐
| CLI | 默认 | 说明 |
|-----|------|------|
| `--frame-gap` | 1 | 融合帧间隔 |
| `--search-expand` | 0(自动) | 搜索范围 |
| `--edge-weight` | 0.0 | 边缘匹配权重 |

#### Phase 3 — 融合
| CLI | 默认 | 说明 |
|-----|------|------|
| `--fw-clear` | 0.6 | prev权重 |
| `--fw-foggy` | 0.4 | curr权重 |
| `--feather` | 3 | 羽化半径 |
| `--hold-skip` | — | 低分保留原位 |
| `--fuse-bg` | — | 扣前景背景融合 |

#### Phase 3 — 自动化
| CLI | 默认 | 说明 |
|-----|------|------|
| `--auto` | — | 场景自适应 |

#### Phase 4 — 增强
| CLI | 默认 | 说明 |
|-----|------|------|
| `--clahe` | 2.0 | CLAHE对比度 |
| `--sharpen` | 0.8 | 锐化强度 |

#### 管线控制
| CLI | 默认 | 说明 |
|-----|------|------|
| `--phases` | 1,2,3,4 | 启用阶段 |
| `--show-log` | — | 叠加诊断信息 |
| `--no-compare` | — | 单画面模式 |

#### 场景组合建议
| 场景 | 推荐命令 |
|------|----------|
| Glare | `--phases 3 --auto` 或 `--phases 2,3,4 --auto` |
| Fog | `--phases 1,2,3 --auto` 或 `--phases 1,2,3,4 --auto` |
| Rain | `--phases 3 --auto` |
| Clear | `--phases 2,4` |

### 八、已知问题

1. **glare2 增强无效果** — 前景数量少 (4~10), 且帧间差异仅 20~40 灰度级, 即使 prev 直接替换 curr 变化也很小
2. **gap=60 对短视频不适用** — 126 帧视频仅有 65 帧可处理
3. **前景检测未针对眩光优化** — contour 找的是显著性物体, 而非"被眩光破坏的区域"
4. **EMA 对极短视频 (126帧) 上升慢** — 已通过快速 EMA 部分缓解
