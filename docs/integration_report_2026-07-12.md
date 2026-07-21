# Integration Report — 2026-07-12

## 今日工作

### 一、背景融合移除

去掉全局 `prev×0.6 + curr×0.4` 背景融合，改为 `bg = curr`。行车场景相机运动大，全局融合导致鬼影。

后续加了 `--fuse-bg` 开关：扣掉前景 bbox 区域后对背景做加权融合，前景区域保留 curr 原样。但当前两帧差异太小（平均 2 灰度级），效果甚微。

```powershell
python run_local.py video.mp4 --fuse-bg
```

### 二、Saliency Mask 模板中性化

将 `detect_foreground` 返回的 saliency mask 传入 `align_foreground_template`。模板匹配前把低显著度像素（mask<0.15）设为模板均值，使其对相关系数贡献为零。

**效果**：分数更诚实——之前高分有背景纹理虚假贡献，中性化后 low-texture 区域 score 骤降。FG4（路面）从 0.313→0.323，仍 <0.4，正确 SKIP。

### 三、多尺度模板匹配

分数 <0.4 时自动尝试 0.6× 和 1.4× 缩放模板再匹配。

**效果**：对 glare 场景帮助有限。路面纹理在任何尺度都缺乏区分力。代码已保留在 alignment.py 中。

### 四、自适应阈值 (Adaptive Threshold)

添加 `--adaptive`，用 `cv2.adaptiveThreshold` 替代 Otsu。

**效果**：不适合当前场景。显著图缺乏局部对比度，88~99% 像素被判为前景。对小区域可能有用，已保留。

### 五、Canny+Hough 车道线检测 (重大改进)

添加 `--canny`，contour 默认算法新增分支：

```
灰度 → CLAHE(2.0) → Canny(15,45) → HoughLinesP(threshold=15)
                                     → 每条线 = 一个前景 bbox
                                     → IoU=0.5 去重 → Top-K
```

**效果**：glare 视频前景从 5 个提升到 15+ 个，大量长条形前景（车道线、路杆）。Canny 对光照稳定，不受 glare 偏置影响。

```powershell
python ./fog_drive_enhancer/backend/test_fusion.py "samples/glare.mp4" 400 --canny
```

### 六、`--hold-skip` 低分保留原位

匹配分 <0.4 的前景不移动，保留在原 bbox 位置融合。

```powershell
--hold-skip
```

### 七、所有新开关已同步到 run_local.py 和 test_fusion.py

| 开关 | 功能 |
|------|------|
| `--canny` | Canny+Hough 车道线检测 |
| `--adaptive` | 自适应阈值 |
| `--hold-skip` | 低分前景保留原位 |
| `--fuse-bg` | 扣前景背景融合 |
| `--edge-weight` | 边缘匹配权重 |
| `--fw-clear` / `--fw-foggy` | 融合权重 |
| `--feather` | 羽化半径 |

## 修改文件

| 文件 | 改动 |
|------|------|
| `algorithms/fg_params.py` | +use_canny_fg, +hold_skip, +fuse_background, +use_adaptive_thresh |
| `algorithms/alignment.py` | +saliency_mask 中性化, +多尺度匹配, +低分告警 |
| `algorithms/foreground_detector.py` | +Canny+Hough 分支, +adaptive threshold 分支, +IoU 去重 |
| `algorithms/layered_pipeline.py` | bg=curr, +hold_skip, +fuse_background |
| `algorithms/fusion.py` | saliency mask alpha 融合, 尺寸对齐保护 |
| `run_local.py` | +所有新 CLI 开关 |
| `backend/test_fusion.py` | 同步所有参数, +前置过滤, +搜索范围可视化, +hold-skip, +fuse-bg |

## 已知问题

1. **模板匹配对路面纹理失效** — FG4 等前景无区分性特征，所有尺度分数 <0.4
2. **hold-skip 保留的低分前景可能错位** — 原 bbox 在两帧间物体已经移动
3. **背景融合效果微弱** — 两帧差异 <2 灰度级，加权融合不可见
4. **Canny 对模糊边缘仍不敏感** — CLAHE 部分缓解，但极弱车道线仍然漏检

---

## 八、场景自适应参数系统设计 (待实现)

### 目标

自动识别 {glare, fog, rain, clear} 四种场景，自适应调整 Phase 3 参数。

### 场景特征提取

对单帧或帧对提取三维分数 (0~1)：

**Glare 指数:**
```
饱和像素占比: (V>240) / total
近饱和占比:   (V>200) / total
glare_score = 饱和率×0.6 + 近饱和率×0.3 + 局部方差×0.1
```

**Fog 指数:**
```
暗通道均值: DCP dark_channel(15×15) 的均值 → 越高=雾越重
对比度:     1 - std(gray)/128
饱和度:     1 - mean(S通道)/128
fog_score = 暗通道×0.4 + 对比度×0.3 + 饱和度×0.3
```

**Rain 指数:**
```
高频边缘密度: Canny 边缘像素占比
运动斑点:     光流方差/均值 → 大量细小运动=雨
方向一致性:   光流方向分布熵 → 雨滴方向一致
rain_score = 边缘密度×0.3 + 运动斑点×0.4 + 方向熵×0.3
```

### 参数预设

| 场景 | 判定 | 参数策略 | 原因 |
|------|------|----------|------|
| Glare | glare_score > 0.15 | canny, hold-skip, fuse-bg, gap=30, fw-clear=0.8 | 边缘不受glare影响，低分保留，拉大间隔跳过glare帧 |
| Fog | fog_score > 0.4 | canny, gap=20, gradient-weight=0.7, bias=0.05, fw-clear=0.6 | 边缘比显著度稳定，雾变化慢大间隔有效 |
| Rain | rain_score > 0.3 | gap=10, bias=0.15, gradient-weight=0.5, hold-skip | 雨变化快短间隔，高门槛过滤雨滴噪声 |
| Clear | 默认 | 保持用户设定 | — |

### 平滑机制

```
EMA 平滑: score_smooth = 0.9×old + 0.1×new
场景切换有 3 秒滞后，避免参数抖动
```

### 文件规划

```
algorithms/
├── scene_analyzer.py    ← 特征提取 + 场景判定
├── auto_params.py       ← 场景→参数映射
```

### 实施结果 ✅ 已实现

**新增文件:**

| 文件 | 职责 |
|------|------|
| `algorithms/scene_analyzer.py` | 3 指数提取 (glare/fog/rain) + EMA 平滑 + 场景判定 |
| `algorithms/auto_params.py` | 4 套预设参数表, `apply_scene_preset()` 覆盖 ForegroundParams |

**Glare 检测 v1 → v2:**

```
v1 (废弃): V 通道饱和像素占比 → 无效 (glare 不是过曝, 是散射)
v2 (当前): 32×32 分块局部对比度 → <15std 的块占比 → 0.87~0.93
```

**分类阈值校准:**

```
glare.mp4 数据: low_contrast=0.87~0.93, dark_channel=0.15~0.35
rain2.mp4 数据: low_contrast=0.68~0.81, dark_channel=0.48~0.49

阈值设定:
  glare > 0.80 (低对比度块占80%↑)
  fog   > 0.45 (暗通道均值>0.45)
  rain  > 0.30 (光流斑点)
```

**集成点:**

| 文件 | 改动 |
|------|------|
| `algorithms/__init__.py` | 导出 SceneAnalyzer, apply_scene_preset |
| `run_local.py` | +`--auto`, 每15帧分析, 自动覆盖 fg_params 和 gap |
| `backend/test_fusion.py` | +`--auto`, 用原始分数(非EMA)判定 |

**测试结果:**

```
glare.mp4 frame 400: scene=glare (0.93) → canny, bias=0.05, gap=30, hold-skip, fuse-bg, fw=0.8
rain2.mp4 frame 300: scene=fog   (0.45) → canny, bias=0.05, gap=20, gradient=0.7
```

**已知局限:**

- rain2 被判为 fog — 雨天+水雾+反光是混合场景, 暗通道高触发了 fog 预设
- 纯雨检测依赖光流斑点, 高分辨率下小雨滴难以分辨
- 混合场景用单选而非加权插值

### CLI

```powershell
# 单帧诊断
python backend/test_fusion.py "samples/glare.mp4" 400 --auto

# 完整视频处理
python run_local.py "samples/driving in rain2.mp4" --phases 3 --auto
```
