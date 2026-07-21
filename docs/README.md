# Multi-Frame Video Enhancement & Restoration

> Foreground-Background Decoupled Fusion with Scene-Adaptive Parameter Tuning

---

## Overview

A 4-stage video enhancement pipeline for adverse driving conditions (glare, fog, rain). The core innovation — **Phase 3** — explicitly detects foreground objects, pixel-aligns them across frames via template matching, and blends them with feather masks to prevent ghosting.

**Key features:**
- 4 processing phases: Temporal Fog → DCP Dehazing → Foreground Fusion → Luminance Enhancement
- Scene-adaptive parameter tuning (auto-detects glare / fog / rain / clear)
- YOLOv8 + Canny/Hough downstream perception evaluation
- Batch diagnostic tools for single-frame and full-video testing

---

## Quick Start

### Requirements

- Python 3.10+
- OpenCV 4.x (`pip install opencv-python opencv-contrib-python`)
- NumPy, Pandas (for batch detection)
- Ultralytics YOLOv8 (`pip install ultralytics`) — optional, for perception evaluation

### Run Full Video Enhancement

```bash
cd fog_drive_enhancer

# Fog video — full pipeline with auto mode
python run_local.py "samples/fog.mp4" --phases 1,2,3,4 --no-compare --auto

# Glare video — Phase 3 only with auto
python run_local.py "samples/glare.mp4" --phases 3 --no-compare --auto

# Rain video
python run_local.py "samples/driving_in_rain2.mp4" --phases 3 --no-compare --auto
```

Output: `sample/output/<video>_enhanced.mp4`

### Run Single-Frame Diagnostic

```bash
python backend/test_fusion.py "samples/glare.mp4" 400 --gap 30 --fg-max 10 --auto
```

Output: `data/FGs_of_Prev.png`, `data/aligning_targets.png`, `data/fusion_result.png`, `data/fusion_diff.png`

### Run Batch Perception Evaluation

```bash
# Place videos in data/videos/ (organized by scene)
python batch_detection.py
```

Output: `data/result/` (annotated images) + `data/detection_output/detection_results.csv` + `data/result/detection_summary.md`

---

## Core Parameters

| Parameter | CLI Flag | Default | Description |
|-----------|----------|---------|-------------|
| Processing phases | `--phases` | `1,2,3,4` | Comma-separated: 1=fog layer, 2=DCP, 3=foreground fusion, 4=enhancement |
| Frame gap | `--frame-gap` | `30` | Number of frames between merged pair |
| FG detection method | `--fg-method` | `contour` | `contour` / `laplacian` / `saliency` / `framediff` |
| Max foregrounds | `--fg-max` | `15` | Maximum foreground objects to detect |
| Threshold bias | `--bias` | `0.10` | Otsu threshold offset (lower = more FGs) |
| Fusion weight (clear) | `--fw-clear` | `0.6` | Weight of clearer prev frame |
| Fusion weight (foggy) | `--fw-foggy` | `0.4` | Weight of current degraded frame |
| Search expand | `--search-expand` | `0` | Template match search radius (0=auto) |
| Canny+Hough lanes | `--canny` | OFF | Enable lane-specific detection |
| Hold low-score FGs | `--hold-skip` | OFF | Keep low-score FGs at original position |
| Background fusion | `--fuse-bg` | OFF | Blend background with weighted average |
| Scene auto-adapt | `--auto` | OFF | Auto-detect glare/fog/rain and tune params |
| Show overlay info | `--show-log` | OFF | Overlay FG boxes + params on each frame |
| Disable compare mode | `--no-compare` | OFF | Output single video (not side-by-side) |

**Phase 1/2/4 params:** `--window 15`, `--percentile 10`, `--omega 0.95`, `--clahe 2.0`, `--sharpen 0.8`

---

## Project Structure

```
fog_drive_enhancer/
├── run_local.py                    # Full video processing (main entry)
├── batch_detection.py              # YOLOv8+Hough batch perception evaluation
├── backend/
│   ├── algorithms/
│   │   ├── frame_diff.py           # Phase 1: Temporal fog layer
│   │   ├── dehaze.py               # Phase 2: DCP dehazing
│   │   ├── foreground_detector.py  # Phase 3: Foreground detection (4 methods)
│   │   ├── alignment.py            # Phase 3: Template matching alignment
│   │   ├── fusion.py               # Phase 3: Feather blending
│   │   ├── layered_pipeline.py     # Phase 3: Orchestrator
│   │   ├── enhance.py              # Phase 4: Luminance enhancement
│   │   ├── scene_analyzer.py       # Scene detection (glare/fog/rain)
│   │   ├── auto_params.py          # Parameter presets
│   │   └── fg_params.py            # Unified parameter dataclass
│   ├── services/
│   │   ├── processing_service.py   # Video processing scheduler
│   │   └── video_service.py        # Video I/O utilities
│   └── test_fusion.py              # Single-frame diagnostic tool
├── sample/
│   └── output/                     # Processed video output
└── data/
    ├── test_output/                # Batch test comparison images
    └── result/                     # Perception evaluation images + CSV
```

---

## Development (Optional)

### Web Frontend

```bash
cd fog_drive_enhancer/frontend
npm install
npm run dev          # http://localhost:5173

# Or use the one-click launcher:
start-fog-drive.bat
```

### Backend API

```bash
cd fog_drive_enhancer/backend
python main.py        # http://localhost:8000, Swagger at /docs
```

---

## References

- He et al., "Single Image Haze Removal Using Dark Channel Prior," CVPR 2009 / TPAMI 2011
- He et al., "Guided Image Filtering," ECCV 2010 / TPAMI 2013
- Zuiderveld, "Contrast Limited Adaptive Histogram Equalization," Graphics Gems IV, 1994
- Jocher et al., "Ultralytics YOLOv8," 2023
- Qin et al., "Ultra Fast Structure-aware Deep Lane Detection," ECCV 2020

---

# 多帧视频增强与修复系统

> 前后景分离融合 + 场景自适应参数调节

---

## 概述

针对恶劣行车条件（眩光、大雾、雨天）的四阶段视频增强管线。核心创新 **Phase 3** —— 显式检测前景目标 → 模板匹配帧间对齐 → 羽化掩码分层融合，有效抑制运动物体重影。

**主要特性：**
- 4 个处理阶段：时域雾层 → DCP 去雾 → 前景融合 → 亮度增强
- 场景自适应参数调优（自动检测眩光/雾/雨/晴天）
- YOLOv8 + Canny/Hough 下游感知评估
- 单帧诊断 + 全视频批量测试工具

---

## 快速开始

### 环境要求

- Python 3.10+
- OpenCV 4.x (`pip install opencv-python opencv-contrib-python`)
- NumPy, Pandas (批量检测需要)
- Ultralytics YOLOv8 (`pip install ultralytics`) — 可选，用于感知评估

### 运行全视频增强

```bash
cd fog_drive_enhancer

# 雾视频 — 全管线 + auto
python run_local.py "samples/fog.mp4" --phases 1,2,3,4 --no-compare --auto

# 眩光视频 — 仅 Phase 3 + auto
python run_local.py "samples/glare.mp4" --phases 3 --no-compare --auto

# 雨天视频
python run_local.py "samples/driving_in_rain2.mp4" --phases 3 --no-compare --auto
```

输出位置：`sample/output/<视频名>_enhanced.mp4`

### 单帧诊断

```bash
python backend/test_fusion.py "samples/glare.mp4" 400 --gap 30 --fg-max 10 --auto
```

输出 4 张诊断图到 `data/`。

### 批量感知评估

```bash
# 视频放到 data/videos/ (按场景分类)
python batch_detection.py
```

输出：标注图 + CSV + MD 汇总。

---

## 核心参数（同英文版）

| 参数 | CLI | 默认 | 说明 |
|------|-----|------|------|
| 处理阶段 | `--phases` | `1,2,3,4` | 1=雾层 2=DCP 3=前景融合 4=增强 |
| 帧间隔 | `--frame-gap` | `30` | 融合帧间隔 |
| 前景检测方法 | `--fg-method` | `contour` | contour/laplacian/saliency/framediff |
| 最大前景数 | `--fg-max` | `15` | — |
| 阈值偏移 | `--bias` | `0.10` | 越低 = 越多前景 |
| 融合权重(清晰) | `--fw-clear` | `0.6` | prev 帧权重 |
| 融合权重(有雾) | `--fw-foggy` | `0.4` | curr 帧权重 |
| 搜索范围 | `--search-expand` | `0` | 0 = 自动 |
| Canny+Hough | `--canny` | 关 | 车道线检测 |
| 低分保留 | `--hold-skip` | 关 | — |
| 背景融合 | `--fuse-bg` | 关 | — |
| 场景自适应 | `--auto` | 关 | 自动检测眩光/雾/雨 |
| 叠加信息 | `--show-log` | 关 | 前景框+参数标注 |
| 关闭对比模式 | `--no-compare` | 关 | 输出单画面 |

**Phase 1/2/4 参数：** `--window 15`, `--percentile 10`, `--omega 0.95`, `--clahe 2.0`, `--sharpen 0.8`

---

## 项目结构（同英文版）

参见上方英文版的目录结构。

---

## 参考文献

- He 等, "基于暗通道先验的单幅图像去雾," CVPR 2009 / TPAMI 2011
- He 等, "引导图像滤波," ECCV 2010 / TPAMI 2013
- Zuiderveld, "对比度受限自适应直方图均衡化," Graphics Gems IV, 1994
- Jocher 等, "Ultralytics YOLOv8," 2023
- Qin 等, "超快速结构化深度车道线检测," ECCV 2020
