# Integration Report — 2026-07-09 / 2026-07-10

## 任务

将双帧前景分层融合算法（verify_code）集成到 fog-drive-enhancer 视频去雾管线中，
作为 Phase 3 替换原有的简单运动图融合。

## 集成架构

```
视频逐帧输入
    │
    ▼
Phase 1: TemporalFogEstimator (frame_diff.py)     ← 同伴 Cheng
    时域雾层估计 — 逐像素滑动最小值维护雾本底
    │
    ▼
Phase 2: Dark Channel Prior (dehaze.py)           ← 同伴 Cheng
    暗通道先验单帧去雾 — He et al. CVPR 2009
    │
    ▼
Phase 3: Layered Foreground Fusion (NEW)          ← Han 的算法
    foreground_detector.py  →  在 prev 帧检测前景目标
    alignment.py            →  模板匹配映射到 curr 帧
    fusion.py               →  羽化掩码逐层覆盖
    │
    ▼
Phase 4: Enhancement (enhance.py)                 ← 同伴 Cheng
    CLAHE + Unsharp Mask + Adaptive Gamma (Lab L通道)
    │
    ▼
输出增强帧 → 写入 mp4
```

## 新增 / 修改文件

| 文件 | 状态 | 说明 |
|------|------|------|
| `backend/algorithms/fg_params.py` | **新增** | ForegroundParams dataclass，15 个可调参数集中管理 |
| `backend/algorithms/foreground_detector.py` | **新增** | 4 种前景检测算法 (contour/laplacian/saliency/framediff) |
| `backend/algorithms/alignment.py` | **新增** | 模板匹配像素级对齐 (TM_CCOEFF_NORMED) |
| `backend/algorithms/fusion.py` | **新增** | 背景加权平均 + 羽化逐层覆盖 |
| `backend/algorithms/layered_pipeline.py` | **新增** | Phase 3 编排器：串联检测→对齐→融合 |
| `backend/algorithms/__init__.py` | **修改** | 导出 layered_enhance 和 ForegroundParams |
| `backend/services/processing_service.py` | **修改** | ProcessingTask 增加 fg_params，worker 循环插入 Phase 3 |
| `run_local.py` | **新增** | 一键本地直跑脚本，跳过 Web UI |

## 算法细节

### 前景检测 (contour 算法，默认)

- CLAHE 局部对比度增强 → 高斯模糊 → 静态显著性检测
- Sobel 梯度幅值加权 (weight=0.3) 强化车道线/车辆边缘
- Otsu 二值化 + 可调偏移 (thresh_bias=0.10) 控制前景紧度
- 形态学闭运算 → 轮廓提取 → 面积过滤 → Top-K 排序

### 模板匹配对齐

- 以 prev 帧前景为模板，在 curr 帧 bbox ± 50px 范围搜索
- TM_CCOEFF_NORMED 归一化相关系数匹配
- 返回 curr 帧中最佳匹配位置

### 羽化融合

- 生成边缘高斯过渡掩码 (feather_radius=3px)
- prev 清晰前景 × 0.6 + curr 匹配区域 × 0.4
- 逐前景覆盖回背景融合图

### 退化策略

- 无前景检测 → 降级为 DCP 直出
- 模板搜索区不足 → 使用原始 bbox 位置

## 关键设计决策

1. **参数对象化**: 散装常量收进 `ForegroundParams` dataclass，支持从命令行/API/Web 传入覆盖
2. **检测方向**: 在 prev (较清晰) 帧检测前景，模板匹配映射到 curr (有雾) 帧
3. **逐帧写入**: 每帧结果立即写磁盘，不缓存全视频到内存
4. **向后兼容**: `--fg-skip` 参数可跳过 Phase 3，退化为原有双阶段管线

## 测试结果

| 项目 | 值 |
|------|-----|
| 测试视频 | text_example.mp4 (1280×720, 993帧) |
| 检测算法 | contour, max_foregrounds=6, bias=0.10 |
| 对齐分数 | 0.97 ~ 1.00 (TM_CCOEFF_NORMED) |
| 每帧检测前景数 | 5~6 个 |
| 平均处理速度 | ~597 ms/帧 (含全部 4 阶段) |
| 总耗时 | 593 秒 |
| 输出 | sample/output/text_example_enhanced.mp4 |

## 2026-07-10 更新: 阶段自由组合

`--phases` 参数替代了 `--fg-skip`，支持 4 个管线阶段任意组合，
方便消融实验。

### 用法

```powershell
# 全管线 (默认)
python run_local.py video.mp4 --phases 1,2,3,4

# 只 DCP + 增强 (最轻量，对比基线)
python run_local.py video.mp4 --phases 2,4

# 只 DCP + 前景融合 (看融合效果，不加增强)
python run_local.py video.mp4 --phases 2,3

# 同伴原始管线 (跳过 Phase 3 前景融合)
python run_local.py video.mp4 --phases 1,2,4

# 前景融合 + 增强 (原图直融，不去雾)
python run_local.py video.mp4 --phases 3,4

# Phase 1+2+3 (不加增强，看融合原始输出)
python run_local.py video.mp4 --phases 1,2,3

# 单阶段运行
python run_local.py video.mp4 --phases 2        # 只看 DCP 效果
python run_local.py video.mp4 --phases 4        # 只看增强效果
```

### 速度对比

| 命令 | 阶段 | 速度 | 说明 |
|------|------|------|------|
| `--phases 2,4` | DCP + 增强 | 75 ms/帧 | 最轻量 |
| `--phases 1,2,3,4` | 全管线 | 597 ms/帧 | 最重量 |

### 带前景参数的完整示例

```powershell
python run_local.py video.mp4 \
  --phases 1,2,3,4 \
  --fg-method contour \
  --fg-max 10 \
  --fg-bias 0.08 \
  --omega 0.95 \
  --clahe 2.0 \
  --sharpen 0.8
```

## 后续工作

- [ ] 前端 ControlPanel 增加前景参数滑块 (fg_method, max_foregrounds, thresh_bias)
- [ ] main.py 接收 fg_params 并传入 create_task
- [ ] NIQE/BRISQUE 定量评估
- [ ] 多算法对比消融实验
