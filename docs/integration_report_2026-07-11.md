# Integration Report — 2026-07-11

## 今日任务（3 项）

1. `--frame-gap` 帧间隔融合 — 解决高帧率相邻帧差异小的问题
2. `--search-expand` 自适应搜索 + 对齐失败分析 — 修复 frame_gap 增大后对齐失效
3. 边缘匹配优化方案设计 — 替代像素匹配，抵抗雾的非均匀干扰

---

## 一、`--frame-gap` 帧间隔融合

## 问题分析

30fps 视频相邻帧间隔仅 33ms：

- 雾分布几乎不变 → 双帧融合去雾效果微弱
- 运动物体位移仅几个像素 → 前景检测和对齐都无意义
- 相当于在几乎相同的两张图上做融合 → 浪费计算

## 解决方案

用滑动缓冲区替代单个 `prev_dcp` 变量，Phase 3 从缓冲区取 `gap` 帧前的 DCP 结果作为"前一帧"：

```
帧0 ──→ DCP ──→ 进缓冲区
帧1 ──→ DCP ──→ 进缓冲区
...
帧14 ─→ DCP ──→ 进缓冲区  [0, 1, ..., 14]  15帧攒满
帧15 ─→ DCP ──→ Phase3(帧0, 帧15)  ← 和 0.5 秒前融合
帧16 ─→ DCP ──→ Phase3(帧1, 帧16)  ← 滑动窗口, 只保留最近 16 帧
```

## 代码改动

| 文件 | 改动 |
|------|------|
| `run_local.py` | 新增 `--frame-gap` 参数 (默认 1)；`prev_dcp` 变量替换为 `dcp_buffer` 列表（最大长度 `gap+1`） |

```python
# 之前
prev_dcp = None
if prev_dcp is not None:
    fused = layered_enhance(prev_dcp, dcp)

# 之后
dcp_buffer = []
if len(dcp_buffer) >= args.frame_gap:
    prev_input = dcp_buffer[-args.frame_gap]  # gap帧前
    fused = layered_enhance(prev_input, dcp)
dcp_buffer.append(dcp)
if len(dcp_buffer) > args.frame_gap + 1:
    dcp_buffer.pop(0)  # 只保留最近 gap+1 帧
```

## 测试结果

| 配置 | 帧间隔 (30fps) | 速度 | 说明 |
|------|---------------|------|------|
| `--frame-gap 1` | 33 ms | 相邻帧 | 高帧率下效果微弱 |
| `--frame-gap 15` | 0.50 秒 | 286 ms/帧 | **推荐** |

## 用法

```powershell
# 30fps 视频: 0.5 秒间隔 (推荐)
python run_local.py video.mp4 --frame-gap 15

# 60fps 视频: 0.5 秒间隔
python run_local.py video.mp4 --frame-gap 30

# 相邻帧 (默认)
python run_local.py video.mp4 --frame-gap 1
```

## 考量

- **前 `gap` 帧**: 缓冲区未满，跳过 Phase 3，直接输出
- **内存**: 只保留最近 `gap+1` 帧的 DCP 结果（每帧 ~2.8MB for 1280×720），`--frame-gap 30` 时约 87MB

## 二、自适应搜索范围 + 对齐失败分析

### 问题

前一节假设 frame_gap=15 (0.5s) 时车辆位移仍在 ±50px 内，但实际：

```
车辆 60km/h = 16.7 m/s → 0.5s 移动 8.3m
设图像分辨率 ~20 px/m → 位移约 166 px
当前 search_expand = ±50px → 只覆盖 ~15km/h
```

搜索框太小，车辆跑出搜索范围，模板匹配在没有正确答案的区域里猜测。

### 修复: 搜索范围随 frame_gap 自动缩放

```python
# 自动缩放公式
search_expand = max(50, frame_gap * 8)
# frame_gap=1  → ±50px
# frame_gap=15 → ±120px (覆盖 ~8px/帧 * 30fps)
```

| 文件 | 改动 |
|------|------|
| `run_local.py` | 新增 `--search-expand` 参数 (默认 0=自动)；`fg_params.search_expand` 按公式计算 |
| `alignment.py` | 匹配分数 <0.5 时打印 WARNING，建议增大搜索范围或减小 frame_gap |

### 用法

```powershell
# 自动缩放 (默认)
python run_local.py video.mp4 --frame-gap 15
# → search_expand = max(50, 15×8) = 120px

# 手动覆盖
python run_local.py video.mp4 --frame-gap 15 --search-expand 200
```

### 对齐失败的四种可能原因

| # | 原因 | 现象 | 方案 |
|---|------|------|------|
| 1 | 搜索框太小 | 低分，车辆在框外 | 自适应搜索范围 (已修) |
| 2 | 模板太小 | 小目标特征不够 | 扩大模板 (bbox + margin) |
| 3 | 雾削弱边缘 | pre-edge 和 cur-edge 形状不同 | 边缘图匹配 (见第三节) |
| 4 | 多辆车相似 | 匹配到另一辆车 | 位移约束 + 连续跟踪 |

---

## 三、边缘匹配优化方案 (Optimization E)

### 像素匹配的弱点

当前使用 `TM_CCOEFF_NORMED` 在原始 BGR 像素上做模板匹配。虽然归一化相关系数减去均值后抵抗"均匀亮度偏移"，但**雾不是均匀加亮的**：

```
浓雾区: 像素值被大幅抬高 (+100)
薄雾区: 像素值被小幅抬高 (+20)
       → 空间非均匀偏置，相关系数失效
```

### 边缘匹配原理

**核心直觉**: 不管雾多浓，物体的边缘位置不变。

```
prev (清晰):                          curr (有雾):
  路面:50  车窗:20  车身:80           路面:130  车窗:100  车身:160
    ░░░░░░░░░░████░░░░                   ░░░░░░░░░░████░░░░
         ██                                     ██        ← 边缘位置一样
             ██                                     ██
         ██                                     ██
  ↑ 每个像素值变了 ↑                    ↑ 但梯度极大值的位置不变 ↑
```

**数学解释**: 雾模型 `P_curr = P_prev × t(x) + A(1-t(x))`：

```
Gx = ∂P/∂x

prev: Gx = ∂(object)/∂x
curr: Gx = t(x) × ∂(object)/∂x + object × ∂t/∂x + A × ∂(1-t)/∂x

由于雾的透射率 t(x) 是空间缓变函数 (低频):
  ∂t/∂x ≈ 0,  ∂(1-t)/∂x ≈ 0

所以: Gx_curr ≈ t(x) × Gx_prev  ← 只差一个正的缩放因子

Canny 非极大值抑制 → 取梯度的局部极大值位置
→ t(x) 的缩放不影响极大值位置
→ 边缘位置完全一致 ✓
```

### 方案: 像素 + 边缘加权匹配

```
原始像素 TM (TM_CCOEFF_NORMED)
    │  score_pixel, loc_pixel
    │
    ├──→ 加权: α × score_pixel + (1-α) × score_edge
    │
    │  score_edge, loc_edge
边缘 TM  (Canny + TM_CCOEFF_NORMED)
    
    → 取加权最高分的位置 = best_loc
```

### 伪代码

```python
def align_with_edges(template_frame, target_frame, bbox, params):
    template_bgr = template_frame[bbox]
    search_bgr = target_frame[search_region]

    # 通道 1: 原始像素匹配
    score_pixel, loc_pixel = matchTemplate(search_bgr, template_bgr)

    # 通道 2: 边缘匹配
    t_gray = cv2.Canny(cv2.cvtColor(template_bgr, BGR2GRAY), 50, 150)
    s_gray = cv2.Canny(cv2.cvtColor(search_bgr, BGR2GRAY), 50, 150)
    score_edge, loc_edge = matchTemplate(s_gray, t_gray)

    # 加权融合 (边缘权重 0.4)
    if score_pixel * 0.6 + score_edge * 0.4 > ...
```

### 状态

已写入设计，待实现。预期效果：
- 雾浓度高 → 边缘匹配主导 (像素匹配不可靠)
- 雾浓度低 → 像素匹配主导 (边缘稀疏时信息不够)
- 两通道互补，任一失败另有一方兜底

### 测试验证 (picturePrev → pictureCurr, frame_gap=20, search_expand=160)

```
FG#1: (0,0,982,257)   displacement= (+0, +0)px  ← 天空区域, 静止
FG#2: (646,172)        displacement= (+0,-18)px  ← 轻微纵移
FG#3: (769,139)        displacement=(+40,+25)px  ← 明显运动
FG#4: (615,298)        displacement=(-11, -5)px  ← 微小位移
FG#5: (24,501)         displacement= (+0, -5)px  ← 几乎不动
FG#6: (99,201)         displacement=(-53,-18)px  ← 最大位移
```

边缘通道意见: FG#4 像素说 (155,154)，边缘说 (149,155) → 差距 6px。


## 四、细长物体对齐漂移分析与 saliency mask 方案

### 问题

路灯杆、电线杆等细长前景在连续帧中 "来回闪"，即使搜索范围足够。

### 根因

模板匹配对细长物体天然不敏感——矩形 bbox 内物体只占一小部分。

```
模板: 10×200 路灯杆
┌──────────┐
│░░░██░░░░░│  杆=2px宽 (20%), 天空=8px (80%)
│░░░██░░░░░│  TM_CCOEFF_NORMED 得分被天空像素主导
│   ...    │  → 杆左移/右移 5px, 天空仍完美匹配
│░░░██░░░░░│  → 得分差异极小 (<0.02)
└──────────┘  → 噪声就能让结果来回跳动 → 闪烁
```

### 解决: 显著性 mask 融合

思路: 矩形 bbox 内不是所有像素都融合，只有物体像素参与融合。

**你已有显著性图**——contour 检测时 `_detect_multi_contour` 已经计算了 `saliency_map`。直接用这个图作为融合 alpha mask:

```
矩形融合 (当前):                      Saliency mask 融合 (新):
┌──────────┐                         ┌──────────┐
│░░░██░░░░░│  全部像素参与            │000 11 000│  只融合杆 (saliency>阈值)
│░░░██░░░░░│  天空也融合              │000 11 000│  天空保留 bg 原值不变
│░░░██░░░░░│  → 天空闪烁             │000 11 000│  → 不闪烁
└──────────┘                         └──────────┘
```

杆本身即使有 1-2px 位置偏差，只融合杆像素的结果是微微模糊，而不是闪烁。
模糊比闪烁在视觉上可接受得多。

### 实现要点

- `detect_foreground` 返回时额外携带每个前景的显著性图
- `blend_multi_foregrounds` 接收 saliency maps，生成 per-pixel alpha
- saliency 图本身做小半径高斯模糊当羽化，天然过渡

### 状态

✅ 已实现。改动文件: `foreground_detector.py` (返回 saliency_masks), `fusion.py` (mask alpha融合), `layered_pipeline.py` (传递masks)

### 验证 (picturePrev)

```
FG1: mask [0.00,0.72] mean=0.129 ← 87%像素不参与融合(天空)
FG2: mask [0.02,0.62] mean=0.158
FG5: mask [0.01,0.66] mean=0.260 ← 路灯杆区域mask较高
```

---

## 五、搜索范围放大 + 低分过滤 + 诊断评估

### 诊断发现

对 `driving in rain2.mp4` 抽取 4 组帧对 (gap=20)，用 search_expand=50/100/200/300/500 逐前景测试:

1. **56% 前景在 se=50 时匹配被截断在搜索边界**，扩大搜索后找到真实位置
2. **最大位移达到 334px** — gap=20 (0.8s at 25fps) 的车辆运动远超预期
3. **细长物体匹配质量极差** — 路灯杆 (68×394px) score=0.277, 电线杆 (30×465px) score=0.302

### 修复

| 修复 | 实施 |
|------|------|
| 搜索范围公式 | `max(50, gap * 8)` → `max(50, gap * 15)` (gap=20→300px) |
| 低分过滤 | 原始 TM_CCOEFF_NORMED 分数 <0.4 跳过不融合 |
| 分数指标修正 | 从归一化 combined score 改回原始像素相关系数 (更准确反映匹配质量) |

涉及文件: `run_local.py`, `alignment.py`, `layered_pipeline.py`

### 评估结果 (4组帧对, 16前景)

```
搜索范围:    56% 匹配位置修正 (最大修正 281px)
低分过滤:    2/16 跳过 (均为细长杆: score 0.277, 0.302)
融合率:      14/16 (88%)

关键修正案例:
  0→20  FG2:  旧(+1,+2)   → 新(+200,-10)   修正 200px
  100→120 FG2: 旧(+0,+50)  → 新(+211,+74)   修正 211px
  500→520 FG1: 旧(-5,+2)   → 新(-109,+132)  修正 277px
```

### 自动化

用户只需设置 `--frame-gap`，search_expand 自动缩放:
```
gap=1  → ±50px   gap=10 → ±150px
gap=20 → ±300px  gap=30 → ±450px
```

score<0.4 自动跳过，无需参数。
