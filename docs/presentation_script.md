# Multi-Frame Video Enhancement for Adverse Driving Conditions

> Joint Presentation — ECE4512 Final Project | July 2026

---

## Slide 1: Title

**Multi-Frame Video Enhancement & Restoration**
*Dehazing, Glare Suppression, and Low-Light Enhancement*

Han Tingxin · Chen Tingjun
ECE4512 · 2026

---

## Slide 2: The Problem

**Driving videos suffer from multiple simultaneous degradations:**

| Condition | Damage | Duration |
|-----------|--------|----------|
| **Glare** | Local saturation, detail loss | 0.5–2s bursts |
| **Fog** | Global contrast loss, veiling | Persistent |
| **Rain** | Droplet noise, reflections | Intermittent |

**Why existing methods fail:**
- Single-frame (DCP, CLAHE): each addresses only ONE degradation
- Multi-frame: smooths haze but causes **ghosting** on moving objects

**Our solution:** 4-stage pipeline combining physical dehazing + foreground-aware multi-frame fusion + luminance enhancement.

---

## Slide 3: System Architecture

```
                  Input Video
                       │
        ┌──────────────┼──────────────┐
        ▼              ▼              │
  Phase 1           Phase 2          │
  Temporal Fog → ┐  DCP Dehaze → ┐   │
  Layer Est.    │   (He et al.)  │   │
                │                │   │
                ▼                ▼   │
           Phase 3: Adaptive Fusion   │
           (Motion-weighted blend)    │
                │                    │
                ▼                    │
           Phase 4: Enhancement       │
           (CLAHE+Unsharp+Gamma)      │
                │                    │
                ▼                    │
           Output Frame               │
```

**Design principle:** Each phase solves a specific sub-problem. Phase 1+2 handle fog; Phase 3 handles motion preservation; Phase 4 handles visibility.

---

## Slide 4: Data Flow — Per-Frame Processing

```
Frame(t-1)              Frame(t)
    │                      │
    ├── Phase 1 ───────────┤     Temporal fog layer estimation
    │   per-pixel running   │     Frame(t) - fog_layer = temporal dehazed
    │   minimum + decay     │
    │                      │
    ├── Phase 2 ───────────┤     DCP single-frame dehazing
    │   dark channel → A    │     I = J·t + A·(1-t) → recover J
    │   → transmission → J  │
    │                      │
    ├── Phase 3 ───────────┤     Motion-adaptive fusion
    │   |gray_curr-gray_prev|│    High-motion → temporal (preserve objects)
    │   → sigmoid → α       │    Low-motion → DCP (natural color)
    │                      │
    └── Phase 4 ───────────┘     Luminance-only enhancement
        Lab L channel:           CLAHE + Unsharp Mask + Gamma
        Motion-masked delta      a/b channels untouched → no color shift
```

---

## Slide 5: Phase 1 — Temporal Fog Layer Estimation

**Engineer:** Chen Tingjun | **File:** `frame_diff.py` (86 lines)

**Physical intuition:** Fog is slow-changing; moving objects are transient. The **long-term minimum** at each pixel equals the fog baseline.

```
Pixel history:  ██████░░██████░░░░██████
                  car   clear  car   clear
                 └─ fog ─┘└─ fog ─┘└─ fog ─┘

Fog layer ≈ running minimum across time
```

**Algorithm (per-pixel, O(1)):**

```python
if  frame[p] < fog_layer[p]:                    # Object darker than fog
    fog_layer[p] = frame[p]                    # → Instant update
else:                                          # Pixel brighter than fog
    fog_layer[p] = 0.90 × fog_layer[p]         # → Slow decay (10%/frame)
                 + 0.10 × frame[p]

dehazed[p] = frame[p] - fog_layer[p]           # Subtraction dehazing
```

**Warm-up:** First 15 frames = no output (fog layer converging).

**Parameters:** `window_size=15`, `decay=0.90` (controlled by `percentile=10`).

---

## Slide 6: Phase 1 — Visual Example

```
Car passing through a pixel:

Frame:   200 → 50 → 50 → 50 → 200 → 200 → 200
Fog:     200 → 50 → 50 → 50 →  65 →  78 →  89   (decays from 50 back to 200)
Dehazed:   0 →  0 →  0 →  0 → 135 → 122 → 111
          └── car blocks light ──┘ └── recovering ──┘
```

**Key properties:**
- Dark objects → instantly tracked (0 delay)
- Bright objects → slow recovery (10%/frame, ~10 frames to stabilize)
- No per-frame buffer storage needed (O(H×W) memory)
- Handles both fog addition (brightening) and fog removal (darkening)

**Limitation:** Objects stationary for >15 frames become part of fog layer.

---

## Slide 7: Phase 2 — Dark Channel Prior Dehazing

**Engineer:** Chen Tingjun | **File:** `dehaze.py` (192 lines)

**Reference:** He et al., "Single Image Haze Removal Using Dark Channel Prior," CVPR 2009.

**Atmospheric scattering model:**

$$I(x) = J(x) \cdot t(x) + A \cdot (1 - t(x))$$

| Symbol | Meaning |
|--------|---------|
| I(x) | Observed hazy image |
| J(x) | Scene radiance (what we want) |
| t(x) | Transmission (0 = fully blocked, 1 = perfectly clear) |
| A | Atmospheric light (global) |

---

## Slide 8: Phase 2 — Algorithm Steps

**Step 1: Dark Channel**

$$I^{dark}(x) = \min_{c \in \{R,G,B\}} \left( \min_{y \in \Omega(x)} I^c(y) \right)$$

For each pixel: minimum RGB value within a 15×15 patch. In haze-free images, dark channel ≈ 0 (shadows, dark objects). In hazy images, dark channel is elevated (airlight).

```python
min_channel = np.minimum(np.minimum(B, G), R)    # Per-pixel min across channels
dark = cv2.erode(min_channel, 15×15 kernel)      # Per-patch min
```

**Step 2: Atmospheric Light A**
Take top 0.1% brightest pixels in dark channel, average their original RGB values.

**Step 3: Transmission**

$$t(x) = 1 - \omega \cdot \min_c \left( \min_{y \in \Omega(x)} \frac{I^c(y)}{A^c} \right)$$

`ω = 0.95`: keep slight haze for natural look. Guided filter smooths transmission while preserving edges. Fast mode: compute at 1/4 resolution.

**Step 4: Recovery**

$$J(x) = \frac{I(x) - A}{\max(t(x), 0.1)} + A$$

---

## Slide 9: Phase 2 — Guided Filter & Fast Mode

**Why guided filter?** Raw transmission is blocky (15×15 patches). Guided filter uses original image as guide → smooth within objects, sharp at edges.

```
Before filtering:  ████░░░░████░░░░  (blocky from erosion)
After filtering:   ██████░░██████░░  (edge-aware smoothing)
```

**Fast mode** (`use_fast=True`):
- Compute transmission at 1/4 resolution
- Apply guided filter at reduced resolution
- Upsample back to full resolution
- **4–8× faster** with minimal quality loss

**Degradation strategy:**
- If `cv2.ximgproc.guidedFilter` unavailable → fallback to `bilateralFilter`

---

## Slide 10: Phase 3 — Foreground Fusion (Core Contribution)

**Engineer:** Han Tingxin | **Files:** `foreground_detector.py`, `alignment.py`, `fusion.py`

**Problem with Phase 1+2 fusion:** Simple per-pixel motion map → sigmoid blending. Moving objects still get temporal/DCP averaged → residual ghosting.

**Our solution:** Explicitly detect foreground objects → pixel-align them across frames → feather-blend.

```
Step 1: detect_foreground(prev_frame)
        → [(x1,y1,w1,h1), ...] + saliency masks

Step 2: fuse_background
        bg = prev × 0.6 + curr × 0.4  (FG regions excluded)

Step 3: align_foreground_template
        template = prev[bbox]
        search in curr[bbox ± search_expand]
        → best_loc via TM_CCOEFF_NORMED

Step 4: blend_multi_foregrounds
        fg_fused = prev_fg × 0.6 + aligned_curr × 0.4
        result = bg × (1-mask) + fg_fused × mask
```

---

## Slide 11: Phase 3 — Foreground Detection

**Default: contour method** (saliency + gradient)

```
BGR → Gray → CLAHE(2.0) → Gaussian Blur(3×3)
  → StaticSaliencyFineGrained        ← Center-surround contrast
  → Sobel Gradient (weight=0.3)      ← Edge enhancement
  → Otsu Threshold + bias offset     ← Binary segmentation
  → Morphological Close (9×9)        ← Connect fragments
  → findContours → Area filter(>80px) → Top-K
```

**Alternative methods:**
- **laplacian:** Laplacian variance + 7×7 grid → better for fog (texture-based)
- **saliency:** Saliency + 5×5 grid → coarse but fast
- **framediff:** Frame difference → pure motion detection
- **canny+hough:** Canny edges + HoughLinesP → lane lines, poles

**Configurable:** `max_foregrounds`, `thresh_bias`, `gradient_weight`, `morph_kernel`, `min_area`

---

## Slide 12: Phase 3 — Template Matching Alignment

**Core:** `cv2.matchTemplate` with `TM_CCOEFF_NORMED`

$$score = \frac{\sum(T - \overline{T})(S - \overline{S})}{\sqrt{\sum(T - \overline{T})^2 \cdot \sum(S - \overline{S})^2}}$$

Normalized cross-correlation, range [-1, 1]. Invariant to global brightness shifts.

**Search strategy:**
```
search_region = curr[bbox ± search_expand]
for each position: compute correlation with template
return position with maximum score
```

**Enhancements:**
- **Saliency mask neutralization:** low-saliency pixels → template mean (zero contribution)
- **Multi-scale:** score <0.4 triggers 0.6×/1.4× scale retry
- **Quality guard:** score <0.4 → SKIP, 0.4–0.5 → WEAK, ≥0.5 → OK

---

## Slide 13: Phase 3 — Feather Blending

**Two-stage approach prevents ghosting:**

```
Stage 1: Background (fuse_background mode)
  bg = curr × 0.4 + prev × 0.6
  FG regions excluded (kept as curr, not averaged)

Stage 2: Foreground overlay (per FG, largest first)
  prev_fg = clear object from prev frame
  curr_fg = matched region from curr frame
  fg_fused = prev_fg × 0.6 + curr_fg × 0.4

  mask: center=1, edge 3px Gaussian decay
  result = bg × (1−mask) + fg_fused × mask
```

**Feather mask visualization:**
```
┌─────────────────┐
│ ░░░░░░░░░░░░░░░ │  ← 3px edge: smooth transition (Gaussian)
│ ░░░██████████░░░ │
│ ░░░██████████░░░ │  ← center: full replacement (weight=1)
│ ░░░██████████░░░ │
│ ░░░░░░░░░░░░░░░ │  ← 3px edge: smooth transition
└─────────────────┘
```

---

## Slide 14: Phase 4 — Luminance Enhancement

**Engineer:** Chen Tingjun | **File:** `enhance.py` (221 lines)

**Key insight:** Operate ONLY on the **L channel** of Lab color space. a/b (chroma) channels untouched → zero color shift.

```
BGR → Lab → split into (L, a, b)
                 │
                 ▼
         L: CLAHE (clip=2.0, 8×8 grid)
         L: Unsharp Mask (σ=1.0, strength=0.8)
         L: Adaptive Gamma (γ = 1.4 − 0.8×local_mean)
                 │
                 ▼
         delta = L_enhanced − L_fused
         L_out = L_fused + delta × motion_mask  ← only moving regions get enhancement
                 │
                 ▼
         merge(L_out, a, b) → Lab → BGR
```

**Adaptive gamma:** Dark regions (local_mean low) → γ ≈ 1.4 (brighten more). Bright regions → γ ≈ 0.6 (darken slightly). Content-adaptive.

---

## Slide 15: Phase 4 — Motion Mask & Color Restoration

**Motion-adaptive enhancement:**
- **High-motion** (vehicles, pedestrians): full enhancement applied → better visibility
- **Low-motion** (sky, distant background): no enhancement → natural colors preserved
- Mask dilated + boosted (×1.5) for smooth transition at motion boundaries

**Color restoration** (`restore_natural_colors`):

DCP recovers colors strongly in hazy regions, sometimes over-saturating. Fix:
```
fog_weight = sqrt(V_norm × S_inv_norm)     ← hazy = bright + low saturation
enhanced_S = (1 − fog_weight) × enhanced_S + fog_weight × original_S
```
Hazy regions → desaturated toward original; clear regions → keep enhanced colors.

---

## Slide 16: Scene-Adaptive System

**Engineer:** Han Tingxin | **Files:** `scene_analyzer.py`, `auto_params.py`

Analyzes scene every 15 frames; EMA smoothing; applies 4 presets.

| Index | Method | Threshold |
|-------|--------|-----------|
| **Glare** | 32×32 block local contrast (<15 std) | >0.80 |
| **Fog** | Dark channel mean ×0.5 + contrast loss ×0.5 | >0.45 |
| **Rain** | Canny edge density ×0.3 + optical flow spots ×0.4 | >0.30 |

**Parameter presets:**

| Scene | Gap | Canny | Hold-Skip | Fuse-BG | Bias | fw_clear |
|-------|-----|-------|-----------|---------|------|----------|
| Glare | 60 | False | True | True | 0.09 | 0.8 |
| Fog | 20 | True | False | False | 0.05 | 0.6 |
| Rain | 10 | False | True | False | 0.15 | 0.6 |
| Clear | user | — | — | — | — | — |

**Activation on glare.mp4:** Frame 105 (3.5s), persists to end (29.5s).

---

## Slide 17: Experiments — Glare

**Controlled variable study on glare.mp4 (884 frames, 30fps), Frame 400:**

| Factor | Config | FGs | avg_score | Result |
|--------|--------|-----|-----------|--------|
| **gap** | 15 | 5 | **0.819** | ★ Best |
| | 30 | 5 | 0.678 | |
| | 60 | 5 | 0.346 | Degraded |
| **canny** | ON | **9** | **0.887** | ★ +80% FGs |
| | OFF | 5 | 0.678 | |
| **auto** | ON | 6 | 0.828 | Near-optimal |

**Scene classification timeline:**
| Frame | Time | Scene | Glare Index |
|-------|------|-------|-------------|
| 45 | 1.5s | clear | 0.581 |
| 90 | 3.0s | clear | 0.785 |
| **105** | **3.5s** | **glare** | **0.817** |
| 600 | 20.0s | glare | 0.894 |

---

## Slide 18: Experiments — Rain & fog

**Rain video** (driving in rain2.mp4, 1920×1080):

| Gap | FGs | avg_score | SKIP |
|-----|-----|-----------|------|
| 15 | 10 | 0.430 | 6 |
| 30 | 10 | 0.404 | 6 |
| 60 | 10 | 0.376 | 6 |

Rain causes low alignment scores — droplet noise disrupts template matching. Classified as fog (veiling + low contrast).

**Cross-video comparison (gap=30):**

| Video | Scene | FGs | avg_score |
|-------|-------|-----|-----------|
| glare.mp4 | Glare | 6 | 0.828 (auto) |
| glare2.mp4 | Glare (short) | 4 | 0.748 |
| rain2.mp4 | Fog (classified) | 10 | 0.404 |

---

## Slide 19: Ablation — Phase Contributions

**Which phases matter for which condition?**

| Condition | Phase 1 | Phase 2 | Phase 3 | Phase 4 | Best Combo |
|-----------|---------|---------|---------|---------|------------|
| Glare | — | ✓ | ✓✓✓ | ✓ | 3 + auto |
| Fog | ✓✓ | ✓✓✓ | ✓ | ✓ | 1+2+3 |
| Rain | — | — | ✓✓ | ✓ | 3 + auto |
| Clear/night | — | — | — | ✓✓ | 2+4 |

- **Phase 1** excels at persistent fog (maintains per-pixel baseline)
- **Phase 2** is the workhorse for haze removal (physics-based)
- **Phase 3** shines at glare + motion preservation (object-aware)
- **Phase 4** universally improves visibility (safe to always enable)

---

## Slide 20: Achievements

| # | Contribution | By |
|---|-------------|-----|
| 1 | **Temporal Fog Layer** — running-minimum O(1) estimator | Chen |
| 2 | **DCP Dehazing** — dark channel prior + guided filter + fast mode | Chen |
| 3 | **Phase 3 Pipeline** — foreground detection → alignment → feather blend | Han |
| 4 | **4 Detection Methods** — contour, laplacian, saliency, framediff + canny | Han |
| 5 | **Luminance Enhancement** — CLAHE + Unsharp + Gamma (Lab, a/b untouched) | Chen |
| 6 | **Scene Adaptivity** — real-time 3-index detection + 4 presets | Han |
| 7 | **Diagnostic Tools** — test_fusion.py, batch_test.py, --show-log | Han |

---

## Slide 21: Full Parameter Reference

| Phase | Parameter | Default | Purpose |
|-------|-----------|---------|---------|
| P1 | `--window` | 15 | Fog window size |
| P1 | `--percentile` | 10.0 | Decay control |
| P2 | `--omega` | 0.95 | Dehazing strength |
| **P3** | `--fg-method` | contour | Detection algorithm |
| **P3** | `--fg-max` | 15 | Max foregrounds |
| **P3** | `--bias` | 0.10 | Threshold bias |
| **P3** | `--frame-gap` | 30 | Frame interval |
| **P3** | `--canny` | OFF | Canny+Hough |
| **P3** | `--hold-skip` | OFF | Low-score keep |
| **P3** | `--fuse-bg` | OFF | BG blending |
| **P3** | `--fw-clear/foggy` | 0.6/0.4 | Fusion weights |
| **P3** | `--auto` | OFF | Scene adaptation |
| P4 | `--clahe` / `--sharpen` | 2.0/0.8 | Enhancement |

---

## Slide 22: Usage Examples

```bash
# Glare video — auto mode
python run_local.py video.mp4 --phases 3 --auto

# Fog video — full pipeline
python run_local.py video.mp4 --phases 1,2,3,4 --auto

# Rain video
python run_local.py video.mp4 --phases 3 --auto

# Single-frame only (no multi-frame fusion)
python run_local.py video.mp4 --phases 2,4

# Diagnostic test
python backend/test_fusion.py video.mp4 400 --auto --gap 30
```

**Repository:** github.com/Hantingwithoutheart/multi_frame_dahazing

---

## Slide 23: Limitations & Future Work

**Current limitations:**
1. Template matching fails on nearly-static scenes (frame diff <40 gray levels)
2. Glare detection needs ~30 EMA cycles to stabilize on short videos
3. Gap switching causes ~60-frame blank period during buffer refill
4. Rain classification unreliable at 1080p (droplets too small for OF)
5. No quantitative metrics (pending NIQE/BRISQUE evaluation)

**Future directions:**
1. Frame-difference based glare region detection (replace saliency)
2. Optical flow + template matching two-stage alignment
3. Mixed-scene weighted interpolation (replace hard classification)
4. GPU acceleration for real-time deployment
5. Standard dataset evaluation (DAWN, KITTI)

---

## Slide 24: Thank You

**Multi-Frame Video Enhancement for Adverse Driving Conditions**

- 4-stage pipeline: fog estimation → DCP → foreground fusion → enhancement
- Foreground-aware layered blending eliminates ghosting
- Scene-adaptive parameter tuning for glare/fog/rain
- Fully integrated with fog-drive-enhancer

**Questions?**
