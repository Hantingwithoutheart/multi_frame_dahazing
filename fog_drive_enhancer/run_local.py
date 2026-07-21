"""
本地直跑脚本 —— 跳过 Web 界面，直接处理视频
=============================================
用法:
    python run_local.py <视频路径> [--output 输出路径]

示例:
    python run_local.py text_example.mp4
    python run_local.py sample/my_foggy_video.mp4 --output result.mp4
    python .\fog_drive_enhancer\run_local.py '.\samples\driving in rain2.mp4' --phases 3  --frame-gap 15
    python .\fog_drive_enhancer\run_local.py '.\samples\glare.mp4' --phases 3  --auto 
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

# 把 backend 加入 import 路径
sys.path.insert(0, str(Path(__file__).resolve().parent / "backend"))

from algorithms import (
    TemporalFogEstimator, dehaze, enhance_frame,
    layered_enhance, ForegroundParams,
    SceneAnalyzer, apply_scene_preset,
)


def main():
    _d = ForegroundParams()  # 默认值来源

    parser = argparse.ArgumentParser(description="雾天视频去雾增强 - 本地直跑")
    parser.add_argument("input", help="输入视频路径")
    parser.add_argument("--output", "-o", default=None,
                        help="输出路径 (默认: sample/output/<输入文件名>_enhanced.mp4)")
    parser.add_argument("--omega", type=float, default=0.95, help="去雾强度 (默认 0.95)")
    parser.add_argument("--clahe", type=float, default=2.0, help="CLAHE 对比度 (默认 2.0)")
    parser.add_argument("--sharpen", type=float, default=0.8, help="锐化强度 (默认 0.8)")
    parser.add_argument("--window", type=int, default=15, help="时域窗口 (默认 15)")
    parser.add_argument("--percentile", type=float, default=10.0, help="雾层分位数 (默认 10)")

    # Phase 3 前景分层融合参数 (默认值来自 fg_params.py)
    parser.add_argument("--fg-method", default=_d.method,
                        choices=["contour","laplacian","saliency","framediff"])
    parser.add_argument("--fg-max", type=int, default=_d.max_foregrounds)
    parser.add_argument("--fg-bias", type=float, default=_d.thresh_bias)
    parser.add_argument("--frame-gap", type=int, default=30,
                        help="Phase 3 融合帧间隔")
    parser.add_argument("--search-expand", type=int, default=0,
                        help="模板匹配搜索扩展像素 (0=自动: max(50,gap*15))")
    parser.add_argument("--phases", default="1,2,3,4",
                        help="启用的管线阶段 (1=雾层 2=DCP 3=融合 4=增强)")
    parser.add_argument("--no-compare", action="store_true",
                        help="禁用对比模式")
    parser.add_argument("--show-log", action="store_true",
                        help="每帧叠加前景框+融合参数信息")
    parser.add_argument("--canny", action="store_true")
    parser.add_argument("--adaptive", action="store_true")
    parser.add_argument("--hold-skip", action="store_true")
    parser.add_argument("--fuse-bg", action="store_true")
    parser.add_argument("--auto", action="store_true",
                        help="场景自适应参数")
    args = parser.parse_args()

    # ---- 路径处理 ----
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"[ERROR] 文件不存在: {input_path}")
        sys.exit(1)

    if args.output:
        output_path = Path(args.output)
    else:
        output_dir = Path(__file__).resolve().parent / "sample" / "output"
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / f"{input_path.stem}_enhanced.mp4"

    # ---- 读取视频信息 ----
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        print(f"[ERROR] 无法打开视频: {input_path}")
        sys.exit(1)

    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # 解析启用的阶段
    phases = set(int(p.strip()) for p in args.phases.split(",") if p.strip())
    if not phases or not phases.issubset({1, 2, 3, 4}):
        print(f"[ERROR] --phases 必须是 1,2,3,4 的子集, 收到: {args.phases}")
        sys.exit(1)

    # 搜索范围: 手动指定 或 自动按 frame_gap 缩放
    search_expand = args.search_expand if args.search_expand > 0 \
                    else max(50, args.frame_gap * 15)

    fg_params = ForegroundParams(
        method=args.fg_method,
        max_foregrounds=args.fg_max,
        thresh_bias=args.fg_bias,
        search_expand=search_expand,
        use_canny_fg=args.canny,
        use_adaptive_thresh=args.adaptive,
        hold_skip=args.hold_skip,
        fuse_background=args.fuse_bg,
        show_log=args.show_log,
    ) if 3 in phases else None

    print(f"输入: {input_path}")
    print(f"分辨率: {width}×{height}  |  FPS: {fps:.2f}  |  总帧数: {total}")
    gap_sec = args.frame_gap / fps if fps > 0 else 0
    print(f"阶段: {sorted(phases)}  "
          f"(1=时域雾层 2=DCP 3=前景融合 4=增强)")
    if 3 in phases:
        print(f"Phase3 帧间隔: {args.frame_gap} 帧 ({gap_sec:.2f} 秒)")
        print(f"Phase3 搜索范围: +/-{search_expand}px")
    print(f"参数: omega={args.omega}, clahe={args.clahe}, sharpen={args.sharpen}")
    if fg_params:
        print(f"Phase3: {fg_params.method} max_fg={args.fg_max} bias={args.fg_bias}")
    if args.auto and fg_params:
        print(f"[AUTO] 场景自适应已启用, 每15帧分析一次")
    print(f"输出: {output_path}")
    print("=" * 60)

    # ---- 初始化 ----
    fog_estimator = TemporalFogEstimator(
        window_size=args.window, percentile=args.percentile)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out_h = height * 2 + 20 if not args.no_compare else height
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, out_h))

    analyzer = SceneAnalyzer() if args.auto and fg_params else None
    current_gap = args.frame_gap
    pending_gap = None
    auto_scene = ''     # 持久化的场景标识

    prev_frame = None
    dcp_buffer = []       # 存最近 N 帧的 DCP 结果
    t_start = time.time()

    # ---- 逐帧处理 ----
    for idx in range(total):
        ret, frame = cap.read()
        if not ret:
            break

        pipeline_output = frame  # 原始帧作为管线起点

        # ── Phase 1: 时域雾层 ──
        if 1 in phases:
            temporal = fog_estimator.update(frame)

        # ── Phase 2: DCP 去雾 ──
        if 2 in phases:
            pipeline_output = dehaze(frame, omega=args.omega, use_fast=True)

        # ── Phase 3: 前景分层融合 ──
        if 3 in phases and len(dcp_buffer) >= current_gap and pending_gap is None:
            g = min(current_gap, len(dcp_buffer))
            prev_input = dcp_buffer[-g]
            curr_input = pipeline_output if 2 in phases else frame

            # 场景自适应分析 (每15帧)
            if analyzer and idx % 15 == 0 and prev_frame is not None:
                info = analyzer.analyze(frame, prev_frame)
                _, new_gap = apply_scene_preset(fg_params, info, args.frame_gap)
                auto_scene = info.get('scene', '')
                if new_gap > current_gap and len(dcp_buffer) < new_gap:
                    pending_gap = new_gap
                    if idx % 75 == 0:
                        print(f"  [AUTO] pending gap={new_gap}, "
                              f"filling buffer ({len(dcp_buffer)}/{new_gap})")
                elif new_gap != current_gap and len(dcp_buffer) >= new_gap:
                    current_gap = new_gap
                    pending_gap = None
                    if idx % 75 == 0:
                        print(f"  [AUTO] gap switched to {current_gap}")
                if idx % 75 == 0:
                    print(f"  [AUTO] scene={auto_scene} "
                          f"glare={info['glare']:.2f} fog={info['fog']:.2f}")

            if fg_params:
                fg_params._scene = auto_scene
                fg_params._gap = current_gap

            # auto 模式下非 glare 场景跳过 Phase 3
            if analyzer and auto_scene and auto_scene != 'glare':
                pipeline_output = curr_input
            else:
                pipeline_output = layered_enhance(prev_input, curr_input,
                                                   params=fg_params)

        # ── Phase 4: 增强 ──
        if 4 in phases:
            if prev_frame is not None and fog_estimator.is_ready():
                pipeline_output = enhance_frame(
                    current_frame=frame,
                    previous_frame=prev_frame,
                    temporal_frame=temporal if 1 in phases else frame,
                    dcp_frame=pipeline_output,
                    clahe_clip=args.clahe,
                    sharpen_sigma=1.0,
                    sharpen_strength=args.sharpen,
                )

        if not args.no_compare:
            # 上下拼接: 原图(副本) | 分隔线 | 处理结果, 不污染原始 frame
            original = frame.copy()
            enhanced = pipeline_output.copy()
            sep = np.full((20, width, 3), 128, dtype=np.uint8)  # 灰色分隔线
            cv2.putText(original, "Original", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.putText(enhanced, "Enhanced", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            stacked = np.vstack([original, sep, enhanced])
            writer.write(stacked)
        else:
            writer.write(pipeline_output)
        prev_frame = frame.copy()
        dcp_buffer.append(pipeline_output if 2 in phases else frame)
        # 缓冲区管理
        if pending_gap is not None and len(dcp_buffer) >= pending_gap:
            current_gap = pending_gap
            pending_gap = None
            print(f"  [AUTO] gap now {current_gap}, Phase3 resumed")
        elif pending_gap is not None:
            pass  # 正在填充, 不pop
        else:
            while len(dcp_buffer) > current_gap + 1:
                dcp_buffer.pop(0)

        # 进度条
        pct = (idx + 1) / total * 100
        n = int(pct / 2)
        bar = "#" * n + "-" * (50 - n)
        elapsed = time.time() - t_start
        eta = (elapsed / (idx + 1)) * (total - idx - 1) if idx > 0 else 0
        msg = f"\r[{bar}] {pct:.1f}%  {idx+1}/{total}  ETA: {eta:.0f}s  "
        print(msg, end="", flush=True)

    # ---- 收尾 ----
    cap.release()
    writer.release()
    elapsed = time.time() - t_start
    print(f"\n{'=' * 60}")
    print(f"[DONE] 耗时: {elapsed:.1f}s  "
          f"平均: {elapsed/total*1000:.0f}ms/帧")
    print(f"输出: {output_path}")


if __name__ == "__main__":
    main()
