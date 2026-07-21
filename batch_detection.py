"""
批量下游感知效果检测工具
========================
基于 YOLOv8n + Hough 车道线检测, 对比不同增强管线处理后的视频效果。

依赖安装: pip install ultralytics opencv-python numpy pandas

用法: python batch_detection.py

检测目标 (3+1 类):
  Vehicle:   car(2) + motorcycle(3) + bus(5) + truck(7)
  Traffic:   traffic light(9) + stop sign(13)
  Person:    person(0)
  Lane:      HoughLinesP 车道线数 (Canny+HoughLinesP)
"""

import cv2
import numpy as np
import pandas as pd
import os
from pathlib import Path
from collections import defaultdict

# ── 配置 ────────────────────────────────────────────

VIDEO_DIR = Path(__file__).parent / "data" / "videos"
OUTPUT_DIR = Path(__file__).parent / "data" / "detection_output"
DETECT_EVERY = 15          # 每 N 帧检测一次
CONF_THRESH = 0.3          # 置信度阈值

# COCO 类别映射
CLASS_GROUPS = {
    'Vehicle': [2, 3, 5, 7],      # car, motorcycle, bus, truck
    'Traffic': [9, 13],            # traffic light, stop sign
    'Person':  [0],                # person
}
COLORS = {
    'Vehicle': (0, 0, 255),       # 红 BGR
    'Traffic': (255, 0, 0),       # 蓝
    'Person':  (0, 255, 0),       # 绿
}

# 管线映射: 文件名关键字 → 分组标签
PIPELINE_MAP = {
    '_full':  'pipeline_full',
    '_124':   'pipeline_124',
}
# 场景映射: 目录名 → 标签
SCENE_MAP = {
    'fog':    'Fog',
    'glare':  'Glare',
    'rain':   'Rain',
}


# ── 车道线检测 ──────────────────────────────────────

def detect_lanes(gray):
    """Canny + HoughLinesP 车道线检测, 只保留近垂直的长线段"""
    edges = cv2.Canny(gray, 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=50,
                             minLineLength=60, maxLineGap=30)
    if lines is None:
        return 0
    # 过滤: 只保留角度 >45° 的线 (近垂直车道线)
    valid = 0
    for line in lines:
        x1, y1, x2, y2 = line[0]
        angle = abs(np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi)
        if angle > 45:  # 近垂直
            valid += 1
    return valid


def draw_lanes(img, gray):
    """绘制检测到的车道线 (紫色=垂直长线, 青色=短/水平线)"""
    edges = cv2.Canny(gray, 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=50,
                             minLineLength=60, maxLineGap=30)
    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            angle = abs(np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi)
            color = (255, 0, 255) if angle > 45 else (255, 255, 0)  # 紫=有效, 青=过滤
            cv2.line(img, (x1, y1), (x2, y2), color, 1)
    return img


# ── 工具 ────────────────────────────────────────────

def load_model():
    """加载 YOLOv8n (首次自动下载)"""
    from ultralytics import YOLO
    print("Loading YOLOv8n ...")
    model = YOLO("yolov8n.pt")
    return model


def get_pipeline_label(filename):
    """从文件名推断管线类型"""
    name = os.path.splitext(filename)[0]
    for key, label in PIPELINE_MAP.items():
        if key in name:
            return label
    # 不含 _full 或 _124 = original
    return 'original'


def process_single_video(model, video_path, scene, pipeline, output_root):
    """
    处理单个视频: 每 15 帧检测, 保存标注图, 返回检测数据行。
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"  [SKIP] Cannot open: {video_path}")
        return []

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_name = video_path.stem
    img_dir = output_root / scene / video_name
    img_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for fidx in range(0, total, DETECT_EVERY):
        cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ok, frame = cap.read()
        if not ok:
            break

        # YOLO 推理
        results = model(frame, verbose=False)[0]
        boxes = results.boxes
        ann_frame = frame.copy()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        counts = defaultdict(int)
        confs = []

        if boxes is not None and len(boxes) > 0:
            cls_ids = boxes.cls.cpu().numpy().astype(int)
            confs_list = boxes.conf.cpu().numpy()
            xyxy = boxes.xyxy.cpu().numpy().astype(int)

            for cls_id, conf, (x1, y1, x2, y2) in zip(cls_ids, confs_list, xyxy):
                if conf < CONF_THRESH:
                    continue
                # 判断属于哪个组
                group = None
                for gname, gids in CLASS_GROUPS.items():
                    if cls_id in gids:
                        group = gname
                        break
                if group is None:
                    continue

                counts[group] += 1
                confs.append(conf)

                # 画框
                color = COLORS[group]
                cv2.rectangle(ann_frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(ann_frame, f"{group} {conf:.2f}",
                            (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX,
                            0.45, color, 1)

        # 车道线检测
        lane_count = detect_lanes(gray)
        ann_frame = draw_lanes(ann_frame, gray)

        # 保存标注图
        out_path = img_dir / f"frame_{fidx:06d}.jpg"
        cv2.imwrite(str(out_path), ann_frame)

        # 记录数据行
        row = {
            'scene': scene,
            'pipeline': pipeline,
            'frame_id': fidx,
            'vehicle_count': counts.get('Vehicle', 0),
            'traffic_count': counts.get('Traffic', 0),
            'person_count': counts.get('Person', 0),
            'lane_count': lane_count,
            'total_objects': sum(counts.values()),
            'avg_confidence': round(np.mean(confs), 3) if confs else 0.0,
        }
        rows.append(row)

        if (fidx // DETECT_EVERY + 1) % 20 == 0:
            print(f"    {fidx}/{total} frames processed")

    cap.release()
    return rows


# ── 主入口 ──────────────────────────────────────────

def main():
    model = load_model()

    # 扫描目录
    all_rows = []
    for scene_dir_name in sorted(os.listdir(VIDEO_DIR)):
        scene_path = VIDEO_DIR / scene_dir_name
        if not scene_path.is_dir():
            continue
        scene = SCENE_MAP.get(scene_dir_name.lower(), scene_dir_name)

        for video_file in sorted(scene_path.iterdir()):
            if not video_file.suffix.lower() in ('.mp4', '.avi', '.mov'):
                continue
            pipeline = get_pipeline_label(video_file.name)
            print(f"\n[{scene}] [{pipeline}] {video_file.name}")

            rows = process_single_video(model, video_file, scene, pipeline, OUTPUT_DIR)
            all_rows.extend(rows)
            print(f"  -> {len(rows)} detection frames")

    # 保存 CSV
    if all_rows:
        df = pd.DataFrame(all_rows)
        csv_path = OUTPUT_DIR / "detection_results.csv"
        df.to_csv(csv_path, index=False)
        print(f"\n[SAVED] {csv_path} ({len(df)} rows)")

        # 汇总表
        print("\n" + "=" * 70)
        print("Summary: Average Objects per Frame")
        print("=" * 70)
        print(f"{'Scene':>8s}  {'Pipeline':>15s}  {'Vehic':>6s}  {'Traff':>6s}  "
              f"{'Pers':>5s}  {'Lane':>6s}  {'Total':>6s}  {'Conf':>6s}  {'Frames':>7s}")
        print("-" * 78)

        for scene in ['Fog', 'Glare', 'Rain']:
            for pl in ['original', 'pipeline_124', 'pipeline_full']:
                sub = df[(df['scene'] == scene) & (df['pipeline'] == pl)]
                if len(sub) == 0:
                    continue
                v = sub['vehicle_count'].mean()
                t = sub['traffic_count'].mean()
                p = sub['person_count'].mean()
                ln = sub['lane_count'].mean()
                tot = sub['total_objects'].mean()
                c = sub['avg_confidence'].mean()
                n = len(sub)
                print(f"{scene:>8s}  {pl:>15s}  {v:6.2f}  {t:6.2f}  "
                      f"{p:5.2f}  {ln:6.1f}  {tot:6.2f}  {c:6.3f}  {n:7d}")

    print("\nDone.")


if __name__ == "__main__":
    main()
