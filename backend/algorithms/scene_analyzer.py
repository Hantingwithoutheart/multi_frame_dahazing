"""
场景特征提取
============
从单帧/帧对中提取 glare/fog/rain 指数，EMA 平滑后判定场景类型。
"""

import cv2
import numpy as np


class SceneAnalyzer:
    """场景分析器 — 每 N 帧调用一次 analyze()。"""

    def __init__(self):
        self.glare_ema = 0.0
        self.fog_ema = 0.0
        self.rain_ema = 0.0
        self._calls = 0

    def analyze_raw(self, frame, prev_frame=None):
        """返回原始分数 (无EMA), 用于单帧诊断。"""
        return {
            'glare_raw': self._glare_score(frame),
            'fog_raw': self._fog_score(frame),
            'rain_raw': self._rain_score(frame, prev_frame),
        }

    def analyze(self, frame, prev_frame=None):
        """
        输入: 当前帧 (BGR), 前一帧 (BGR, 可选)
        输出: {'glare':float, 'fog':float, 'rain':float, 'scene':str}
        """
        # 1. 原始分数
        glare_raw = self._glare_score(frame)
        fog_raw = self._fog_score(frame)
        rain_raw = self._rain_score(frame, prev_frame)

        # 2. EMA 平滑 (前30次快速响应, 之后稳定)
        self._calls += 1
        alpha = 0.3 if self._calls < 30 else 0.1
        self.glare_ema = (1 - alpha) * self.glare_ema + alpha * glare_raw
        self.fog_ema = (1 - alpha) * self.fog_ema + alpha * fog_raw
        self.rain_ema = (1 - alpha) * self.rain_ema + alpha * rain_raw

        # 3. 判定场景
        scene = self._classify(self.glare_ema, self.fog_ema, self.rain_ema)

        return {
            'glare': round(self.glare_ema, 3),
            'fog': round(self.fog_ema, 3),
            'rain': round(self.rain_ema, 3),
            'scene': scene,
        }

    # ── 各指数计算 ──

    def _glare_score(self, frame):
        """Glare 指数: 局部低对比度块占比 (散射光抹平细节)。"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        self._brightness = hsv[:, :, 2].mean()  # 存V均值用于分类判定
        h, w = gray.shape
        bs = 32
        low = 0
        total = 0
        for y in range(0, h - bs, bs):
            for x in range(0, w - bs, bs):
                if gray[y:y + bs, x:x + bs].std() < 15:
                    low += 1
                total += 1
        return low / max(total, 1)

    def _fog_score(self, frame):
        """雾指数: 暗通道高 + 全局低对比度。"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        dark = cv2.erode(gray, np.ones((15, 15), np.uint8))
        dc_mean = dark.mean() / 255.0
        contrast = max(0, 1.0 - gray.std() / 128.0)
        return dc_mean * 0.5 + contrast * 0.5

    def _rain_score(self, frame, prev_frame):
        """雨指数: 高频边缘 + 细小运动斑点。"""
        if prev_frame is None:
            return 0.0

        gray_c = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray_p = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)

        # 边缘密度
        edges = cv2.Canny(gray_c, 50, 150)
        edge_density = edges.sum() / (edges.size * 255)

        # 光流斑点
        flow = cv2.calcOpticalFlowFarneback(
            gray_p, gray_c, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
        spot = mag.var() / (mag.mean() + 1e-8)

        return edge_density * 0.3 + min(spot / 50.0, 1.0) * 0.4

    # ── 判定 ──

    def _classify(self, glare, fog, rain):
        if glare > 0.80 and self._brightness < 120:
            return 'glare'
        elif fog > 0.45:
            return 'fog'
        elif rain > 0.30:
            return 'rain'
        else:
            return 'clear'
