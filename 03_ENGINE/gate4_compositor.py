"""Gate 4 — Hybrid Level A/B/C/D Cinema Compositor (`03_ENGINE/gate4_compositor.py`).

Supports both 16:9 (`factory169`) and 9:16 (`factory916`) canvases via channel_config.json,
including Smart Focal-Tracking Vertical Reframe (`reframe_x: [x0, x1]`) for 16:9 -> 9:16
conversion without losing subjects, sliding-window memory loading, Level B/C VFX,
Level D AI Video I2V + Face-Lock clips, Boxless BeVietnamPro Subtitles, TikTok/Shorts Safe Zones,
and mandatory [AOV Fan-Made] watermark & non-commercial Outro disclaimer card.
"""
from __future__ import annotations

import math
import subprocess
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from core import CAST_PATH, FFMPEG, Episode, find_font, load_json


def _smoothstep(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return x * x * (3.0 - 2.0 * x)


def _fit_height_or_cover(bgr: np.ndarray, w: int, h: int, extra: float = 1.0) -> np.ndarray:
    """Scale preserving full aspect ratio so both dims >= target*extra (preserves full width for 16:9->9:16 panning!)."""
    ih, iw = bgr.shape[:2]
    tw, th = int(round(w * extra)), int(round(h * extra))
    sc = max(tw / iw, th / ih)
    nw, nh = int(round(iw * sc)), int(round(ih * sc))
    return cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LANCZOS4)


def _unsharp(bgr: np.ndarray, amt: float = 0.28) -> np.ndarray:
    return cv2.addWeighted(bgr, 1.0 + amt, cv2.GaussianBlur(bgr, (0, 0), 1.3), -amt, 0)


def _crop_cam(big: np.ndarray, w: int, h: int, scale: float, px: float = 0.5, py: float = 0.5) -> np.ndarray:
    """Subpixel-smooth viewport crop at (px, py) in [0..1] across available overscan width & height."""
    bh, bw = big.shape[:2]
    cw, ch = w / scale, h / scale
    # Clamp focal center so viewport stays strictly inside image bounds
    cx = max(0.0, min(bw - cw, bw * px - cw * 0.5))
    cy = max(0.0, min(bh - ch, bh * py - ch * 0.5))
    M = np.array([[scale, 0.0, -cx * scale], [0.0, scale, -cy * scale]], dtype=np.float32)
    return cv2.warpAffine(big, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)


def _mood(bgr: np.ndarray, mood: str) -> np.ndarray:
    f = bgr.astype(np.float32)
    if mood == "flashback":
        f[:, :, 0] *= 0.88
        f[:, :, 1] *= 1.04
        f[:, :, 2] *= 1.10
        f += np.array([2.0, 5.0, 8.0], dtype=np.float32)
    elif mood == "cool_aftermath":
        g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)[:, :, None]
        f = f * 0.78 + g * 0.22
        f[:, :, 0] *= 1.07
        f[:, :, 2] *= 0.92
    elif mood == "cold_suspicion":
        f[:, :, 0] *= 1.06
        f[:, :, 1] *= 0.98
        f[:, :, 2] *= 0.93
    elif mood == "icy_arctica":
        g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)[:, :, None]
        f = f * 0.82 + g * 0.18
        f[:, :, 0] *= 1.12
        f[:, :, 1] *= 1.02
        f[:, :, 2] *= 0.88
    elif mood == "dark_abyss":
        f[:, :, 0] *= 1.06
        f[:, :, 1] *= 0.90
        f[:, :, 2] *= 1.02
        f *= 0.93
    elif mood == "golden_dawn":
        f[:, :, 0] *= 0.92
        f[:, :, 1] *= 1.03
        f[:, :, 2] *= 1.08
        f += np.array([2.0, 4.0, 6.0], dtype=np.float32)
    elif mood == "tragic_rain":
        g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)[:, :, None]
        f = f * 0.68 + g * 0.32
        f[:, :, 0] *= 1.08
        f[:, :, 2] *= 0.90
    return np.clip(f, 0, 255).astype(np.uint8)


def _vignette(bgr: np.ndarray, w: int, h: int, strength: float, cache={}) -> np.ndarray:
    key = (w, h, strength)
    if key not in cache:
        y, x = np.ogrid[:h, :w]
        r2 = ((x - w / 2.0) / (w / 2.0)) ** 2 + ((y - h / 2.0) / (h / 2.0)) ** 2
        cache[key] = np.clip(1.0 - strength * np.maximum(0.0, r2 - 0.35), 0.55, 1.0).astype(np.float32)[:, :, None]
    return np.clip(bgr.astype(np.float32) * cache[key], 0, 255).astype(np.uint8)


def _chromatic_shake(bgr: np.ndarray, w: int, h: int, strength: float, t: float) -> np.ndarray:
    sh = int(round(7 * strength))
    if sh > 0:
        b, g, r = cv2.split(bgr)
        bgr = cv2.merge([np.roll(b, -sh, axis=1), g, np.roll(r, sh, axis=1)])
    dx, dy = int(round(10 * strength * math.sin(t * 48.0))), int(round(7 * strength * math.cos(t * 62.0)))
    return cv2.warpAffine(bgr, np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32), (w, h), borderMode=cv2.BORDER_REFLECT_101)


class ParticleField:
    def __init__(self, w: int, h: int, count: int, seed: int, kind: str):
        self.w, self.h, self.kind = w, h, kind
        rng = np.random.default_rng(seed)
        self.x = rng.uniform(0.0, w, count).astype(np.float32)
        self.y = rng.uniform(0.0, h, count).astype(np.float32)
        self.vx = rng.uniform(-22.0, 22.0, count).astype(np.float32)
        if kind == "ember":
            self.vy = rng.uniform(-90.0, -32.0, count).astype(np.float32)
            self.r = rng.uniform(2.2, 5.5, count).astype(np.float32)
        elif kind == "violet_smoke":
            self.x = rng.uniform(0.05 * w, 0.48 * w, count).astype(np.float32)
            self.y = rng.uniform(0.18 * h, 0.80 * h, count).astype(np.float32)
            self.vy = rng.uniform(-32.0, -12.0, count).astype(np.float32)
            self.r = rng.uniform(22.0, 56.0, count).astype(np.float32)
        elif kind in ("ash", "war_ash"):
            self.vy = rng.uniform(16.0, 42.0, count).astype(np.float32)
            self.r = rng.uniform(2.0, 4.5, count).astype(np.float32)
        elif kind == "snow":
            self.vx = rng.uniform(-110.0, -45.0, count).astype(np.float32)
            self.vy = rng.uniform(55.0, 145.0, count).astype(np.float32)
            self.r = rng.uniform(1.8, 4.8, count).astype(np.float32)
        elif kind == "rose_petals":
            self.vx = rng.uniform(22.0, 68.0, count).astype(np.float32)
            self.vy = rng.uniform(14.0, 48.0, count).astype(np.float32)
            self.r = rng.uniform(4.5, 9.0, count).astype(np.float32)
        else:
            self.vy = rng.uniform(-28.0, -8.0, count).astype(np.float32)
            self.r = rng.uniform(2.8, 6.0, count).astype(np.float32)
        self.ph = rng.uniform(0.0, 2 * np.pi, count).astype(np.float32)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        ov = np.zeros((self.h, self.w, 3), dtype=np.float32)
        for i in range(len(self.x)):
            px = int((self.x[i] + self.vx[i] * t + 14.0 * math.sin(t * 1.4 + self.ph[i])) % self.w)
            py = int((self.y[i] + self.vy[i] * t) % self.h)
            pu = 0.55 + 0.45 * math.sin(t * 3.1 + self.ph[i])
            rad = max(1, int(self.r[i]))
            if self.kind == "ember":
                c = (20 * pu, 125 * pu, 255 * pu)
                cv2.circle(ov, (px, py), rad + 3, (c[0] * 0.25, c[1] * 0.25, c[2] * 0.25), -1)
                cv2.circle(ov, (px, py), rad, c, -1)
            elif self.kind == "violet_smoke":
                cv2.circle(ov, (px, py), rad, (95 * pu, 24 * pu, 68 * pu), -1)
            elif self.kind == "ash":
                c = (90 * pu, 235 * pu, 130 * pu) if i % 3 == 0 else (140 * pu, 145 * pu, 155 * pu)
                cv2.circle(ov, (px, py), rad, c, -1)
            elif self.kind == "war_ash":
                c = (40 * pu, 95 * pu, 235 * pu) if i % 4 == 0 else (135 * pu, 138 * pu, 148 * pu)
                cv2.circle(ov, (px, py), rad, c, -1)
            elif self.kind == "snow":
                c = (245 * pu, 235 * pu, 220 * pu)
                cv2.circle(ov, (px, py), rad, c, -1)
            elif self.kind == "rose_petals":
                ang = int((t * 75.0 + self.ph[i] * 57.0) % 360)
                c = (78 * pu, 62 * pu, 245 * pu) if i % 3 else (110 * pu, 185 * pu, 255 * pu)
                cv2.ellipse(ov, (px, py), (rad + 2, max(2, rad // 2)), ang, 0, 360, c, -1)
            else:
                c = (90 * pu, 240 * pu, 180 * pu) if i % 2 else (70 * pu, 215 * pu, 255 * pu)
                cv2.circle(ov, (px, py), rad + 4, (c[0] * 0.22, c[1] * 0.22, c[2] * 0.22), -1)
                cv2.circle(ov, (px, py), rad, c, -1)
        ov = cv2.GaussianBlur(ov, (0, 0), 22.0) * 0.36 if self.kind == "violet_smoke" else cv2.GaussianBlur(ov, (0, 0), 2.5) * 0.78
        return np.clip(bgr.astype(np.float32) + ov, 0, 255).astype(np.uint8)


class MeteorShowerField:
    def __init__(self, w: int, h: int, count: int = 16, seed: int = 99, angle_deg: float = 122.0):
        self.w, self.h, self.count = w, h, count
        rng = np.random.default_rng(seed)
        self.x0 = rng.uniform(0.05 * w, 1.45 * w, count).astype(np.float32)
        self.y0 = rng.uniform(-0.35 * h, 0.55 * h, count).astype(np.float32)
        self.speed = rng.uniform(760.0, 1450.0, count).astype(np.float32)
        self.tail = rng.uniform(150.0, 320.0, count).astype(np.float32)
        self.thick = rng.uniform(2.8, 6.2, count).astype(np.float32)
        self.ph = rng.uniform(0.0, 2.2, count).astype(np.float32)
        rad = math.radians(angle_deg)
        self.dx, self.dy = math.cos(rad), math.sin(rad)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        for i in range(self.count):
            dist = ((t + self.ph[i]) % 1.65) * self.speed[i]
            hx, hy = self.x0[i] + self.dx * dist, self.y0[i] + self.dy * dist
            tx, ty = hx - self.dx * self.tail[i], hy - self.dy * self.tail[i]
            if hy < -80 or hy > self.h + 320 or hx < -320 or hx > self.w + 320:
                continue
            p_h, p_t = (int(hx), int(hy)), (int(tx), int(ty))
            p_m = (int(0.45 * hx + 0.55 * tx), int(0.45 * hy + 0.55 * ty))
            th = max(2, int(self.thick[i]))
            cv2.line(glow, p_t, p_h, (110, 255, 150), th * 3, cv2.LINE_AA)
            cv2.line(glow, p_m, p_h, (130, 245, 255), th * 2, cv2.LINE_AA)
            cv2.circle(glow, p_h, th * 3 + 4, (140, 255, 195), -1, cv2.LINE_AA)
            cv2.line(core, p_m, p_h, (230, 255, 245), max(1, th - 1), cv2.LINE_AA)
            cv2.circle(core, p_h, th + 1, (245, 255, 252), -1, cv2.LINE_AA)
        return np.clip(bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 11.0) * 0.72 + cv2.GaussianBlur(core, (0, 0), 1.6) * 0.90, 0, 255).astype(np.uint8)


class BladeStormField:
    """High-energy crimson-violet executioner slash arcs & sparks for Nakroth's Gươm Hành Quyết."""
    def __init__(self, w: int, h: int, count: int = 14, seed: int = 207):
        self.w, self.h, self.count = w, h, count
        rng = np.random.default_rng(seed)
        self.cx = rng.uniform(0.15 * w, 0.85 * w, count).astype(np.float32)
        self.cy = rng.uniform(0.18 * h, 0.82 * h, count).astype(np.float32)
        self.ang = rng.uniform(-0.95, 0.95, count).astype(np.float32)
        self.length = rng.uniform(220.0, 520.0, count).astype(np.float32)
        self.ph = rng.uniform(0.0, 1.4, count).astype(np.float32)
        self.thick = rng.uniform(3.0, 7.0, count).astype(np.float32)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        for i in range(self.count):
            cycle = (t * 1.9 + self.ph[i]) % 1.0
            if cycle > 0.55:
                continue
            p = cycle / 0.55
            alpha = math.sin(math.pi * p)
            dx, dy = math.cos(self.ang[i]), math.sin(self.ang[i])
            L = self.length[i] * (0.45 + 0.55 * p)
            shift = (p - 0.5) * 140.0
            x0, y0 = int(self.cx[i] - dx * L * 0.5 + dx * shift), int(self.cy[i] - dy * L * 0.5 + dy * shift)
            x1, y1 = int(self.cx[i] + dx * L * 0.5 + dx * shift), int(self.cy[i] + dy * L * 0.5 + dy * shift)
            th = max(2, int(self.thick[i] * alpha))
            col = (180 * alpha, 45 * alpha, 255 * alpha) if i % 2 == 0 else (255 * alpha, 75 * alpha, 175 * alpha)
            cv2.line(glow, (x0, y0), (x1, y1), col, th * 3, cv2.LINE_AA)
            cv2.line(core, (x0, y0), (x1, y1), (245 * alpha, 220 * alpha, 255 * alpha), max(1, th - 1), cv2.LINE_AA)
        return np.clip(bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 10.0) * 0.78 + cv2.GaussianBlur(core, (0, 0), 1.5) * 0.92, 0, 255).astype(np.uint8)


class BulletStormField:
    """Radiating 6-bolt silver-cyan & gold arcane bullet fan & muzzle sparks for Valhein's Bão Đạn."""
    def __init__(self, w: int, h: int, count: int = 18, seed: int = 307):
        self.w, self.h, self.count = w, h, count
        rng = np.random.default_rng(seed)
        # 6 signature silver fan rays + ambient high-speed silver/gold streaks
        self.fan_angles = np.linspace(-0.48, 0.48, 6, dtype=np.float32)
        self.ang = rng.uniform(-0.62, 0.62, count).astype(np.float32)
        self.speed = rng.uniform(950.0, 1700.0, count).astype(np.float32)
        self.tail = rng.uniform(140.0, 320.0, count).astype(np.float32)
        self.ph = rng.uniform(0.0, 1.0, count).astype(np.float32)
        self.thick = rng.uniform(2.6, 5.4, count).astype(np.float32)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        ox, oy = self.w * 0.50, self.h * 0.305
        # Pulsing silver-gold arcane charge ring around Valhein's pistol barrel
        pulse = 0.55 + 0.45 * math.sin(t * 7.5)
        cv2.circle(glow, (int(ox), int(oy)), int(38 + 26 * pulse), (255 * pulse, 210 * pulse, 130 * pulse), 6, cv2.LINE_AA)
        # 6 fan silver bullet tracers sweeping outward
        for k, a in enumerate(self.fan_angles):
            cyc = (t * 2.1 + k * 0.06) % 1.0
            dist = 45.0 + cyc * (self.h * 0.72)
            dx, dy = math.sin(a), math.cos(a) * (0.42 if k % 2 == 0 else -0.35)
            norm = math.hypot(dx, dy) + 1e-6
            dx, dy = dx / norm, dy / norm
            hx, hy = ox + dx * dist, oy + dy * dist
            tx, ty = ox + dx * max(20.0, dist - 220.0), oy + dy * max(20.0, dist - 220.0)
            fade = math.sin(math.pi * cyc)
            col_g = (255 * fade, 225 * fade, 145 * fade) if k % 2 == 0 else (150 * fade, 225 * fade, 255 * fade)
            cv2.line(glow, (int(tx), int(ty)), (int(hx), int(hy)), col_g, 11, cv2.LINE_AA)
            cv2.circle(glow, (int(hx), int(hy)), 12, (255 * fade, 240 * fade, 195 * fade), -1, cv2.LINE_AA)
            cv2.line(core, (int(tx), int(ty)), (int(hx), int(hy)), (255 * fade, 250 * fade, 240 * fade), 3, cv2.LINE_AA)
        # Ambient radial silver/gold sparks
        for i in range(self.count):
            cyc = (t * 1.85 + self.ph[i]) % 1.0
            dist = 35.0 + cyc * self.speed[i] * 0.52
            ang = self.ang[i] * 2.6 + (0.0 if i % 2 == 0 else math.pi)
            dx, dy = math.cos(ang), math.sin(ang)
            hx, hy = ox + dx * dist, oy + dy * dist
            tx, ty = hx - dx * self.tail[i] * 0.45, hy - dy * self.tail[i] * 0.45
            al = math.sin(math.pi * cyc)
            th = max(2, int(self.thick[i] * al))
            col = (255 * al, 220 * al, 120 * al) if i % 3 else (120 * al, 215 * al, 255 * al)
            cv2.line(glow, (int(tx), int(ty)), (int(hx), int(hy)), col, th * 2, cv2.LINE_AA)
            cv2.line(core, (int(tx), int(ty)), (int(hx), int(hy)), (250 * al, 245 * al, 235 * al), max(1, th - 1), cv2.LINE_AA)
        return np.clip(bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 9.0) * 0.72 + cv2.GaussianBlur(core, (0, 0), 1.4) * 0.90, 0, 255).astype(np.uint8)


class HolyJudgmentField:
    """Descending heavenly golden light pillar, sacred sword-aura streaks & rising embers for Arthur's Công Lý Phán Quyết."""
    def __init__(self, w: int, h: int, count: int = 16, seed: int = 407):
        self.w, self.h, self.count = w, h, count
        rng = np.random.default_rng(seed)
        self.xs = rng.uniform(0.18 * w, 0.82 * w, count).astype(np.float32)
        self.speed = rng.uniform(420.0, 920.0, count).astype(np.float32)
        self.length = rng.uniform(130.0, 310.0, count).astype(np.float32)
        self.ph = rng.uniform(0.0, 1.0, count).astype(np.float32)
        self.thick = rng.uniform(2.5, 5.5, count).astype(np.float32)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        # Pulsing heavenly golden pillar centered on Arthur & his raised greatsword
        cx = self.w * 0.50
        pulse = 0.65 + 0.35 * math.sin(t * 5.4)
        xx = np.arange(self.w, dtype=np.float32)
        beam = np.exp(-0.5 * ((xx - cx) / (self.w * 0.14)) ** 2)[None, :, None]
        yfade = np.linspace(1.0, 0.35, self.h, dtype=np.float32)[:, None, None]
        pillar = beam * yfade * (42.0 * pulse) * np.array([0.35, 0.82, 1.0], dtype=np.float32)
        # Rising/converging golden holy energy streaks
        for i in range(self.count):
            cyc = (t * 1.45 + self.ph[i]) % 1.0
            y1 = self.h * 0.92 - cyc * (self.h * 0.88)
            y0 = y1 + self.length[i] * (0.6 + 0.4 * math.sin(math.pi * cyc))
            x = int(self.xs[i] + math.sin(t * 2.5 + i) * 18.0)
            al = math.sin(math.pi * cyc)
            th = max(2, int(self.thick[i] * al))
            cv2.line(glow, (x, int(y0)), (x, int(y1)), (75 * al, 205 * al, 255 * al), th * 3, cv2.LINE_AA)
            cv2.line(core, (x, int(y0)), (x, int(y1)), (210 * al, 245 * al, 255 * al), max(1, th - 1), cv2.LINE_AA)
        return np.clip(
            bgr.astype(np.float32) + pillar + cv2.GaussianBlur(glow, (0, 0), 10.0) * 0.68 + cv2.GaussianBlur(core, (0, 0), 1.5) * 0.88,
            0, 255,
        ).astype(np.uint8)


class FrostFireWrathField:
    """Swirling icy cyan-violet frost-fire storm & jagged spectral axe arcs for Arduin's Câu Hồn Rìu."""
    def __init__(self, w: int, h: int, count: int = 22, seed: int = 707):
        self.w, self.h, self.count = w, h, count
        rng = np.random.default_rng(seed)
        self.xs = rng.uniform(0.05 * w, 0.95 * w, count).astype(np.float32)
        self.ys = rng.uniform(0.10 * h, 0.92 * h, count).astype(np.float32)
        self.len_s = rng.uniform(110.0, 260.0, count).astype(np.float32)
        self.ph = rng.uniform(0.0, 1.0, count).astype(np.float32)
        self.thick = rng.uniform(2.5, 5.5, count).astype(np.float32)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        cx, cy = int(self.w * 0.50), int(self.h * 0.52)
        # Expanding icy-violet frost-fire vortex arcs around Arduin's swinging axe
        for k in range(3):
            cyc = (t * 1.05 + k * 0.333) % 1.0
            rx = int(self.w * (0.18 + 0.40 * cyc))
            ry = int(rx * 0.45)
            ang = int((t * 110.0 + k * 60.0) % 360)
            al = math.sin(math.pi * cyc)
            col = (255 * al, 200 * al, 85 * al) if k % 2 == 0 else (255 * al, 115 * al, 195 * al)
            cv2.ellipse(glow, (cx, cy), (rx, ry), -12, ang, ang + 210, col, 11, cv2.LINE_AA)
            cv2.ellipse(core, (cx, cy), (rx, ry), -12, ang, ang + 210, (255 * al, 245 * al, 240 * al), 2, cv2.LINE_AA)
        # Diagonal howling frost-fire storm streaks
        for i in range(self.count):
            cyc = (t * 1.6 + self.ph[i]) % 1.0
            x0 = int((self.xs[i] + cyc * self.w * 0.55) % self.w)
            y0 = int((self.ys[i] - cyc * self.h * 0.25) % self.h)
            x1 = int(x0 + self.len_s[i] * 0.85)
            y1 = int(y0 - self.len_s[i] * 0.38)
            al = math.sin(math.pi * cyc)
            th = max(2, int(self.thick[i] * al))
            col = (255 * al, 195 * al, 90 * al) if i % 3 else (245 * al, 110 * al, 210 * al)
            cv2.line(glow, (x0, y0), (x1, y1), col, th * 2 + 1, cv2.LINE_AA)
            cv2.line(core, (x0, y0), (x1, y1), (245 * al, 248 * al, 255 * al), max(1, th - 1), cv2.LINE_AA)
        return np.clip(
            bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 10.0) * 0.72 + cv2.GaussianBlur(core, (0, 0), 1.5) * 0.88,
            0, 255,
        ).astype(np.uint8)


class SanctuaryBloomField:
    """Expanding emerald-gold healing sanctuary rings & rising luminous flower petals for Helen's Kết Giới Sinh Mệnh."""
    def __init__(self, w: int, h: int, count: int = 26, seed: int = 507):
        self.w, self.h, self.count = w, h, count
        rng = np.random.default_rng(seed)
        self.xs = rng.uniform(0.08 * w, 0.92 * w, count).astype(np.float32)
        self.speed = rng.uniform(180.0, 440.0, count).astype(np.float32)
        self.ph = rng.uniform(0.0, 1.0, count).astype(np.float32)
        self.rad = rng.uniform(4.0, 10.0, count).astype(np.float32)
        self.sway = rng.uniform(14.0, 42.0, count).astype(np.float32)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        cx, cy = int(self.w * 0.50), int(self.h * 0.82)
        # Expanding concentric healing emerald-gold sanctuary ripples
        for k in range(3):
            cyc = (t * 0.85 + k * 0.333) % 1.0
            rx = int(self.w * (0.14 + 0.44 * cyc))
            ry = int(rx * 0.36)
            al = math.sin(math.pi * cyc)
            col = (140 * al, 255 * al, 175 * al) if k % 2 == 0 else (115 * al, 235 * al, 255 * al)
            cv2.ellipse(glow, (cx, cy), (rx, ry), 0, 0, 360, col, 10, cv2.LINE_AA)
            cv2.ellipse(core, (cx, cy), (rx, ry), 0, 0, 360, (220 * al, 255 * al, 235 * al), 2, cv2.LINE_AA)
        # Rising luminous bioluminescent blossoms & healing pollen motes
        for i in range(self.count):
            cyc = (t * 0.58 + self.ph[i]) % 1.0
            y = int(self.h * 0.94 - cyc * self.h * 0.88)
            x = int(self.xs[i] + math.sin(t * 2.4 + i * 1.1) * self.sway[i])
            al = math.sin(math.pi * cyc)
            r = max(2, int(self.rad[i] * (0.7 + 0.4 * al)))
            col = (130 * al, 255 * al, 170 * al) if i % 2 == 0 else (120 * al, 235 * al, 255 * al)
            cv2.circle(glow, (x, y), r * 2 + 2, col, -1, cv2.LINE_AA)
            cv2.circle(core, (x, y), max(2, r - 2), (235 * al, 255 * al, 240 * al), -1, cv2.LINE_AA)
        return np.clip(
            bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 11.0) * 0.70 + cv2.GaussianBlur(core, (0, 0), 1.6) * 0.88,
            0, 255,
        ).astype(np.uint8)


class ExcaliburGloryField:
    """Royal sapphire-blue & golden Excalibur pillar, radiant cross-aura & rising sword streaks for Thane's Excalibur."""
    def __init__(self, w: int, h: int, count: int = 18, seed: int = 607):
        self.w, self.h, self.count = w, h, count
        rng = np.random.default_rng(seed)
        self.xs = rng.uniform(0.14 * w, 0.86 * w, count).astype(np.float32)
        self.length = rng.uniform(140.0, 320.0, count).astype(np.float32)
        self.ph = rng.uniform(0.0, 1.0, count).astype(np.float32)
        self.thick = rng.uniform(2.5, 5.5, count).astype(np.float32)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        cx = self.w * 0.50
        pulse = 0.68 + 0.32 * math.sin(t * 5.0)
        xx = np.arange(self.w, dtype=np.float32)
        beam = np.exp(-0.5 * ((xx - cx) / (self.w * 0.13)) ** 2)[None, :, None]
        yfade = np.linspace(1.0, 0.32, self.h, dtype=np.float32)[:, None, None]
        # Royal sapphire-cyan outer pillar with warm golden core
        pillar = beam * yfade * (42.0 * pulse) * np.array([1.0, 0.78, 0.34], dtype=np.float32)
        # Radiant royal cross flash behind raised Excalibur
        cy_cross = int(self.h * 0.30)
        cv2.line(glow, (int(self.w * 0.14), cy_cross), (int(self.w * 0.86), cy_cross), (255 * pulse, 210 * pulse, 95 * pulse), 12, cv2.LINE_AA)
        cv2.line(core, (int(self.w * 0.22), cy_cross), (int(self.w * 0.78), cy_cross), (255 * pulse, 245 * pulse, 225 * pulse), 3, cv2.LINE_AA)
        for i in range(self.count):
            cyc = (t * 1.48 + self.ph[i]) % 1.0
            y1 = self.h * 0.94 - cyc * (self.h * 0.90)
            y0 = y1 + self.length[i] * (0.6 + 0.4 * math.sin(math.pi * cyc))
            x = int(self.xs[i] + math.sin(t * 2.3 + i) * 16.0)
            al = math.sin(math.pi * cyc)
            th = max(2, int(self.thick[i] * al))
            col = (255 * al, 196 * al, 85 * al) if i % 2 == 0 else (105 * al, 215 * al, 255 * al)
            cv2.line(glow, (x, int(y0)), (x, int(y1)), col, th * 3, cv2.LINE_AA)
            cv2.line(core, (x, int(y0)), (x, int(y1)), (245 * al, 248 * al, 255 * al), max(1, th - 1), cv2.LINE_AA)
        return np.clip(
            bgr.astype(np.float32) + pillar + cv2.GaussianBlur(glow, (0, 0), 10.0) * 0.68 + cv2.GaussianBlur(core, (0, 0), 1.5) * 0.88,
            0, 255,
        ).astype(np.uint8)


class FrostFireWrathField:
    """Swirling icy cyan-violet frost-fire storm & jagged spectral axe arcs for Arduin's Câu Hồn Rìu."""
    def __init__(self, w: int, h: int, count: int = 22, seed: int = 707):
        self.w, self.h, self.count = w, h, count
        rng = np.random.default_rng(seed)
        self.xs = rng.uniform(0.05 * w, 0.95 * w, count).astype(np.float32)
        self.ys = rng.uniform(0.10 * h, 0.92 * h, count).astype(np.float32)
        self.len_s = rng.uniform(110.0, 260.0, count).astype(np.float32)
        self.ph = rng.uniform(0.0, 1.0, count).astype(np.float32)
        self.thick = rng.uniform(2.5, 5.5, count).astype(np.float32)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        cx, cy = int(self.w * 0.50), int(self.h * 0.52)
        # Expanding icy-violet frost-fire vortex arcs around Arduin's swinging axe
        for k in range(3):
            cyc = (t * 1.05 + k * 0.333) % 1.0
            rx = int(self.w * (0.18 + 0.40 * cyc))
            ry = int(rx * 0.45)
            ang = int((t * 110.0 + k * 60.0) % 360)
            al = math.sin(math.pi * cyc)
            col = (255 * al, 200 * al, 85 * al) if k % 2 == 0 else (255 * al, 115 * al, 195 * al)
            cv2.ellipse(glow, (cx, cy), (rx, ry), -12, ang, ang + 210, col, 11, cv2.LINE_AA)
            cv2.ellipse(core, (cx, cy), (rx, ry), -12, ang, ang + 210, (255 * al, 245 * al, 240 * al), 2, cv2.LINE_AA)
        # Diagonal howling frost-fire storm streaks
        for i in range(self.count):
            cyc = (t * 1.6 + self.ph[i]) % 1.0
            x0 = int((self.xs[i] + cyc * self.w * 0.55) % self.w)
            y0 = int((self.ys[i] - cyc * self.h * 0.25) % self.h)
            x1 = int(x0 + self.len_s[i] * 0.85)
            y1 = int(y0 - self.len_s[i] * 0.38)
            al = math.sin(math.pi * cyc)
            th = max(2, int(self.thick[i] * al))
            col = (255 * al, 195 * al, 90 * al) if i % 3 else (245 * al, 110 * al, 210 * al)
            cv2.line(glow, (x0, y0), (x1, y1), col, th * 2 + 1, cv2.LINE_AA)
            cv2.line(core, (x0, y0), (x1, y1), (245 * al, 248 * al, 255 * al), max(1, th - 1), cv2.LINE_AA)
        return np.clip(
            bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 10.0) * 0.72 + cv2.GaussianBlur(core, (0, 0), 1.5) * 0.88,
            0, 255,
        ).astype(np.uint8)


class FloralBladeDanceField:
    """Swirling champagne-gold rapier ribbons & luminous crimson rose-petal vortex for Florentino's Tài Hoa."""
    def __init__(self, w: int, h: int, count: int = 28, seed: int = 808):
        self.w, self.h, self.count = w, h, count
        rng = np.random.default_rng(seed)
        self.xs = rng.uniform(0.08 * w, 0.92 * w, count).astype(np.float32)
        self.ys = rng.uniform(0.12 * h, 0.88 * h, count).astype(np.float32)
        self.ph = rng.uniform(0.0, 1.0, count).astype(np.float32)
        self.rad = rng.uniform(5.0, 12.0, count).astype(np.float32)
        self.ang = rng.uniform(0.0, 180.0, count).astype(np.float32)
        self.sway = rng.uniform(24.0, 64.0, count).astype(np.float32)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        cx, cy = int(self.w * 0.50), int(self.h * 0.54)
        # Graceful sweeping golden-crimson rapier fencing ribbons
        for k in range(3):
            cyc = (t * 1.15 + k * 0.333) % 1.0
            rx = int(self.w * (0.20 + 0.38 * cyc))
            ry = int(rx * 0.40)
            rot = -22 + k * 18
            ang = int((t * 145.0 + k * 110.0) % 360)
            al = math.sin(math.pi * cyc)
            col = (115 * al, 185 * al, 255 * al) if k % 2 == 0 else (145 * al, 85 * al, 255 * al)
            cv2.ellipse(glow, (cx, cy), (rx, ry), rot, ang, ang + 185, col, 9, cv2.LINE_AA)
            cv2.ellipse(core, (cx, cy), (rx, ry), rot, ang, ang + 185, (230 * al, 244 * al, 255 * al), 2, cv2.LINE_AA)
        # Drifting glowing crimson rose petals & champagne sparks
        for i in range(self.count):
            cyc = (t * 0.72 + self.ph[i]) % 1.0
            x = int((self.xs[i] + math.sin(t * 2.8 + i * 0.9) * self.sway[i] + cyc * self.w * 0.22) % self.w)
            y = int((self.ys[i] - cyc * self.h * 0.32) % self.h)
            al = math.sin(math.pi * cyc)
            r = max(3, int(self.rad[i] * (0.75 + 0.35 * al)))
            ang = int((self.ang[i] + t * 95.0) % 360)
            if i % 3 == 0:
                col = (120 * al, 215 * al, 255 * al)
                cv2.circle(glow, (x, y), r + 3, col, -1, cv2.LINE_AA)
                cv2.circle(core, (x, y), max(2, r // 2), (245 * al, 250 * al, 255 * al), -1, cv2.LINE_AA)
            else:
                col = (95 * al, 65 * al, 255 * al)
                cv2.ellipse(glow, (x, y), (r + 4, max(3, r // 2 + 2)), ang, 0, 360, col, -1, cv2.LINE_AA)
                cv2.ellipse(core, (x, y), (r, max(2, r // 2)), ang, 0, 360, (185 * al, 175 * al, 255 * al), -1, cv2.LINE_AA)
        return np.clip(
            bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 9.0) * 0.68 + cv2.GaussianBlur(core, (0, 0), 1.4) * 0.85,
            0, 255,
        ).astype(np.uint8)


class EmbertrailSweepField:
    """Blazing crimson-gold Embertrail greatsword charge arcs & swirling rose-flame embers for Astrid's Cự Kiếm."""
    def __init__(self, w: int, h: int, count: int = 26, seed: int = 909):
        self.w, self.h, self.count = w, h, count
        rng = np.random.default_rng(seed)
        self.xs = rng.uniform(0.06 * w, 0.94 * w, count).astype(np.float32)
        self.ys = rng.uniform(0.14 * h, 0.90 * h, count).astype(np.float32)
        self.ph = rng.uniform(0.0, 1.0, count).astype(np.float32)
        self.len_s = rng.uniform(90.0, 220.0, count).astype(np.float32)
        self.thick = rng.uniform(2.5, 5.5, count).astype(np.float32)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        cx, cy = int(self.w * 0.50), int(self.h * 0.56)
        # Expanding crimson-orange & molten-gold 360-degree greatsword charge rings
        for k in range(3):
            cyc = (t * 1.18 + k * 0.333) % 1.0
            rx = int(self.w * (0.20 + 0.42 * cyc))
            ry = int(rx * 0.38)
            rot = -14 + k * 12
            ang = int((t * 160.0 + k * 90.0) % 360)
            al = math.sin(math.pi * cyc)
            col = (55 * al, 145 * al, 255 * al) if k % 2 == 0 else (75 * al, 80 * al, 255 * al)
            cv2.ellipse(glow, (cx, cy), (rx, ry), rot, ang, ang + 225, col, 12, cv2.LINE_AA)
            cv2.ellipse(core, (cx, cy), (rx, ry), rot, ang, ang + 225, (185 * al, 238 * al, 255 * al), 2, cv2.LINE_AA)
        # Rising fiery rose-flame streaks
        for i in range(self.count):
            cyc = (t * 1.45 + self.ph[i]) % 1.0
            x0 = int(self.xs[i] + math.sin(t * 3.1 + i) * 28.0)
            y0 = int((self.ys[i] - cyc * self.h * 0.36) % self.h)
            x1 = int(x0 + math.cos(t * 2.2 + i) * 35.0)
            y1 = int(y0 - self.len_s[i] * 0.58)
            al = math.sin(math.pi * cyc)
            th = max(2, int(self.thick[i] * al))
            col = (55 * al, 155 * al, 255 * al) if i % 2 == 0 else (70 * al, 75 * al, 255 * al)
            cv2.line(glow, (x0, y0), (x1, y1), col, th * 2 + 2, cv2.LINE_AA)
            cv2.line(core, (x0, y0), (x1, y1), (200 * al, 244 * al, 255 * al), max(1, th - 1), cv2.LINE_AA)
        return np.clip(
            bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 10.0) * 0.72 + cv2.GaussianBlur(core, (0, 0), 1.5) * 0.88,
            0, 255,
        ).astype(np.uint8)


class ScatterBoltStormField:
    """Blazing amber-gold unstoppable shield aura & fan-spread mechanical crossbow bolt streaks for Rourke."""
    def __init__(self, w: int, h: int, count: int = 22, seed: int = 1010):
        self.w, self.h, self.count = w, h, count
        rng = np.random.default_rng(seed)
        self.angles = rng.uniform(-0.42, 0.42, count).astype(np.float32)
        self.ph = rng.uniform(0.0, 1.0, count).astype(np.float32)
        self.len_s = rng.uniform(110.0, 260.0, count).astype(np.float32)
        self.thick = rng.uniform(2.5, 5.0, count).astype(np.float32)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        cx, cy = int(self.w * 0.50), int(self.h * 0.56)
        # Expanding golden-amber invulnerable shield rings (Càng Chiến Càng Hăng)
        for k in range(3):
            cyc = (t * 1.1 + k * 0.333) % 1.0
            rx = int(self.w * (0.22 + 0.36 * cyc))
            ry = int(rx * 1.12)
            al = math.sin(math.pi * cyc) * 0.85
            col = (60 * al, 195 * al, 255 * al) if k % 2 == 0 else (95 * al, 225 * al, 255 * al)
            cv2.ellipse(glow, (cx, cy), (rx, ry), 0, 0, 360, col, 9, cv2.LINE_AA)
            cv2.ellipse(core, (cx, cy), (rx, ry), 0, 0, 360, (205 * al, 246 * al, 255 * al), 2, cv2.LINE_AA)
        # Rapid fan-spread repeating crossbow plasma bolt streaks radiating upward/outward
        ox, oy = int(self.w * 0.44), int(self.h * 0.58)
        for i in range(self.count):
            cyc = (t * 1.95 + self.ph[i]) % 1.0
            ang = self.angles[i] - math.pi * 0.35
            dist0 = 80.0 + cyc * self.w * 0.85
            dist1 = dist0 + self.len_s[i]
            x0, y0 = int(ox + math.cos(ang) * dist0), int(oy + math.sin(ang) * dist0)
            x1, y1 = int(ox + math.cos(ang) * dist1), int(oy + math.sin(ang) * dist1)
            al = math.sin(math.pi * cyc)
            th = max(2, int(self.thick[i] * al))
            cv2.line(glow, (x0, y0), (x1, y1), (75 * al, 200 * al, 255 * al), th * 2 + 2, cv2.LINE_AA)
            cv2.line(core, (x0, y0), (x1, y1), (225 * al, 250 * al, 255 * al), max(1, th - 1), cv2.LINE_AA)
        return np.clip(
            bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 9.0) * 0.70 + cv2.GaussianBlur(core, (0, 0), 1.4) * 0.88,
            0, 255,
        ).astype(np.uint8)


class DualRoseExcaliburField:
    """Combined Grand Climax VFX: Thane's sapphire-gold Excalibur glory beams (left) + Astrid's molten crimson-gold Embertrail rose storm (right)."""
    def __init__(self, w: int, h: int, count: int = 34, seed: int = 2026):
        self.w, self.h, self.count = w, h, count
        rng = np.random.default_rng(seed)
        self.xs = rng.uniform(0.05 * w, 0.95 * w, count).astype(np.float32)
        self.ys = rng.uniform(0.12 * h, 0.92 * h, count).astype(np.float32)
        self.ph = rng.uniform(0.0, 1.0, count).astype(np.float32)
        self.len_s = rng.uniform(110.0, 250.0, count).astype(np.float32)
        self.thick = rng.uniform(2.5, 5.5, count).astype(np.float32)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        cx, cy = int(self.w * 0.50), int(self.h * 0.54)
        # Converging golden-sapphire Excalibur arcs (left-dominant) & molten crimson Embertrail sweeps (right-dominant)
        for k in range(3):
            cyc = (t * 1.12 + k * 0.333) % 1.0
            rx = int(self.w * (0.18 + 0.36 * cyc))
            ry = int(rx * 0.38)
            al = math.sin(math.pi * cyc) * 0.95
            ang = int((t * 145.0 + k * 115.0) % 360)
            cv2.ellipse(glow, (int(self.w * 0.36), cy), (rx, ry), -12 + k * 10, ang, ang + 175, (255 * al, 195 * al, 75 * al), 11, cv2.LINE_AA)
            cv2.ellipse(core, (int(self.w * 0.36), cy), (rx, ry), -12 + k * 10, ang, ang + 175, (255 * al, 244 * al, 200 * al), 2, cv2.LINE_AA)
            cv2.ellipse(glow, (int(self.w * 0.64), cy), (rx, ry), 12 - k * 10, ang + 180, ang + 355, (60 * al, 125 * al, 255 * al), 11, cv2.LINE_AA)
            cv2.ellipse(core, (int(self.w * 0.64), cy), (rx, ry), 12 - k * 10, ang + 180, ang + 355, (195 * al, 238 * al, 255 * al), 2, cv2.LINE_AA)
        # Twin soaring sword pillars converging toward upper center
        for bi, (bx_f, col_g) in enumerate([(0.34, (255, 210, 95)), (0.50, (125, 225, 255)), (0.66, (65, 130, 255))]):
            bcyc = (t * 1.35 + bi * 0.28) % 1.0
            bal = math.sin(math.pi * bcyc) * 0.90
            x0, y0 = int(self.w * bx_f), int(self.h * (0.86 - 0.25 * bcyc))
            x1, y1 = int(cx + (bx_f - 0.50) * self.w * 0.35), int(self.h * 0.08)
            cv2.line(glow, (x0, y0), (x1, y1), tuple(c * bal for c in col_g), 18, cv2.LINE_AA)
            cv2.line(core, (x0, y0), (x1, y1), (240 * bal, 250 * bal, 255 * bal), 4, cv2.LINE_AA)
        # Swirling sapphire-gold sparks & crimson rose flame streaks
        for i in range(self.count):
            cyc = (t * 1.38 + self.ph[i]) % 1.0
            x0 = int(self.xs[i] + math.sin(t * 2.8 + i) * 30.0)
            y0 = int((self.ys[i] - cyc * self.h * 0.34) % self.h)
            x1 = int(x0 + math.cos(t * 2.2 + i) * 42.0)
            y1 = int(y0 - self.len_s[i] * 0.52)
            al = math.sin(math.pi * cyc)
            th = max(2, int(self.thick[i] * al))
            col = (255 * al, 200 * al, 85 * al) if i % 2 == 0 else (65 * al, 115 * al, 255 * al)
            cv2.line(glow, (x0, y0), (x1, y1), col, th * 2 + 2, cv2.LINE_AA)
            cv2.line(core, (x0, y0), (x1, y1), (220 * al, 245 * al, 255 * al), max(1, th - 1), cv2.LINE_AA)
        return np.clip(
            bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 10.0) * 0.72 + cv2.GaussianBlur(core, (0, 0), 1.5) * 0.88,
            0, 255,
        ).astype(np.uint8)


class DualBalanceSlashField:
    """Intertwined Holy Light triple sword beams (Thánh Quang Hủy Diệt) & Abyssal violet-crimson vortex arcs for Edras."""
    def __init__(self, w: int, h: int, count: int = 24, seed: int = 1110):
        self.w, self.h, self.count = w, h, count
        rng = np.random.default_rng(seed)
        self.ph = rng.uniform(0.0, 1.0, count).astype(np.float32)
        self.rad = rng.uniform(0.18, 0.46, count).astype(np.float32)
        self.spd = rng.uniform(1.2, 2.4, count).astype(np.float32)
        self.is_dark = (np.arange(count) % 2 == 1)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        cx, cy = int(self.w * 0.50), int(self.h * 0.48)

        # Dual Yin-Yang balance halo: Left-gold Holy Light / Right-violet-crimson Abyssal Dark
        for k in range(3):
            cyc = (t * 0.95 + k * 0.333) % 1.0
            rx = int(self.w * (0.24 + 0.32 * cyc))
            ry = int(rx * 1.08)
            al = math.sin(math.pi * cyc) * 0.92
            ang0 = int((t * 75.0 + k * 120.0) % 360)
            # Golden light half-arc (BGR: 95, 220, 255)
            cv2.ellipse(glow, (cx, cy), (rx, ry), ang0, 0, 165, (80 * al, 210 * al, 255 * al), 10, cv2.LINE_AA)
            cv2.ellipse(core, (cx, cy), (rx, ry), ang0, 0, 165, (215 * al, 248 * al, 255 * al), 2, cv2.LINE_AA)
            # Violet-crimson abyss half-arc (BGR: 245, 70, 195)
            cv2.ellipse(glow, (cx, cy), (rx, ry), ang0, 180, 345, (240 * al, 65 * al, 195 * al), 10, cv2.LINE_AA)
            cv2.ellipse(core, (cx, cy), (rx, ry), ang0, 180, 345, (255 * al, 185 * al, 240 * al), 2, cv2.LINE_AA)

        # Triple colossal golden Holy Sword waves (Thánh Quang Hủy Diệt) sweeping upward/diagonally
        beam_angles = [-0.26, 0.0, 0.26]
        for bi, bang in enumerate(beam_angles):
            bcyc = (t * 1.45 + bi * 0.22) % 1.0
            bal = math.sin(math.pi * bcyc) * 0.95
            bx0 = int(cx + math.sin(bang) * self.w * 0.08)
            by0 = int(cy + self.h * 0.14 - bcyc * self.h * 0.28)
            bx1 = int(bx0 + math.sin(bang) * self.h * 0.56)
            by1 = int(by0 - math.cos(bang) * self.h * 0.56)
            cv2.line(glow, (bx0, by0), (bx1, by1), (90 * bal, 222 * bal, 255 * bal), 22, cv2.LINE_AA)
            cv2.line(core, (bx0, by0), (bx1, by1), (235 * bal, 252 * bal, 255 * bal), 5, cv2.LINE_AA)

        # Swirling dual-energy sparks (alternating gold & dark-violet slash streaks)
        for i in range(self.count):
            cyc = (t * self.spd[i] + self.ph[i]) % 1.0
            ang = cyc * 2.0 * math.pi + i * 0.52
            r0 = self.w * self.rad[i] * (0.7 + 0.5 * cyc)
            x0, y0 = int(cx + math.cos(ang) * r0), int(cy + math.sin(ang) * r0 * 1.25)
            x1, y1 = int(cx + math.cos(ang + 0.28) * (r0 + 70)), int(cy + math.sin(ang + 0.28) * (r0 + 70) * 1.25)
            al = math.sin(math.pi * cyc) * 0.85
            if self.is_dark[i]:
                cv2.line(glow, (x0, y0), (x1, y1), (235 * al, 60 * al, 185 * al), 6, cv2.LINE_AA)
                cv2.line(core, (x0, y0), (x1, y1), (255 * al, 190 * al, 245 * al), 2, cv2.LINE_AA)
            else:
                cv2.line(glow, (x0, y0), (x1, y1), (85 * al, 215 * al, 255 * al), 6, cv2.LINE_AA)
                cv2.line(core, (x0, y0), (x1, y1), (230 * al, 250 * al, 255 * al), 2, cv2.LINE_AA)

        return np.clip(
            bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 10.0) * 0.72 + cv2.GaussianBlur(core, (0, 0), 1.5) * 0.90,
            0, 255,
        ).astype(np.uint8)


class HolySpearConvergenceField:
    """Radiant golden-platinum converging holy spears & sunset aura rings for Tamyn's Thánh Thương Quy Tụ."""
    def __init__(self, w: int, h: int, count: int = 24, seed: int = 1208):
        self.w, self.h, self.count = w, h, count
        rng = np.random.default_rng(seed)
        self.ang = np.linspace(0.0, 2.0 * math.pi, count, endpoint=False, dtype=np.float32) + rng.uniform(-0.08, 0.08, count).astype(np.float32)
        self.ph = rng.uniform(0.0, 1.0, count).astype(np.float32)
        self.spd = rng.uniform(1.35, 2.15, count).astype(np.float32)
        self.tail = rng.uniform(135.0, 260.0, count).astype(np.float32)
        self.thick = rng.uniform(2.6, 5.2, count).astype(np.float32)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        cx, cy = int(self.w * 0.50), int(self.h * 0.48)
        r_outer = 0.68 * max(self.w, self.h)

        # 3 pulsing sunset golden-amber rings + subtle suppressed dark-violet inner crackle ring
        for k in range(3):
            cyc = (t * 1.15 + k * 0.333) % 1.0
            rx = int(self.w * (0.20 + 0.38 * (1.0 - cyc)))
            ry = int(rx * 1.06)
            al = math.sin(math.pi * cyc) * 0.90
            cv2.ellipse(glow, (cx, cy), (rx, ry), 0, 0, 360, (85 * al, 205 * al, 255 * al), 9, cv2.LINE_AA)
            cv2.ellipse(core, (cx, cy), (rx, ry), 0, 0, 360, (225 * al, 248 * al, 255 * al), 2, cv2.LINE_AA)
        v_pulse = 0.45 + 0.35 * math.sin(t * 7.2)
        v_ang = int((t * 125.0) % 360)
        cv2.ellipse(glow, (cx, cy), (int(self.w * 0.17), int(self.w * 0.19)), v_ang, 0, 140, (215 * v_pulse, 55 * v_pulse, 165 * v_pulse), 5, cv2.LINE_AA)

        # 24 radiant golden-platinum throwing spears converging sharply inward toward (cx, cy)
        for i in range(self.count):
            cyc = (t * self.spd[i] + self.ph[i]) % 1.0
            r_head = max(24.0, r_outer * (1.0 - cyc))
            r_tail = min(r_outer + 80.0, r_head + self.tail[i] * (0.65 + 0.35 * cyc))
            dx, dy = math.cos(self.ang[i]), math.sin(self.ang[i])
            hx, hy = int(cx + dx * r_head), int(cy + dy * r_head)
            tx, ty = int(cx + dx * r_tail), int(cy + dy * r_tail)
            al = math.sin(math.pi * cyc) * 0.95
            th = max(2, int(self.thick[i] * (0.65 + 0.35 * al)))
            cv2.line(glow, (tx, ty), (hx, hy), (85 * al, 215 * al, 255 * al), th * 3, cv2.LINE_AA)
            cv2.circle(glow, (hx, hy), th * 2 + 2, (115 * al, 228 * al, 255 * al), -1, cv2.LINE_AA)
            cv2.line(core, (tx, ty), (hx, hy), (230 * al, 252 * al, 255 * al), max(1, th - 1), cv2.LINE_AA)
            cv2.circle(core, (hx, hy), max(2, th), (248 * al, 254 * al, 255 * al), -1, cv2.LINE_AA)

        return np.clip(
            bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 10.0) * 0.72 + cv2.GaussianBlur(core, (0, 0), 1.5) * 0.90,
            0, 255,
        ).astype(np.uint8)


class ImmortalDarkLordField:
    """Crimson-violet immortal blood-seal rings & abyssal halberd lightning arcs for Volkath's Bất Tử Ma Thân."""
    def __init__(self, w: int, h: int, count: int = 24, seed: int = 1308):
        self.w, self.h, self.count = w, h, count
        rng = np.random.default_rng(seed)
        self.ang = np.linspace(0.0, 2.0 * math.pi, count, endpoint=False, dtype=np.float32) + rng.uniform(-0.10, 0.10, count).astype(np.float32)
        self.ph = rng.uniform(0.0, 1.0, count).astype(np.float32)
        self.spd = rng.uniform(1.30, 2.20, count).astype(np.float32)
        self.tail = rng.uniform(120.0, 240.0, count).astype(np.float32)
        self.thick = rng.uniform(2.6, 5.4, count).astype(np.float32)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        cx, cy = int(self.w * 0.50), int(self.h * 0.48)
        r_outer = 0.62 * max(self.w, self.h)

        # 3 pulsing concentric crimson-violet immortal blood-seal rings
        for k in range(3):
            cyc = (t * 1.12 + k * 0.333) % 1.0
            rx = int(self.w * (0.20 + 0.38 * cyc))
            ry = int(rx * 1.08)
            al = math.sin(math.pi * cyc) * 0.92
            col = (85 * al, 45 * al, 255 * al) if k % 2 == 0 else (235 * al, 60 * al, 185 * al)
            cv2.ellipse(glow, (cx, cy), (rx, ry), 0, 0, 360, col, 10, cv2.LINE_AA)
            cv2.ellipse(core, (cx, cy), (rx, ry), 0, 0, 360, (225 * al, 195 * al, 255 * al), 2, cv2.LINE_AA)

        # 24 sweeping jagged crimson-violet halberd energy streaks & dark lightning arcs spiraling/bursting outward
        for i in range(self.count):
            cyc = (t * self.spd[i] + self.ph[i]) % 1.0
            r0 = 36.0 + cyc * r_outer * 0.72
            r1 = r0 + self.tail[i] * (0.6 + 0.4 * cyc)
            ang0 = self.ang[i] + 0.22 * math.sin(t * 3.4 + i)
            ang_m = ang0 + (0.14 if i % 2 == 0 else -0.14)
            rm = 0.5 * (r0 + r1)
            p0 = (int(cx + math.cos(ang0) * r0), int(cy + math.sin(ang0) * r0))
            pm = (int(cx + math.cos(ang_m) * rm), int(cy + math.sin(ang_m) * rm))
            p1 = (int(cx + math.cos(ang0) * r1), int(cy + math.sin(ang0) * r1))
            al = math.sin(math.pi * cyc) * 0.92
            th = max(2, int(self.thick[i] * (0.65 + 0.35 * al)))
            col = (85 * al, 45 * al, 255 * al) if i % 2 == 0 else (235 * al, 60 * al, 185 * al)
            cv2.line(glow, p0, pm, col, th * 3, cv2.LINE_AA)
            cv2.line(glow, pm, p1, col, th * 3, cv2.LINE_AA)
            cv2.line(core, p0, pm, (225 * al, 195 * al, 255 * al), max(1, th - 1), cv2.LINE_AA)
            cv2.line(core, pm, p1, (225 * al, 195 * al, 255 * al), max(1, th - 1), cv2.LINE_AA)

        return np.clip(
            bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 10.0) * 0.74 + cv2.GaussianBlur(core, (0, 0), 1.5) * 0.90,
            0, 255,
        ).astype(np.uint8)


class SoulLegionField:
    """Swirling translucent cyan-turquoise & violet radiant soul streaks and spirit halos for Kahlii's Binh Đoàn Linh Hồn."""
    def __init__(self, w: int, h: int, count: int = 30, seed: int = 1508):
        self.w, self.h, self.count = w, h, count
        rng = np.random.default_rng(seed)
        self.ph = rng.uniform(0.0, 1.0, count).astype(np.float32)
        self.rad = rng.uniform(0.14, 0.44, count).astype(np.float32)
        self.spd = rng.uniform(0.95, 1.75, count).astype(np.float32)
        self.y0 = rng.uniform(0.14 * h, 0.88 * h, count).astype(np.float32)
        self.thick = rng.uniform(2.5, 4.8, count).astype(np.float32)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        cx, cy = int(self.w * 0.50), int(self.h * 0.46)

        # Concentric glowing spirit halos expanding behind Kahlii
        for k in range(3):
            cyc = (t * 0.92 + k * 0.333) % 1.0
            rx = int(self.w * (0.16 + 0.36 * cyc))
            ry = int(rx * 1.08)
            al = math.sin(math.pi * cyc) * 0.86
            col = (245 * al, 225 * al, 110 * al) if k % 2 == 0 else (230 * al, 120 * al, 195 * al)
            cv2.ellipse(glow, (cx, cy), (rx, ry), int((t * 48 + k * 50) % 360), 0, 280, col, 9, cv2.LINE_AA)
            cv2.ellipse(core, (cx, cy), (rx, ry), int((t * 48 + k * 50) % 360), 0, 280, (250 * al, 245 * al, 255 * al), 2, cv2.LINE_AA)

        # 30 translucent cyan-turquoise and violet radiant soul streaks rising & converging
        for i in range(self.count):
            cyc = (t * self.spd[i] + self.ph[i]) % 1.0
            ang = cyc * 2.0 * math.pi + i * 0.42
            r = self.w * self.rad[i] * (0.70 + 0.35 * math.sin(math.pi * cyc))
            y_cur = self.y0[i] - cyc * self.h * 0.34
            pts = []
            for s in range(4):
                a_s = ang - s * 0.18
                ys = y_cur + s * 20.0
                pts.append((int(cx + math.cos(a_s) * r), int((ys + math.sin(a_s) * 24.0) % self.h)))
            al = math.sin(math.pi * cyc) * 0.90
            th = max(2, int(self.thick[i] * (0.7 + 0.3 * al)))
            col = (245 * al, 225 * al, 110 * al) if i % 2 == 0 else (230 * al, 120 * al, 195 * al)
            head_col = (255 * al, 248 * al, 220 * al) if i % 2 == 0 else (248 * al, 220 * al, 255 * al)
            for j in range(len(pts) - 1):
                cv2.line(glow, pts[j], pts[j + 1], col, th * 2 + 2, cv2.LINE_AA)
                cv2.line(core, pts[j], pts[j + 1], head_col, max(1, th - 1), cv2.LINE_AA)
            cv2.circle(glow, pts[0], th + 4, col, -1, cv2.LINE_AA)
            cv2.circle(core, pts[0], max(2, th), head_col, -1, cv2.LINE_AA)

        return np.clip(
            bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 10.0) * 0.72 + cv2.GaussianBlur(core, (0, 0), 1.5) * 0.88,
            0, 255,
        ).astype(np.uint8)


class ShadowSwarmWraithField:
    """Spiraling violet-emerald Shadow Worms (Ảnh Trùng Hồn Chú) & ghostly wraith rings for Marja's Ác Hồn."""
    def __init__(self, w: int, h: int, count: int = 28, seed: int = 1408):
        self.w, self.h, self.count = w, h, count
        rng = np.random.default_rng(seed)
        self.ph = rng.uniform(0.0, 1.0, count).astype(np.float32)
        self.rad = rng.uniform(0.16, 0.44, count).astype(np.float32)
        self.spd = rng.uniform(1.1, 2.0, count).astype(np.float32)
        self.y0 = rng.uniform(0.15 * h, 0.90 * h, count).astype(np.float32)
        self.thick = rng.uniform(2.8, 5.2, count).astype(np.float32)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        cx, cy = int(self.w * 0.50), int(self.h * 0.48)

        # 3 pulsing ghostly dark-violet & eerie emerald-cyan spectral wraith rings
        for k in range(3):
            cyc = (t * 1.05 + k * 0.333) % 1.0
            rx = int(self.w * (0.18 + 0.36 * cyc))
            ry = int(rx * 1.10)
            al = math.sin(math.pi * cyc) * 0.88
            col = (225 * al, 55 * al, 195 * al) if k % 2 == 0 else (165 * al, 245 * al, 95 * al)
            cv2.ellipse(glow, (cx, cy), (rx, ry), int((t * 60 + k * 45) % 360), 0, 260, col, 9, cv2.LINE_AA)
            cv2.ellipse(core, (cx, cy), (rx, ry), int((t * 60 + k * 45) % 360), 0, 260, (240 * al, 220 * al, 255 * al), 2, cv2.LINE_AA)

        # 28 undulating glowing Shadow Worms spiraling upward around Marja
        for i in range(self.count):
            cyc = (t * self.spd[i] + self.ph[i]) % 1.0
            ang = cyc * 2.2 * math.pi + i * 0.45
            r = self.w * self.rad[i] * (0.65 + 0.45 * math.sin(math.pi * cyc))
            y_cur = self.y0[i] - cyc * self.h * 0.32
            pts = []
            for s in range(4):
                a_s = ang - s * 0.22
                ys = y_cur + s * 22.0
                pts.append((int(cx + math.cos(a_s) * r), int((ys + math.sin(a_s) * 28.0) % self.h)))
            al = math.sin(math.pi * cyc) * 0.90
            th = max(2, int(self.thick[i] * (0.7 + 0.3 * al)))
            col = (225 * al, 65 * al, 195 * al) if i % 2 == 0 else (165 * al, 245 * al, 105 * al)
            head_col = (245 * al, 215 * al, 255 * al) if i % 2 == 0 else (215 * al, 255 * al, 235 * al)
            for j in range(len(pts) - 1):
                cv2.line(glow, pts[j], pts[j + 1], col, th * 2 + 2, cv2.LINE_AA)
                cv2.line(core, pts[j], pts[j + 1], head_col, max(1, th - 1), cv2.LINE_AA)
            cv2.circle(glow, pts[0], th + 4, col, -1, cv2.LINE_AA)
            cv2.circle(core, pts[0], max(2, th), head_col, -1, cv2.LINE_AA)

        return np.clip(
            bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 10.0) * 0.74 + cv2.GaussianBlur(core, (0, 0), 1.5) * 0.90,
            0, 255,
        ).astype(np.uint8)


class SoulLegionField:
    """Swirling translucent cyan-turquoise & violet radiant soul streaks and spirit halos for Kahlii's Binh Đoàn Linh Hồn."""
    def __init__(self, w: int, h: int, count: int = 30, seed: int = 1508):
        self.w, self.h, self.count = w, h, count
        rng = np.random.default_rng(seed)
        self.ph = rng.uniform(0.0, 1.0, count).astype(np.float32)
        self.rad = rng.uniform(0.14, 0.44, count).astype(np.float32)
        self.spd = rng.uniform(0.95, 1.75, count).astype(np.float32)
        self.y0 = rng.uniform(0.14 * h, 0.88 * h, count).astype(np.float32)
        self.thick = rng.uniform(2.5, 4.8, count).astype(np.float32)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        cx, cy = int(self.w * 0.50), int(self.h * 0.46)

        # Concentric glowing spirit halos expanding behind Kahlii
        for k in range(3):
            cyc = (t * 0.92 + k * 0.333) % 1.0
            rx = int(self.w * (0.16 + 0.36 * cyc))
            ry = int(rx * 1.08)
            al = math.sin(math.pi * cyc) * 0.86
            col = (245 * al, 225 * al, 110 * al) if k % 2 == 0 else (230 * al, 120 * al, 195 * al)
            cv2.ellipse(glow, (cx, cy), (rx, ry), int((t * 48 + k * 50) % 360), 0, 280, col, 9, cv2.LINE_AA)
            cv2.ellipse(core, (cx, cy), (rx, ry), int((t * 48 + k * 50) % 360), 0, 280, (250 * al, 245 * al, 255 * al), 2, cv2.LINE_AA)

        # 30 translucent cyan-turquoise and violet radiant soul streaks rising & converging
        for i in range(self.count):
            cyc = (t * self.spd[i] + self.ph[i]) % 1.0
            ang = cyc * 2.0 * math.pi + i * 0.42
            r = self.w * self.rad[i] * (0.70 + 0.35 * math.sin(math.pi * cyc))
            y_cur = self.y0[i] - cyc * self.h * 0.34
            pts = []
            for s in range(4):
                a_s = ang - s * 0.18
                ys = y_cur + s * 20.0
                pts.append((int(cx + math.cos(a_s) * r), int((ys + math.sin(a_s) * 24.0) % self.h)))
            al = math.sin(math.pi * cyc) * 0.90
            th = max(2, int(self.thick[i] * (0.7 + 0.3 * al)))
            col = (245 * al, 225 * al, 110 * al) if i % 2 == 0 else (230 * al, 120 * al, 195 * al)
            head_col = (255 * al, 248 * al, 220 * al) if i % 2 == 0 else (248 * al, 220 * al, 255 * al)
            for j in range(len(pts) - 1):
                cv2.line(glow, pts[j], pts[j + 1], col, th * 2 + 2, cv2.LINE_AA)
                cv2.line(core, pts[j], pts[j + 1], head_col, max(1, th - 1), cv2.LINE_AA)
            cv2.circle(glow, pts[0], th + 4, col, -1, cv2.LINE_AA)
            cv2.circle(core, pts[0], max(2, th), head_col, -1, cv2.LINE_AA)

        return np.clip(
            bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 10.0) * 0.72 + cv2.GaussianBlur(core, (0, 0), 1.5) * 0.88,
            0, 255,
        ).astype(np.uint8)


class DivineCataclysmField:
    """Radiant golden celestial light pillars, spinning Veda halo rings & sunbeams for Ilumia's Thần Trận."""
    def __init__(self, w: int, h: int, count: int = 26, seed: int = 1608):
        self.w, self.h, self.count = w, h, count
        rng = np.random.default_rng(seed)
        self.pillars = np.array((0.14, 0.30, 0.50, 0.70, 0.86), dtype=np.float32)
        self.ph = rng.uniform(0.0, 1.0, count).astype(np.float32)
        self.xs = rng.uniform(0.08, 0.92, count).astype(np.float32)
        self.spd = rng.uniform(0.95, 1.85, count).astype(np.float32)
        self.len_y = rng.uniform(110.0, 260.0, count).astype(np.float32)
        self.thick = rng.uniform(2.4, 5.0, count).astype(np.float32)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        cx, cy = int(self.w * 0.50), int(self.h * 0.38)
        pulse = 0.65 + 0.35 * math.sin(t * 5.0)

        xx = np.arange(self.w, dtype=np.float32)[None, :]
        yfade = np.linspace(1.0, 0.28, self.h, dtype=np.float32)[:, None]
        pillar_acc = np.zeros((self.h, self.w), dtype=np.float32)
        for pi, px in enumerate(self.pillars):
            p_al = 0.45 + 0.55 * math.sin(t * 4.2 + pi * 6.28 / len(self.pillars))
            sigma = self.w * (0.065 if pi == 2 else 0.036)
            amp = (34.0 if pi == 2 else 22.0) * p_al * pulse
            beam = np.exp(-0.5 * ((xx - px * self.w) / sigma) ** 2) * amp
            pillar_acc += beam * yfade
        glow += pillar_acc[:, :, None] * np.array((0.38, 0.86, 1.0), dtype=np.float32)

        for k in range(3):
            cyc = (t * 0.90 + k * 0.333) % 1.0
            rx = int(self.w * (0.18 + 0.28 * cyc))
            ry = int(rx * 1.04)
            al = math.sin(math.pi * cyc) * 0.92
            rot = int((t * (55 if k % 2 == 0 else -42) + k * 45) % 360)
            col = (95 * al, 222 * al, 255 * al) if k % 2 == 0 else (185 * al, 240 * al, 255 * al)
            cv2.ellipse(glow, (cx, cy), (rx, ry), 0, rot, rot + 310, col, 10, cv2.LINE_AA)
            cv2.ellipse(core, (cx, cy), (rx, ry), 0, rot, rot + 310, (235 * al, 252 * al, 255 * al), 2, cv2.LINE_AA)

        for r_idx in range(8):
            ang = t * 0.55 + r_idx * (math.pi / 4.0)
            r0, r1 = self.w * 0.14, self.w * (0.44 + 0.10 * math.sin(t * 3.8 + r_idx))
            p0 = (int(cx + math.cos(ang) * r0), int(cy + math.sin(ang) * r0))
            p1 = (int(cx + math.cos(ang) * r1), int(cy + math.sin(ang) * r1))
            cv2.line(glow, p0, p1, (90 * pulse, 218 * pulse, 255 * pulse), 7, cv2.LINE_AA)
            cv2.line(core, p0, p1, (235 * pulse, 252 * pulse, 255 * pulse), 2, cv2.LINE_AA)

        for i in range(self.count):
            cyc = (t * self.spd[i] + self.ph[i]) % 1.0
            y0 = int(self.h * (0.04 + 0.88 * cyc))
            y1 = max(0, y0 - int(self.len_y[i]))
            x = int(self.xs[i] * self.w)
            al = math.sin(math.pi * cyc) * 0.90
            th = max(2, int(self.thick[i]))
            cv2.line(glow, (x, y0), (x, y1), (105 * al, 224 * al, 255 * al), th * 2 + 2, cv2.LINE_AA)
            cv2.line(core, (x, y0), (x, y1), (215 * al, 245 * al, 255 * al), max(1, th - 1), cv2.LINE_AA)

        return np.clip(
            bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 10.0) * 0.72 + cv2.GaussianBlur(core, (0, 0), 1.5) * 0.90,
            0, 255,
        ).astype(np.uint8)


class InfernoBatsField:
    """Swirling violet-crimson demonic energy rings & circling Inferno Bats for Veera's Tiểu Quỷ."""
    def __init__(self, w: int, h: int, count: int = 24, seed: int = 1708):
        self.w, self.h, self.count = w, h, count
        rng = np.random.default_rng(seed)
        self.ph = rng.uniform(0.0, 1.0, count).astype(np.float32)
        self.rad = rng.uniform(0.16, 0.45, count).astype(np.float32)
        self.spd = rng.uniform(1.15, 2.05, count).astype(np.float32)
        self.y0 = rng.uniform(0.14 * h, 0.88 * h, count).astype(np.float32)
        self.thick = rng.uniform(2.6, 5.0, count).astype(np.float32)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        cx, cy = int(self.w * 0.50), int(self.h * 0.44)

        for k in range(3):
            cyc = (t * 1.05 + k * 0.333) % 1.0
            rx = int(self.w * (0.18 + 0.38 * cyc))
            ry = int(rx * 1.06)
            al = math.sin(math.pi * cyc) * 0.90
            rot = int((t * (68 if k % 2 == 0 else -54) + k * 60) % 360)
            col = (235 * al, 55 * al, 245 * al) if k % 2 == 0 else (155 * al, 45 * al, 255 * al)
            cv2.ellipse(glow, (cx, cy), (rx, ry), 0, rot, rot + 290, col, 10, cv2.LINE_AA)
            cv2.ellipse(core, (cx, cy), (rx, ry), 0, rot, rot + 290, (245 * al, 200 * al, 255 * al), 2, cv2.LINE_AA)

        for b in range(5):
            ang_b = t * 2.35 + b * (2.0 * math.pi / 5.0)
            rb_x = self.w * (0.28 + 0.08 * math.sin(t * 3.1 + b))
            rb_y = self.h * (0.14 + 0.05 * math.cos(t * 2.6 + b))
            pts = []
            for s in range(6):
                a_s = ang_b - s * 0.14
                px = int(cx + math.cos(a_s) * rb_x)
                py = int(cy + math.sin(a_s) * rb_y)
                pts.append((px, py))
            for j in range(len(pts) - 1):
                fade = 1.0 - j / len(pts)
                col_g = (220 * fade, 40 * fade, 255 * fade) if b % 2 == 0 else (140 * fade, 40 * fade, 255 * fade)
                cv2.line(glow, pts[j], pts[j + 1], col_g, max(4, 18 - j * 2), cv2.LINE_AA)
                cv2.line(core, pts[j], pts[j + 1], (255 * fade, 215 * fade, 255 * fade), max(2, 6 - j), cv2.LINE_AA)
            hx, hy = pts[0]
            cv2.circle(glow, (hx, hy), 22, (235, 65, 255), -1, cv2.LINE_AA)
            cv2.circle(core, (hx, hy), 8, (255, 232, 255), -1, cv2.LINE_AA)
            cv2.line(glow, (hx - 24, hy - 14), (hx, hy), (185, 50, 255), 8, cv2.LINE_AA)
            cv2.line(glow, (hx + 24, hy - 14), (hx, hy), (185, 50, 255), 8, cv2.LINE_AA)

        for i in range(self.count):
            cyc = (t * self.spd[i] + self.ph[i]) % 1.0
            ang = cyc * 2.0 * math.pi + i * 0.48
            r = self.w * self.rad[i] * (0.68 + 0.32 * math.sin(math.pi * cyc))
            y_cur = self.y0[i] - cyc * self.h * 0.32
            x0, y0 = int(cx + math.cos(ang) * r), int(y_cur % self.h)
            x1, y1 = int(cx + math.cos(ang - 0.24) * (r + 36)), int((y_cur + 42) % self.h)
            al = math.sin(math.pi * cyc) * 0.88
            th = max(2, int(self.thick[i] * (0.7 + 0.3 * al)))
            col = (230 * al, 55 * al, 240 * al) if i % 2 == 0 else (145 * al, 45 * al, 255 * al)
            cv2.line(glow, (x0, y0), (x1, y1), col, th * 2 + 2, cv2.LINE_AA)
            cv2.line(core, (x0, y0), (x1, y1), (245 * al, 215 * al, 255 * al), max(1, th - 1), cv2.LINE_AA)

        return np.clip(
            bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 10.0) * 0.74 + cv2.GaussianBlur(core, (0, 0), 1.5) * 0.90,
            0, 255,
        ).astype(np.uint8)


class PurgatoryLeapField:
    """Blazing molten hellfire Purgatory rune circle, lava pillars & demonic wing embers for Maloch's Luyện Ngục."""
    def __init__(self, w: int, h: int, count: int = 28, seed: int = 1808):
        self.w, self.h, self.count = w, h, count
        rng = np.random.default_rng(seed)
        self.ph = rng.uniform(0.0, 1.0, count).astype(np.float32)
        self.rad = rng.uniform(0.18, 0.48, count).astype(np.float32)
        self.spd = rng.uniform(1.10, 1.95, count).astype(np.float32)
        self.y0 = rng.uniform(0.16 * h, 0.92 * h, count).astype(np.float32)
        self.thick = rng.uniform(2.8, 5.4, count).astype(np.float32)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)

        # 1. Perspective molten Purgatory target rune circle pulsing on the arena floor below Maloch
        gx, gy = int(self.w * 0.50), int(self.h * 0.89)
        for k in range(3):
            cyc = (t * 0.95 + k * 0.333) % 1.0
            rx = int(self.w * (0.24 + 0.24 * cyc))
            ry = int(rx * 0.34)
            al = (0.45 + 0.55 * math.sin(math.pi * cyc)) * 0.92
            rot = int((t * (55 if k % 2 == 0 else -42) + k * 75) % 360)
            col_g = (35 * al, 105 * al, 255 * al) if k % 2 == 0 else (28 * al, 55 * al, 240 * al)
            cv2.ellipse(glow, (gx, gy), (rx, ry), 0, rot, rot + 280, col_g, 11, cv2.LINE_AA)
            cv2.ellipse(core, (gx, gy), (rx, ry), 0, rot, rot + 280, (170 * al, 225 * al, 255 * al), 2, cv2.LINE_AA)

        # 2. Rising flanking volcanic lava-fire streaks framing Maloch's soaring wings
        for side in (-1, 1):
            for p_idx in range(3):
                cyc = (t * (1.25 + 0.22 * p_idx) + p_idx * 0.31 + (0.17 if side > 0 else 0.0)) % 1.0
                px = int(self.w * (0.50 + side * (0.31 + 0.06 * p_idx)))
                y_bot = int(self.h * (0.94 - 0.52 * cyc))
                y_top = max(0, y_bot - int(self.h * (0.16 + 0.08 * math.sin(t * 4.0 + p_idx))))
                al = math.sin(math.pi * cyc) * 0.85
                cv2.line(glow, (px, y_bot), (px - side * 18, y_top), (30 * al, 95 * al, 255 * al), 14, cv2.LINE_AA)
                cv2.line(core, (px, y_bot), (px - side * 18, y_top), (185 * al, 232 * al, 255 * al), 3, cv2.LINE_AA)

        # 3. 28 swirling molten embers & crimson hellfire arcs surging around Maloch & Demon Blade
        cx, cy = int(self.w * 0.50), int(self.h * 0.42)
        for i in range(self.count):
            cyc = (t * self.spd[i] + self.ph[i]) % 1.0
            ang = cyc * 2.0 * math.pi + i * 0.45
            r = self.w * self.rad[i] * (0.65 + 0.40 * math.sin(math.pi * cyc))
            y_cur = self.y0[i] - cyc * self.h * 0.38
            x0, y0 = int(cx + math.cos(ang) * r), int(y_cur % self.h)
            x1, y1 = int(cx + math.cos(ang - 0.22) * (r + 34)), int((y_cur + 46) % self.h)
            al = math.sin(math.pi * cyc) * 0.90
            th = max(2, int(self.thick[i] * (0.7 + 0.3 * al)))
            col = (30 * al, 118 * al, 255 * al) if i % 2 == 0 else (45 * al, 55 * al, 245 * al)
            cv2.line(glow, (x0, y0), (x1, y1), col, th * 2 + 2, cv2.LINE_AA)
            cv2.line(core, (x0, y0), (x1, y1), (190 * al, 235 * al, 255 * al), max(1, th - 1), cv2.LINE_AA)

        return np.clip(
            bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 10.0) * 0.74 + cv2.GaussianBlur(core, (0, 0), 1.5) * 0.90,
            0, 255,
        ).astype(np.uint8)


class MagicPrisonField:
    """Geometric golden-violet arcane Magic Prison triangles, Matrix hex rings & dark lightning arcs for Aleister's Ngục Tù Vĩnh Hằng."""
    def __init__(self, w: int, h: int, count: int = 24, seed: int = 1908):
        self.w, self.h, self.count = w, h, count
        rng = np.random.default_rng(seed)
        self.ph = rng.uniform(0.0, 1.0, count).astype(np.float32)
        self.ang0 = rng.uniform(0.0, 2.0 * math.pi, count).astype(np.float32)
        self.rad = rng.uniform(0.18, 0.46, count).astype(np.float32)
        self.spd = rng.uniform(1.15, 2.05, count).astype(np.float32)
        self.seed = seed

    def _draw_poly(self, img: np.ndarray, cx: int, cy: int, r: float, sides: int, rot_rad: float, col: tuple, thick: int, squash_y: float = 1.0):
        pts = np.array(
            [
                [int(cx + math.cos(rot_rad + 2.0 * math.pi * k / sides) * r),
                 int(cy + math.sin(rot_rad + 2.0 * math.pi * k / sides) * r * squash_y)]
                for k in range(sides)
            ],
            dtype=np.int32,
        )
        cv2.polylines(img, [pts], True, col, thick, cv2.LINE_AA)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)

        # 1. Counter-rotating golden-violet Magic Prison triangular & hexagonal sigils centered around Aleister's hands
        cx, cy = int(self.w * 0.50), int(self.h * 0.44)
        for k in range(2):
            pu = 0.65 + 0.35 * math.sin(t * 4.2 + k * 1.7)
            r_tri = self.w * (0.29 + 0.06 * k + 0.018 * math.sin(t * 3.1 + k))
            rot = t * (0.65 if k == 0 else -0.52) + k * (math.pi / 3.0)
            col_g = (255 * pu, 90 * pu, 210 * pu) if k == 0 else (65 * pu, 215 * pu, 255 * pu)
            self._draw_poly(glow, cx, cy, r_tri, 3, rot, col_g, 11)
            self._draw_poly(core, cx, cy, r_tri, 3, rot, (225 * pu, 240 * pu, 255 * pu), 2)
        pu_h = 0.60 + 0.40 * math.sin(t * 3.6)
        self._draw_poly(glow, cx, cy, self.w * 0.41, 6, -t * 0.32, (240 * pu_h, 110 * pu_h, 235 * pu_h), 8)
        self._draw_poly(core, cx, cy, self.w * 0.41, 6, -t * 0.32, (200 * pu_h, 245 * pu_h, 255 * pu_h), 2)

        # 2. Perspective Matrix of Woe pulsing on the obsidian pillar floor beneath Aleister
        gx, gy = int(self.w * 0.50), int(self.h * 0.87)
        for k in range(2):
            cyc = (t * 0.88 + k * 0.5) % 1.0
            rx = int(self.w * (0.22 + 0.24 * cyc))
            ry = int(rx * 0.33)
            al = math.sin(math.pi * cyc) * 0.90
            col_m = (245 * al, 85 * al, 225 * al) if k == 0 else (70 * al, 225 * al, 255 * al)
            cv2.ellipse(glow, (gx, gy), (rx, ry), 0, 0, 360, col_m, 9, cv2.LINE_AA)
            self._draw_poly(glow, gx, gy, rx * 0.86, 6, t * (0.55 if k == 0 else -0.45), col_m, 7, squash_y=0.33)
            self._draw_poly(core, gx, gy, rx * 0.86, 6, t * (0.55 if k == 0 else -0.45), (210 * al, 245 * al, 255 * al), 2, squash_y=0.33)

        # 3. Crackling jagged arcane lightning bolts & glowing rune sparks spiraling inward
        frame_rng = np.random.default_rng(self.seed + int(t * 14.0))
        for b in range(6):
            ang = t * 1.1 + b * (math.pi / 3.0)
            r_out = self.w * 0.46
            r_in = self.w * 0.14
            pts = []
            for s in range(5):
                frac = s / 4.0
                r_cur = r_out * (1.0 - frac) + r_in * frac
                jit = 0.0 if s in (0, 4) else float(frame_rng.uniform(-24.0, 24.0))
                px = int(cx + math.cos(ang) * r_cur + (-math.sin(ang)) * jit)
                py = int(cy + math.sin(ang) * r_cur * 1.25 + math.cos(ang) * jit)
                pts.append([px, py])
            al = 0.55 + 0.45 * math.sin(t * 12.0 + b * 1.9)
            arr = np.array(pts, dtype=np.int32)
            col_l = (255 * al, 105 * al, 235 * al) if b % 2 == 0 else (75 * al, 225 * al, 255 * al)
            cv2.polylines(glow, [arr], False, col_l, 9, cv2.LINE_AA)
            cv2.polylines(core, [arr], False, (240 * al, 250 * al, 255 * al), 2, cv2.LINE_AA)

        for i in range(self.count):
            cyc = (t * self.spd[i] + self.ph[i]) % 1.0
            ang = self.ang0[i] + cyc * 3.1
            r = self.w * self.rad[i] * (1.05 - 0.55 * cyc)
            x0, y0 = int(cx + math.cos(ang) * r), int(cy + math.sin(ang) * r * 1.35)
            al = math.sin(math.pi * cyc) * 0.90
            col_s = (250 * al, 110 * al, 240 * al) if i % 2 == 0 else (80 * al, 235 * al, 255 * al)
            cv2.circle(glow, (x0, y0), 7, col_s, -1, cv2.LINE_AA)
            cv2.circle(core, (x0, y0), 2, (235 * al, 250 * al, 255 * al), -1, cv2.LINE_AA)

        return np.clip(
            bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 9.0) * 0.72 + cv2.GaussianBlur(core, (0, 0), 1.4) * 0.92,
            0, 255,
        ).astype(np.uint8)


class ThunderbirdField:
    """Supercharged celestial storm bolts, target-lock beam, 5 rapid Thunderclap orbs & high-voltage plasma arcs for Tulen's Lôi Điểu."""
    def __init__(self, w: int, h: int, count: int = 42, seed: int = 2008):
        self.w, self.h, self.count = w, h, count
        rng = np.random.default_rng(seed)
        self.ph = rng.uniform(0.0, 1.0, count).astype(np.float32)
        self.ang0 = rng.uniform(0.0, 2.0 * math.pi, count).astype(np.float32)
        self.rad = rng.uniform(0.14, 0.49, count).astype(np.float32)
        self.spd = rng.uniform(1.6, 2.9, count).astype(np.float32)
        self.seed = seed

    def _bolt(self, glow: np.ndarray, core: np.ndarray, p0: tuple[float, float], p1: tuple[float, float], segs: int, jit: float, col_g: tuple, w_g: int, w_c: int, rng):
        pts = []
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        ln = max(1.0, math.hypot(dx, dy))
        nx, ny = -dy / ln, dx / ln
        for s in range(segs + 1):
            frac = s / float(segs)
            off = 0.0 if s in (0, segs) else float(rng.uniform(-jit, jit))
            pts.append([int(p0[0] + dx * frac + nx * off), int(p0[1] + dy * frac + ny * off)])
        arr = np.array(pts, dtype=np.int32)
        cv2.polylines(glow, [arr], False, col_g, w_g, cv2.LINE_AA)
        cv2.polylines(core, [arr], False, (255, 252, 245), w_c, cv2.LINE_AA)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        frame_rng = np.random.default_rng(self.seed + int(t * 18.0))

        # 1. Sky-splitting storm thunderbolts flashing down from upper clouds
        for s_idx in range(3):
            flash = max(0.0, math.sin(t * (7.5 + s_idx * 2.1) + s_idx * 2.4)) ** 3
            if flash > 0.22:
                sx = self.w * (0.14 + 0.36 * s_idx + 0.06 * math.sin(t * 3.0 + s_idx))
                ex = sx + float(frame_rng.uniform(-110, 110))
                ey = self.h * (0.28 + 0.14 * (s_idx % 2))
                self._bolt(glow, core, (sx, 0.0), (ex, ey), 7, 34.0, (255 * flash, 220 * flash, 90 * flash), 11, 3, frame_rng)

        # 2. Pulsing Celestial Halo behind Tulen's shoulders
        hx, hy = int(self.w * 0.50), int(self.h * 0.36)
        pu = 0.70 + 0.30 * math.sin(t * 6.4)
        r_halo = int(self.w * (0.285 + 0.018 * math.sin(t * 4.5)))
        cv2.circle(glow, (hx, hy), r_halo, (255 * pu, 215 * pu, 75 * pu), 14, cv2.LINE_AA)
        cv2.circle(core, (hx, hy), r_halo, (255 * pu, 250 * pu, 230 * pu), 3, cv2.LINE_AA)

        # 3. Blazing electric target-lock beam & concentric pulses streaming out from Tulen's extended right palm
        bp0 = (self.w * 0.33, self.h * 0.45)
        bp1 = (0.0, self.h * 0.62)
        b_pu = 0.72 + 0.28 * math.sin(t * 14.0)
        cv2.line(glow, (int(bp0[0]), int(bp0[1])), (int(bp1[0]), int(bp1[1])), (255 * b_pu, 228 * b_pu, 95 * b_pu), 22, cv2.LINE_AA)
        cv2.line(core, (int(bp0[0]), int(bp0[1])), (int(bp1[0]), int(bp1[1])), (255 * b_pu, 254 * b_pu, 245 * b_pu), 5, cv2.LINE_AA)
        self._bolt(glow, core, bp0, bp1, 6, 22.0, (255 * b_pu, 235 * b_pu, 120 * b_pu), 10, 2, frame_rng)
        for rk in range(3):
            rcyc = (t * 2.1 + rk * 0.33) % 1.0
            rx = int(bp0[0] + (bp1[0] - bp0[0]) * rcyc)
            ry = int(bp0[1] + (bp1[1] - bp0[1]) * rcyc)
            rr = int(18 + 38 * (1.0 - rcyc))
            ral = math.sin(math.pi * rcyc) * 0.92
            cv2.circle(glow, (rx, ry), rr, (255 * ral, 230 * ral, 110 * ral), 5, cv2.LINE_AA)
            cv2.circle(core, (rx, ry), rr, (255 * ral, 252 * ral, 240 * ral), 2, cv2.LINE_AA)

        # 4. Five high-velocity orbiting Thunderclap (Lôi Điện) plasma orbs with roaring electric trails
        ox_c, oy_c = int(self.w * 0.50), int(self.h * 0.47)
        for k in range(5):
            ang = t * 3.6 + k * (2.0 * math.pi / 5.0)
            ox = int(ox_c + math.cos(ang) * self.w * 0.35)
            oy = int(oy_c + math.sin(ang) * self.w * 0.15)
            depth = 0.75 + 0.25 * math.sin(ang)
            cv2.circle(glow, (ox, oy), int(26 * depth), (255 * depth, 225 * depth, 100 * depth), -1, cv2.LINE_AA)
            cv2.circle(core, (ox, oy), int(9 * depth), (255 * depth, 254 * depth, 245 * depth), -1, cv2.LINE_AA)
            t_pts = [[int(ox_c + math.cos(ang - s * 0.14) * self.w * 0.35), int(oy_c + math.sin(ang - s * 0.14) * self.w * 0.15)] for s in range(7)]
            cv2.polylines(glow, [np.array(t_pts, dtype=np.int32)], False, (255 * depth, 205 * depth, 70 * depth), 8, cv2.LINE_AA)
            cv2.polylines(core, [np.array(t_pts[:4], dtype=np.int32)], False, (255 * depth, 250 * depth, 235 * depth), 2, cv2.LINE_AA)

        # 5. Nine fierce jagged lightning arcs surging across wings & body
        for b in range(9):
            ang = t * 1.9 + b * (2.0 * math.pi / 9.0)
            p_out = (hx + math.cos(ang) * self.w * 0.50, hy + math.sin(ang) * self.w * 0.64)
            p_in = (hx + math.cos(ang) * self.w * 0.12, hy + math.sin(ang) * self.w * 0.16)
            al = 0.60 + 0.40 * math.sin(t * 16.0 + b * 2.1)
            col_l = (255 * al, 228 * al, 95 * al) if b % 2 == 0 else (255 * al, 185 * al, 65 * al)
            self._bolt(glow, core, p_out, p_in, 6, 30.0, col_l, 10, 2, frame_rng)

        # 6. High-speed swirling plasma lightning sparks
        for i in range(self.count):
            cyc = (t * self.spd[i] + self.ph[i]) % 1.0
            ang = self.ang0[i] + cyc * 3.4
            r = self.w * self.rad[i] * (1.10 - 0.56 * cyc)
            x0, y0 = int(ox_c + math.cos(ang) * r), int(oy_c + math.sin(ang) * r * 1.42)
            x1, y1 = int(ox_c + math.cos(ang - 0.18) * (r + 24)), int(oy_c + math.sin(ang - 0.18) * (r + 24) * 1.42)
            al = math.sin(math.pi * cyc) * 0.95
            col_s = (255 * al, 230 * al, 110 * al) if i % 2 == 0 else (200 * al, 245 * al, 255 * al)
            cv2.line(glow, (x0, y0), (x1, y1), col_s, 7, cv2.LINE_AA)
            cv2.line(core, (x0, y0), (x1, y1), (255 * al, 254 * al, 248 * al), 2, cv2.LINE_AA)

        return np.clip(
            bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 10.0) * 0.80 + cv2.GaussianBlur(core, (0, 0), 1.5) * 0.96,
            0, 255,
        ).astype(np.uint8)


class ThunderCombatField:
    """Real-time 1080p high-voltage electric combat VFX overlay for Level D Tulen action scenes (`cone`, `blink`, `impact`, `aftermath`)."""
    def __init__(self, w: int, h: int, mode: str = "cone", seed: int = 2050):
        self.w, self.h, self.mode, self.seed = w, h, mode, seed
        rng = np.random.default_rng(seed)
        self.n = 44 if mode == "impact" else 30
        self.ph = rng.uniform(0.0, 1.0, self.n).astype(np.float32)
        self.ang = rng.uniform(0.0, 2.0 * math.pi, self.n).astype(np.float32)
        self.spd = rng.uniform(1.4, 2.8, self.n).astype(np.float32)
        self.rad = rng.uniform(0.10, 0.46, self.n).astype(np.float32)

    def _bolt(self, glow: np.ndarray, core: np.ndarray, p0: tuple[float, float], p1: tuple[float, float], segs: int, jit: float, al: float, w_g: int, w_c: int, rng):
        pts = []
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        ln = max(1.0, math.hypot(dx, dy))
        nx, ny = -dy / ln, dx / ln
        for s in range(segs + 1):
            frac = s / float(segs)
            off = 0.0 if s in (0, segs) else float(rng.uniform(-jit, jit))
            pts.append([int(p0[0] + dx * frac + nx * off), int(p0[1] + dy * frac + ny * off)])
        arr = np.array(pts, dtype=np.int32)
        cv2.polylines(glow, [arr], False, (255 * al, 224 * al, 92 * al), w_g, cv2.LINE_AA)
        cv2.polylines(core, [arr], False, (255 * al, 253 * al, 245 * al), w_c, cv2.LINE_AA)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        rng = np.random.default_rng(self.seed + int(t * 20.0))

        if self.mode == "cone":
            # Aggressive diagonal triple lightning surge from Tulen's palm -> blasted knights lower-right
            src = (self.w * 0.50, self.h * 0.37)
            targets = [(self.w * 0.78, self.h * 0.56), (self.w * 0.78, self.h * 0.70), (self.w * 0.88, self.h * 0.78)]
            for idx, dst in enumerate(targets):
                al = 0.62 + 0.38 * math.sin(t * 17.0 + idx * 1.9)
                self._bolt(glow, core, src, dst, 7, 26.0, al, 11, 3, rng)
                self._bolt(glow, core, src, dst, 5, 42.0, al * 0.65, 6, 1, rng)
            # High-voltage impact spark bursts around lower-right knights
            icx, icy = int(self.w * 0.76), int(self.h * 0.64)
            for i in range(self.n):
                cyc = (t * self.spd[i] + self.ph[i]) % 1.0
                r0 = self.w * (0.04 + 0.34 * cyc)
                r1 = r0 + 34
                x0, y0 = int(icx + math.cos(self.ang[i]) * r0), int(icy + math.sin(self.ang[i]) * r0 * 1.2)
                x1, y1 = int(icx + math.cos(self.ang[i]) * r1), int(icy + math.sin(self.ang[i]) * r1 * 1.2)
                al = math.sin(math.pi * cyc) * 0.92
                cv2.line(glow, (x0, y0), (x1, y1), (255 * al, 225 * al, 100 * al), 6, cv2.LINE_AA)
                cv2.line(core, (x0, y0), (x1, y1), (255 * al, 254 * al, 245 * al), 2, cv2.LINE_AA)

        elif self.mode == "blink":
            # Supersonic lightning blink speed-streaks from mid-left afterimage -> upper-right Tulen
            for k in range(5):
                cyc = (t * 2.8 + k * 0.2) % 1.0
                y_off = (k - 2) * 28.0
                p0 = (self.w * (0.28 + 0.20 * cyc), self.h * 0.37 + y_off)
                p1 = (self.w * (0.50 + 0.16 * cyc), self.h * 0.27 + y_off * 0.7)
                al = math.sin(math.pi * cyc) * 0.82
                cv2.line(glow, (int(p0[0]), int(p0[1])), (int(p1[0]), int(p1[1])), (255 * al, 232 * al, 110 * al), 8, cv2.LINE_AA)
                cv2.line(core, (int(p0[0]), int(p0[1])), (int(p1[0]), int(p1[1])), (255 * al, 254 * al, 245 * al), 2, cv2.LINE_AA)
            # Multiple homing lightning bolts whipping down from Tulen & his 5 orbs into shattering shield
            orb_pts = [(0.48, 0.28), (0.51, 0.38), (0.87, 0.36), (0.72, 0.19)]
            shield_dst = (self.w * 0.44, self.h * 0.71)
            for idx, (ox, oy) in enumerate(orb_pts):
                al = 0.58 + 0.42 * math.sin(t * 19.0 + idx * 1.7)
                self._bolt(glow, core, (self.w * ox, self.h * oy), shield_dst, 7, 28.0, al, 10, 3, rng)
            # Shattering shield plasma-and-metal sparks bursting outward
            icx, icy = int(self.w * 0.48), int(self.h * 0.71)
            for i in range(self.n):
                cyc = (t * self.spd[i] + self.ph[i]) % 1.0
                r0 = self.w * (0.04 + 0.36 * cyc)
                r1 = r0 + 36
                x0, y0 = int(icx + math.cos(self.ang[i]) * r0), int(icy + math.sin(self.ang[i]) * r0 * 1.15)
                x1, y1 = int(icx + math.cos(self.ang[i]) * r1), int(icy + math.sin(self.ang[i]) * r1 * 1.15)
                al = math.sin(math.pi * cyc) * 0.92
                col = (255 * al, 225 * al, 95 * al) if i % 3 != 0 else (85 * al, 185 * al, 255 * al)
                cv2.line(glow, (x0, y0), (x1, y1), col, 6, cv2.LINE_AA)
                cv2.line(core, (x0, y0), (x1, y1), (255 * al, 254 * al, 245 * al), 2, cv2.LINE_AA)

        elif self.mode == "impact":
            # Cataclysmic Thunderbird dive shockwave rings at crater + chest lightning explosion + 6 chain-lightning slashes
            gx, gy = int(self.w * 0.54), int(self.h * 0.87)
            cx, cy = int(self.w * 0.62), int(self.h * 0.61)
            # Expanding concentric plasma shockwave rings rippling out of the shattered marble crater
            for k in range(3):
                cyc = (t * 1.45 + k * 0.33) % 1.0
                rx = int(self.w * (0.14 + 0.44 * cyc))
                ry = int(rx * 0.36)
                al = math.sin(math.pi * cyc) * 0.96
                cv2.ellipse(glow, (gx, gy), (rx, ry), 0, 0, 360, (255 * al, 232 * al, 105 * al), 14, cv2.LINE_AA)
                cv2.ellipse(core, (gx, gy), (rx, ry), 0, 0, 360, (255 * al, 254 * al, 248 * al), 3, cv2.LINE_AA)
            # Primary Thunderbird-talons -> Warlord-chest -> Crater vertical-diagonal lightning lance
            p_al = 0.76 + 0.24 * math.sin(t * 22.0)
            self._bolt(glow, core, (self.w * 0.48, self.h * 0.36), (float(cx), float(cy)), 7, 32.0, p_al, 15, 4, rng)
            self._bolt(glow, core, (float(cx), float(cy)), (float(gx), float(gy)), 6, 28.0, p_al, 13, 3, rng)
            # 6 ferocious chain-lightning bolts slashing outward from Warlord's shattering chest across flanking enemies
            for b in range(6):
                bang = b * (math.pi / 3.0) + 0.25 + 0.14 * math.sin(t * 10.0 + b)
                ex = cx + math.cos(bang) * self.w * 0.48
                ey = cy + math.sin(bang) * self.h * 0.24
                bal = 0.64 + 0.36 * math.sin(t * 18.0 + b * 2.3)
                self._bolt(glow, core, (float(cx), float(cy)), (ex, ey), 6, 30.0, bal, 10, 3, rng)
            # 44 high-speed radial electric plasma streaks exploding outward from chest & crater
            for i in range(self.n):
                cyc = (t * self.spd[i] + self.ph[i]) % 1.0
                ox, oy = (cx, cy) if i % 2 == 0 else (gx, gy)
                r0 = self.w * (0.05 + 0.46 * cyc)
                r1 = r0 + 44
                x0, y0 = int(ox + math.cos(self.ang[i]) * r0), int(oy + math.sin(self.ang[i]) * r0 * 1.12)
                x1, y1 = int(ox + math.cos(self.ang[i]) * r1), int(oy + math.sin(self.ang[i]) * r1 * 1.12)
                al = math.sin(math.pi * cyc) * 0.96
                cv2.line(glow, (x0, y0), (x1, y1), (255 * al, 228 * al, 105 * al), 7, cv2.LINE_AA)
                cv2.line(core, (x0, y0), (x1, y1), (255 * al, 254 * al, 248 * al), 2, cv2.LINE_AA)

        elif self.mode == "aftermath":
            # Distant crackling sky lightning + residual cyan ground arcs across Mt. Orphean
            for s_idx in range(2):
                fl = max(0.0, math.sin(t * (5.2 + s_idx * 1.8) + s_idx * 2.1)) ** 4
                if fl > 0.25:
                    sx = self.w * (0.22 + 0.56 * s_idx)
                    self._bolt(glow, core, (sx, 0.0), (sx + float(rng.uniform(-90, 90)), self.h * 0.26), 6, 32.0, fl * 0.9, 10, 2, rng)
            for i in range(20):
                cyc = (t * (0.8 + 0.5 * self.ph[i]) + self.ph[i]) % 1.0
                px = int(self.w * (0.12 + 0.76 * ((i * 0.173) % 1.0)))
                py = int(self.h * (0.88 - 0.58 * cyc))
                al = math.sin(math.pi * cyc) * 0.85
                cv2.circle(glow, (px, py), 8, (255 * al, 225 * al, 95 * al), -1, cv2.LINE_AA)
                cv2.circle(core, (px, py), 2, (255 * al, 252 * al, 242 * al), -1, cv2.LINE_AA)

        gain_g = 0.82 if self.mode == "impact" else 0.74
        return np.clip(
            bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 9.0) * gain_g + cv2.GaussianBlur(core, (0, 0), 1.4) * 0.94,
            0, 255,
        ).astype(np.uint8)


class MythicSchismClimaxField:
    """16:9 Grand Climax VFX for S2A_MOVIE: Dual-Form Edras parting Celestial Gold Light (left) & Abyssal Crimson-Violet Lightning (right) with 3 soaring sword beams."""
    def __init__(self, w: int, h: int, count: int = 38, seed: int = 2027):
        self.w, self.h, self.count = w, h, count
        rng = np.random.default_rng(seed)
        self.xs = rng.uniform(0.04 * w, 0.96 * w, count).astype(np.float32)
        self.ys = rng.uniform(0.10 * h, 0.92 * h, count).astype(np.float32)
        self.ph = rng.uniform(0.0, 1.0, count).astype(np.float32)
        self.len_s = rng.uniform(110.0, 260.0, count).astype(np.float32)
        self.thick = rng.uniform(2.5, 5.5, count).astype(np.float32)

    def _bolt(self, glow: np.ndarray, core: np.ndarray, p0: tuple[float, float], p1: tuple[float, float], segs: int, jit: float, col_g: tuple[float, float, float], rng):
        pts = [p0]
        for s in range(1, segs):
            u = s / segs
            px = p0[0] + (p1[0] - p0[0]) * u + float(rng.uniform(-jit, jit))
            py = p0[1] + (p1[1] - p0[1]) * u + float(rng.uniform(-jit * 0.65, jit * 0.65))
            pts.append((px, py))
        pts.append(p1)
        for a, b in zip(pts[:-1], pts[1:]):
            ia, ib = (int(a[0]), int(a[1])), (int(b[0]), int(b[1]))
            cv2.line(glow, ia, ib, col_g, 11, cv2.LINE_AA)
            cv2.line(core, ia, ib, (255, 225, 252), 2, cv2.LINE_AA)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        cx, cy = int(self.w * 0.50), int(self.h * 0.48)
        for k in range(3):
            cyc = (t * 1.05 + k * 0.333) % 1.0
            rx, ry = int(self.w * (0.16 + 0.34 * cyc)), int(self.h * (0.20 + 0.36 * cyc))
            al = math.sin(math.pi * cyc) * 0.94
            ang = int((t * 115.0 + k * 120.0) % 360)
            cv2.ellipse(glow, (int(self.w * 0.44), cy), (rx, ry), -8 + k * 8, ang, ang + 170, (82 * al, 218 * al, 255 * al), 11, cv2.LINE_AA)
            cv2.ellipse(core, (int(self.w * 0.44), cy), (rx, ry), -8 + k * 8, ang, ang + 170, (225 * al, 250 * al, 255 * al), 2, cv2.LINE_AA)
            cv2.ellipse(glow, (int(self.w * 0.56), cy), (rx, ry), 8 - k * 8, ang + 180, ang + 350, (238 * al, 62 * al, 198 * al), 11, cv2.LINE_AA)
            cv2.ellipse(core, (int(self.w * 0.56), cy), (rx, ry), 8 - k * 8, ang + 180, ang + 350, (255 * al, 195 * al, 245 * al), 2, cv2.LINE_AA)
        for bi, (bx_f, col_g) in enumerate([(0.30, (85, 220, 255)), (0.50, (190, 232, 255)), (0.70, (240, 72, 205))]):
            bcyc = (t * 1.42 + bi * 0.25) % 1.0
            bal = math.sin(math.pi * bcyc) * 0.92
            x0, y0 = int(self.w * bx_f), int(self.h * (0.90 - 0.22 * bcyc))
            x1, y1 = int(cx + (bx_f - 0.50) * self.w * 0.52), int(self.h * 0.05)
            cv2.line(glow, (x0, y0), (x1, y1), tuple(c * bal for c in col_g), 20, cv2.LINE_AA)
            cv2.line(core, (x0, y0), (x1, y1), (242 * bal, 248 * bal, 255 * bal), 4, cv2.LINE_AA)
        rng = np.random.default_rng(int(t * 12) + 2027)
        for bi in range(2):
            bal = 0.55 + 0.45 * math.sin(t * 9.0 + bi * 2.1)
            self._bolt(glow, core, (self.w * (0.64 + 0.14 * bi), self.h * 0.08), (self.w * (0.56 + 0.16 * bi), self.h * 0.78), 7, 34.0, (240 * bal, 68 * bal, 215 * bal), rng)
        for i in range(self.count):
            cyc = (t * 1.35 + self.ph[i]) % 1.0
            x0, y0 = int(self.xs[i] + math.sin(t * 2.6 + i) * 26.0), int((self.ys[i] - cyc * self.h * 0.36) % self.h)
            x1, y1 = int(x0 + math.cos(t * 2.0 + i) * 36.0), int(y0 - self.len_s[i] * 0.48)
            al, th = math.sin(math.pi * cyc), max(2, int(self.thick[i] * math.sin(math.pi * cyc)))
            col = (85 * al, 218 * al, 255 * al) if x0 < cx else (238 * al, 64 * al, 200 * al)
            cv2.line(glow, (x0, y0), (x1, y1), col, th * 2 + 2, cv2.LINE_AA)
            cv2.line(core, (x0, y0), (x1, y1), (245 * al, 248 * al, 255 * al), max(1, th - 1), cv2.LINE_AA)
        return np.clip(bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 10.0) * 0.74 + cv2.GaussianBlur(core, (0, 0), 1.5) * 0.90, 0, 255).astype(np.uint8)


class SolarArrowField:
    """Blazing golden sunburst halo, converging celestial sunbeams & solar corona energy for Yorn's Tên Thần."""
    def __init__(self, w: int, h: int, count: int = 44, seed: int = 2108):
        self.w, self.h, self.count = w, h, count
        rng = np.random.default_rng(seed)
        self.ph = rng.uniform(0.0, 1.0, count).astype(np.float32)
        self.ang = rng.uniform(0.0, 2.0 * math.pi, count).astype(np.float32)
        self.rad = rng.uniform(0.12, 0.48, count).astype(np.float32)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        cx, cy = int(self.w * 0.52), int(self.h * 0.44)
        for k in range(3):
            cyc = (t * 1.15 + k * 0.333) % 1.0
            rx = int(min(self.w, self.h) * (0.14 + 0.32 * cyc))
            al = math.sin(math.pi * cyc) * 0.92
            rot = int((t * (90 if k % 2 == 0 else -75) + k * 60) % 360)
            cv2.ellipse(glow, (cx, cy), (rx, rx), 0, rot, rot + 280, (70 * al, 205 * al, 255 * al), 11, cv2.LINE_AA)
            cv2.ellipse(core, (cx, cy), (rx, rx), 0, rot, rot + 280, (225 * al, 248 * al, 255 * al), 2, cv2.LINE_AA)
        for i in range(12):
            ang = t * 0.55 + i * (2.0 * math.pi / 12.0)
            r0, r1 = min(self.w, self.h) * 0.08, min(self.w, self.h) * (0.36 + 0.14 * math.sin(t * 3.2 + i))
            p0 = (int(cx + math.cos(ang) * r0), int(cy + math.sin(ang) * r0))
            p1 = (int(cx + math.cos(ang) * r1), int(cy + math.sin(ang) * r1))
            cv2.line(glow, p0, p1, (65, 208, 255), 10, cv2.LINE_AA)
            cv2.line(core, p0, p1, (235, 250, 255), 2, cv2.LINE_AA)
        for i in range(self.count):
            cyc = (t * 1.65 + self.ph[i]) % 1.0
            r = min(self.w, self.h) * self.rad[i] * (1.0 - 0.72 * cyc)
            a = self.ang[i] + t * 0.4
            x0, y0 = int(cx + math.cos(a) * r), int(cy + math.sin(a) * r)
            x1, y1 = int(cx + math.cos(a) * (r + 58)), int(cy + math.sin(a) * (r + 58))
            al = math.sin(math.pi * cyc)
            cv2.line(glow, (x0, y0), (x1, y1), (75 * al, 215 * al, 255 * al), 6, cv2.LINE_AA)
            cv2.line(core, (x0, y0), (x1, y1), (242 * al, 252 * al, 255 * al), 2, cv2.LINE_AA)
        return np.clip(bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 9.0) * 0.76 + cv2.GaussianBlur(core, (0, 0), 1.4) * 0.92, 0, 255).astype(np.uint8)


class SolarCombatField:
    """Real-time 1080p golden solar archery combat VFX overlay (`burst`, `rain`, `impact`, `aftermath`) for Yorn."""
    def __init__(self, w: int, h: int, mode: str = "impact", seed: int = 2150):
        self.w, self.h, self.mode = w, h, mode
        rng = np.random.default_rng(seed)
        self.ph = rng.uniform(0.0, 1.0, 36).astype(np.float32)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        if self.mode == "burst":
            for k in range(7):
                cyc = (t * 2.4 + k * 0.14) % 1.0
                al = math.sin(math.pi * cyc) * 0.95
                x0, y0 = int(self.w * (0.16 + 0.65 * cyc)), int(self.h * (0.34 + 0.05 * k))
                cv2.line(glow, (x0, y0), (x0 + 180, y0 + 18), (65 * al, 212 * al, 255 * al), 11, cv2.LINE_AA)
                cv2.line(core, (x0, y0), (x0 + 180, y0 + 18), (240 * al, 252 * al, 255 * al), 3, cv2.LINE_AA)
        elif self.mode == "rain":
            for k in range(22):
                cyc = (t * 2.1 + self.ph[k]) % 1.0
                al = math.sin(math.pi * cyc) * 0.92
                x0 = int(self.w * (0.10 + 0.80 * ((k * 0.137) % 1.0)) - 120 * cyc)
                y0 = int(self.h * (-0.08 + 1.08 * cyc))
                cv2.line(glow, (x0, y0), (x0 - 48, y0 + 125), (72 * al, 215 * al, 255 * al), 9, cv2.LINE_AA)
                cv2.line(core, (x0, y0), (x0 - 48, y0 + 125), (242 * al, 252 * al, 255 * al), 2, cv2.LINE_AA)
        elif self.mode == "impact":
            cx, cy = int(self.w * 0.56), int(self.h * 0.50)
            for k in range(3):
                cyc = (t * 1.45 + k * 0.30) % 1.0
                rx = int(min(self.w, self.h) * (0.12 + 0.54 * cyc))
                al = math.sin(math.pi * cyc) * 0.96
                cv2.circle(glow, (cx, cy), rx, (72 * al, 215 * al, 255 * al), 14, cv2.LINE_AA)
                cv2.circle(core, (cx, cy), rx, (242 * al, 252 * al, 255 * al), 3, cv2.LINE_AA)
            cv2.line(glow, (0, int(self.h * 0.38)), (self.w, int(self.h * 0.54)), (85, 222, 255), 28, cv2.LINE_AA)
            cv2.line(core, (0, int(self.h * 0.38)), (self.w, int(self.h * 0.54)), (248, 254, 255), 6, cv2.LINE_AA)
        else:
            for k in range(18):
                cyc = (t * 0.8 + self.ph[k]) % 1.0
                al = math.sin(math.pi * cyc) * 0.82
                px, py = int(self.w * ((k * 0.193) % 1.0)), int(self.h * (0.90 - 0.58 * cyc))
                cv2.circle(glow, (px, py), 9, (80 * al, 218 * al, 255 * al), -1, cv2.LINE_AA)
                cv2.circle(core, (px, py), 2, (248 * al, 252 * al, 255 * al), -1, cv2.LINE_AA)
        return np.clip(bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 9.0) * 0.78 + cv2.GaussianBlur(core, (0, 0), 1.4) * 0.92, 0, 255).astype(np.uint8)


class ChronoVortexField:
    """Celestial golden-aqua astronomical clockwork rings, rotating clock hands & stardust sand vortex for Alice's Dòng Chảy Thời Không."""
    def __init__(self, w: int, h: int, count: int = 44, seed: int = 2208):
        self.w, self.h, self.count = w, h, count
        rng = np.random.default_rng(seed)
        self.ph = rng.uniform(0.0, 1.0, count).astype(np.float32)
        self.ang = rng.uniform(0.0, 2.0 * math.pi, count).astype(np.float32)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        cx, cy = int(self.w * 0.50), int(self.h * 0.50)
        base = min(self.w, self.h)
        for k, (rf, spd, col) in enumerate([(0.24, 52, (225, 240, 115)), (0.36, -38, (110, 224, 255)), (0.46, 26, (215, 242, 130))]):
            r = int(base * rf)
            rot = int((t * spd + k * 45) % 360)
            cv2.ellipse(glow, (cx, cy), (r, r), 0, rot, rot + 305, col, 9, cv2.LINE_AA)
            cv2.ellipse(core, (cx, cy), (r, r), 0, rot, rot + 305, (242, 252, 232), 2, cv2.LINE_AA)
        # 12 clock dial ticks + twin rotating hands
        for h_i in range(12):
            a = h_i * (2.0 * math.pi / 12.0) + t * 0.18
            p0 = (int(cx + math.cos(a) * base * 0.31), int(cy + math.sin(a) * base * 0.31))
            p1 = (int(cx + math.cos(a) * base * 0.39), int(cy + math.sin(a) * base * 0.39))
            cv2.line(glow, p0, p1, (145, 234, 255), 6, cv2.LINE_AA)
            cv2.line(core, p0, p1, (245, 252, 255), 2, cv2.LINE_AA)
        for spd, l_f in [(0.85, 0.22), (2.4, 0.33)]:
            a = -math.pi * 0.5 + t * spd
            pe = (int(cx + math.cos(a) * base * l_f), int(cy + math.sin(a) * base * l_f))
            cv2.line(glow, (cx, cy), pe, (135, 235, 255), 10, cv2.LINE_AA)
            cv2.line(core, (cx, cy), pe, (252, 255, 245), 3, cv2.LINE_AA)
        return np.clip(bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 9.0) * 0.74 + cv2.GaussianBlur(core, (0, 0), 1.4) * 0.90, 0, 255).astype(np.uint8)


class ChronoCombatField:
    """Real-time 1080p golden-aqua chronomancy combat VFX overlay (`burst`, `glide`, `shield`, `mortar`, `slow_crush`, `duo_dread`, `impact`, `aftermath`) for Alice."""
    def __init__(self, w: int, h: int, mode: str = "impact", seed: int = 2250):
        self.w, self.h, self.mode = w, h, mode
        rng = np.random.default_rng(seed)
        self.ph = rng.uniform(0.0, 1.0, 32).astype(np.float32)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        cx, cy = int(self.w * 0.50), int(self.h * 0.54)
        base = min(self.w, self.h)
        for k in range(3):
            cyc = (t * (1.25 if self.mode == "impact" else 0.95) + k * 0.33) % 1.0
            rx = int(self.w * (0.16 + 0.32 * cyc))
            ry = int(self.h * (0.14 + 0.26 * cyc))
            al = math.sin(math.pi * cyc) * 0.92
            rot = int((t * (80 if k % 2 == 0 else -65) + k * 60) % 360)
            col = (225 * al, 240 * al, 118 * al) if k % 2 == 0 else (112 * al, 224 * al, 255 * al)
            cv2.ellipse(glow, (cx, cy), (rx, ry), 0, rot, rot + 285, col, 10, cv2.LINE_AA)
            cv2.ellipse(core, (cx, cy), (rx, ry), 0, rot, rot + 285, (245 * al, 252 * al, 232 * al), 2, cv2.LINE_AA)
        for i in range(18):
            cyc = (t * 0.95 + self.ph[i]) % 1.0
            a = t * 1.4 + i * (2.0 * math.pi / 18.0)
            px = int(cx + math.cos(a) * base * (0.20 + 0.25 * cyc))
            py = int(cy + math.sin(a) * base * (0.16 + 0.20 * cyc))
            al = math.sin(math.pi * cyc) * 0.88
            cv2.circle(glow, (px, py), 9, (220 * al, 242 * al, 128 * al), -1, cv2.LINE_AA)
            cv2.circle(core, (px, py), 2, (250 * al, 255 * al, 245 * al), -1, cv2.LINE_AA)
        return np.clip(bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 9.0) * 0.76 + cv2.GaussianBlur(core, (0, 0), 1.4) * 0.90, 0, 255).astype(np.uint8)


class ArchangelJudgmentField:
    """Radiant white-gold-jade Đại Phán Xét sacred star array & falling celestial feathers for Lauriel."""
    def __init__(self, w: int, h: int, count: int = 44, seed: int = 2308):
        self.w, self.h, self.count = w, h, count
        rng = np.random.default_rng(seed)
        self.xs = rng.uniform(0.06 * w, 0.94 * w, count).astype(np.float32)
        self.ys = rng.uniform(0.06 * h, 0.94 * h, count).astype(np.float32)
        self.ph = rng.uniform(0.0, 1.0, count).astype(np.float32)

    def _draw_star(self, img: np.ndarray, cx: int, cy: int, rx: float, ry: float, rot: float, col: tuple, thick: int):
        pts1, pts2 = [], []
        for k in range(4):
            a1 = rot + k * (math.pi / 2.0)
            a2 = a1 + math.pi / 4.0
            pts1.append([int(cx + rx * math.cos(a1)), int(cy + ry * math.sin(a1))])
            pts2.append([int(cx + rx * math.cos(a2)), int(cy + ry * math.sin(a2))])
        cv2.polylines(img, [np.array(pts1, np.int32)], True, col, thick, cv2.LINE_AA)
        cv2.polylines(img, [np.array(pts2, np.int32)], True, col, thick, cv2.LINE_AA)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        cx, cy = int(self.w * 0.50), int(self.h * 0.56)
        for k in range(3):
            cyc = (t * 0.95 + k * 0.333) % 1.0
            rx, ry = int(self.w * (0.20 + 0.30 * cyc)), int(self.h * (0.16 + 0.24 * cyc))
            al = math.sin(math.pi * cyc) * 0.94
            rot = t * (0.65 if k % 2 == 0 else -0.52) + k * 0.7
            col = (218 * al, 248 * al, 210 * al) if k % 2 == 0 else (155 * al, 232 * al, 255 * al)
            cv2.ellipse(glow, (cx, cy), (rx, ry), 0, 0, 360, col, 10, cv2.LINE_AA)
            cv2.ellipse(core, (cx, cy), (rx, ry), 0, 0, 360, (248 * al, 255 * al, 252 * al), 2, cv2.LINE_AA)
            self._draw_star(glow, cx, cy, rx * 0.85, ry * 0.85, rot, col, 6)
            self._draw_star(core, cx, cy, rx * 0.85, ry * 0.85, rot, (250 * al, 255 * al, 255 * al), 2)
        for i in range(self.count):
            cyc = (t * 0.85 + self.ph[i]) % 1.0
            px = int((self.xs[i] + math.sin(t * 2.2 + i) * 34.0) % self.w)
            py = int((self.ys[i] + cyc * self.h * 0.35) % self.h)
            al = math.sin(math.pi * cyc) * 0.90
            cv2.ellipse(glow, (px, py), (14, 4), int((t * 50 + i * 25) % 180), 0, 360, (210 * al, 245 * al, 255 * al), -1, cv2.LINE_AA)
            cv2.ellipse(core, (px, py), (8, 2), int((t * 50 + i * 25) % 180), 0, 360, (252 * al, 255 * al, 255 * al), -1, cv2.LINE_AA)
        return np.clip(bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 9.0) * 0.75 + cv2.GaussianBlur(core, (0, 0), 1.4) * 0.92, 0, 255).astype(np.uint8)


class ArchangelCombatField:
    """Real-time 1080p Archangel combat VFX overlay (`path`, `wings`, `impact`, `aftermath`) for Lauriel."""
    def __init__(self, w: int, h: int, mode: str = "impact", seed: int = 2350):
        self.w, self.h, self.mode = w, h, mode
        rng = np.random.default_rng(seed)
        self.ph = rng.uniform(0.0, 1.0, 32).astype(np.float32)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        if self.mode in ("impact", "wings"):
            for k in range(4):
                cyc = (t * 1.7 + k * 0.25) % 1.0
                al = math.sin(math.pi * cyc) * 0.95
                cx = int(self.w * (0.24 + 0.18 * k))
                cy = int(self.h * (0.42 + 0.10 * math.sin(k * 1.7)))
                r = int(min(self.w, self.h) * (0.06 + 0.22 * cyc))
                cv2.circle(glow, (cx, cy), r, (215 * al, 246 * al, 255 * al), 11, cv2.LINE_AA)
                cv2.circle(core, (cx, cy), r, (252 * al, 255 * al, 255 * al), 3, cv2.LINE_AA)
                cv2.line(glow, (cx - r, cy - r // 2), (cx + r, cy + r // 2), (185 * al, 242 * al, 255 * al), 9, cv2.LINE_AA)
        for i in range(24):
            cyc = (t * 1.1 + self.ph[i]) % 1.0
            px = int((self.w * ((i * 0.173) % 1.0) + math.sin(t * 2.5 + i) * 32.0) % self.w)
            py = int((self.h * (0.12 + 0.80 * cyc)) % self.h)
            al = math.sin(math.pi * cyc) * 0.90
            cv2.ellipse(glow, (px, py), (15, 4), int((t * 60 + i * 20) % 180), 0, 360, (210 * al, 246 * al, 255 * al), -1, cv2.LINE_AA)
            cv2.ellipse(core, (px, py), (9, 2), int((t * 60 + i * 20) % 180), 0, 360, (252 * al, 255 * al, 255 * al), -1, cv2.LINE_AA)
        return np.clip(bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 9.0) * 0.78 + cv2.GaussianBlur(core, (0, 0), 1.4) * 0.92, 0, 255).astype(np.uint8)


class AngelicSplendorField:
    """Colossal heavenly salvation pillar, counter-rotating golden Holy Codex runes & angelic feathers for Xeniel's Sứ Mệnh Cứu Thể (`s07a`)."""
    def __init__(self, w: int, h: int, count: int = 44, seed: int = 2408):
        self.w, self.h, self.count = w, h, count
        rng = np.random.default_rng(seed)
        self.ph = rng.uniform(0.0, 1.0, count).astype(np.float32)
        self.xs = rng.uniform(0.08 * w, 0.92 * w, count).astype(np.float32)

    def _draw_hex_star(self, img: np.ndarray, cx: int, cy: int, rx: float, ry: float, rot: float, col: tuple, thick: int):
        pts1, pts2 = [], []
        for k in range(3):
            a1 = rot + k * (2.0 * math.pi / 3.0)
            a2 = a1 + math.pi / 3.0
            pts1.append([int(cx + rx * math.cos(a1)), int(cy + ry * math.sin(a1))])
            pts2.append([int(cx + rx * math.cos(a2)), int(cy + ry * math.sin(a2))])
        cv2.polylines(img, [np.array(pts1, np.int32)], True, col, thick, cv2.LINE_AA)
        cv2.polylines(img, [np.array(pts2, np.int32)], True, col, thick, cv2.LINE_AA)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        cx, cy = int(self.w * 0.50), int(self.h * 0.52)
        # Vertical salvation pillar
        pw = int(self.w * (0.14 + 0.03 * math.sin(t * 4.2)))
        cv2.rectangle(glow, (cx - pw, 0), (cx + pw, self.h), (125, 224, 255), -1)
        cv2.rectangle(core, (cx - pw // 3, 0), (cx + pw // 3, self.h), (242, 250, 255), -1)
        for k in range(3):
            cyc = (t * 0.95 + k * 0.333) % 1.0
            rx, ry = int(self.w * (0.18 + 0.30 * cyc)), int(self.h * (0.12 + 0.22 * cyc))
            al = math.sin(math.pi * cyc) * 0.94
            cv2.ellipse(glow, (cx, int(self.h * 0.68)), (rx, ry), 0, 0, 360, (135 * al, 226 * al, 255 * al), 11, cv2.LINE_AA)
            self._draw_hex_star(glow, cx, int(self.h * 0.68), rx * 0.85, ry * 0.85, t * (0.7 if k % 2 == 0 else -0.6), (145 * al, 228 * al, 255 * al), 6)
            self._draw_hex_star(core, cx, int(self.h * 0.68), rx * 0.85, ry * 0.85, t * (0.7 if k % 2 == 0 else -0.6), (248 * al, 254 * al, 255 * al), 2)
        return np.clip(bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 12.0) * 0.52 + cv2.GaussianBlur(core, (0, 0), 2.0) * 0.62, 0, 255).astype(np.uint8)


class DivineShieldCombatField:
    """Real-time 1080p golden celestial descent, shield shockwave & hammer lightning VFX (`shield`, `hammer`, `descent`, `aftermath`) for Xeniel."""
    def __init__(self, w: int, h: int, mode: str = "descent", seed: int = 2450):
        self.w, self.h, self.mode = w, h, mode
        rng = np.random.default_rng(seed)
        self.ph = rng.uniform(0.0, 1.0, 30).astype(np.float32)

    def _bolt(self, glow: np.ndarray, core: np.ndarray, p0: tuple, p1: tuple, segs: int, amp: float, col: tuple, seed_i: int):
        rng = np.random.default_rng(seed_i)
        pts = [p0]
        for s in range(1, segs):
            u = s / segs
            pts.append((p0[0] + (p1[0] - p0[0]) * u + float(rng.uniform(-amp, amp)), p0[1] + (p1[1] - p0[1]) * u + float(rng.uniform(-amp * 0.5, amp * 0.5))))
        pts.append(p1)
        for a, b in zip(pts[:-1], pts[1:]):
            cv2.line(glow, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), col, 9, cv2.LINE_AA)
            cv2.line(core, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), (248, 254, 255), 2, cv2.LINE_AA)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        cx, cy = int(self.w * 0.52), int(self.h * 0.64)
        if self.mode == "descent":
            al_p = max(0.25, 1.0 - 0.55 * min(1.0, t / 1.8))
            pw = int(self.w * 0.13)
            cv2.rectangle(glow, (cx - pw, 0), (cx + pw, self.h), (125 * al_p, 224 * al_p, 255 * al_p), -1)
            for k in range(3):
                cyc = (t * 1.35 + k * 0.30) % 1.0
                rx, ry = int(self.w * (0.14 + 0.44 * cyc)), int(self.h * (0.10 + 0.24 * cyc))
                al = math.sin(math.pi * cyc) * 0.96
                cv2.ellipse(glow, (cx, cy), (rx, ry), 0, 0, 360, (120 * al, 224 * al, 255 * al), 14, cv2.LINE_AA)
                cv2.ellipse(core, (cx, cy), (rx, ry), 0, 0, 360, (248 * al, 254 * al, 255 * al), 3, cv2.LINE_AA)
        elif self.mode == "hammer":
            self._bolt(glow, core, (cx, self.h * 0.12), (cx, cy), 7, 28.0, (115, 220, 255), int(t * 14) + 2460)
        for i in range(20):
            cyc = (t * 1.05 + self.ph[i]) % 1.0
            px = int((self.w * ((i * 0.181) % 1.0) + math.sin(t * 2.2 + i) * 28.0) % self.w)
            py = int((self.h * (0.10 + 0.82 * cyc)) % self.h)
            al = math.sin(math.pi * cyc) * 0.86
            cv2.ellipse(glow, (px, py), (14, 4), int((t * 50 + i * 24) % 180), 0, 360, (155 * al, 232 * al, 255 * al), -1, cv2.LINE_AA)
        return np.clip(bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 10.0) * 0.65 + cv2.GaussianBlur(core, (0, 0), 1.5) * 0.82, 0, 255).astype(np.uint8)


class RelicSanctumField:
    """Whirling 10-orb golden Kết Giới Xá Lợi sanctum, rotating Zen mandala & damage-reduction aura for Jinna (`s07a`)."""
    def __init__(self, w: int, h: int, count: int = 44, seed: int = 2508):
        self.w, self.h, self.count = w, h, count
        rng = np.random.default_rng(seed)
        self.ph = rng.uniform(0.0, 1.0, count).astype(np.float32)

    def _draw_octa_mandala(self, img: np.ndarray, cx: int, cy: int, rx: float, ry: float, rot: float, col: tuple, thick: int):
        for off in (0.0, math.pi / 4.0):
            pts = [[int(cx + rx * math.cos(rot + off + k * math.pi / 2.0)), int(cy + ry * math.sin(rot + off + k * math.pi / 2.0))] for k in range(4)]
            cv2.polylines(img, [np.array(pts, np.int32)], True, col, thick, cv2.LINE_AA)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        cx, cy = int(self.w * 0.50), int(self.h * 0.52)
        for k in range(3):
            cyc = (t * 1.0 + k * 0.333) % 1.0
            rx, ry = int(self.w * (0.18 + 0.28 * cyc)), int(self.h * (0.18 + 0.28 * cyc))
            al = math.sin(math.pi * cyc) * 0.92
            cv2.ellipse(glow, (cx, cy), (rx, ry), 0, 0, 360, (95 * al, 212 * al, 255 * al), 10, cv2.LINE_AA)
            self._draw_octa_mandala(glow, cx, cy, rx * 0.84, ry * 0.84, t * (0.75 if k % 2 == 0 else -0.60), (110 * al, 218 * al, 255 * al), 6)
            self._draw_octa_mandala(core, cx, cy, rx * 0.84, ry * 0.84, t * (0.75 if k % 2 == 0 else -0.60), (245 * al, 252 * al, 255 * al), 2)
        for b in range(10):
            a = t * 2.6 + b * (2.0 * math.pi / 10.0)
            bx, by = int(cx + math.cos(a) * self.w * 0.26), int(cy + math.sin(a) * self.h * 0.24)
            cv2.circle(glow, (bx, by), 18, (105, 218, 255), -1, cv2.LINE_AA)
            cv2.circle(core, (bx, by), 6, (252, 255, 255), -1, cv2.LINE_AA)
        return np.clip(bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 9.0) * 0.76 + cv2.GaussianBlur(core, (0, 0), 1.4) * 0.92, 0, 255).astype(np.uint8)


class ZenOrbCombatField:
    """Real-time 1080p Zen Spirit Orb combat VFX (`beads`, `banish`, `vortex`, `aftermath`) for Jinna."""
    def __init__(self, w: int, h: int, mode: str = "vortex", seed: int = 2550):
        self.w, self.h, self.mode = w, h, mode
        rng = np.random.default_rng(seed)
        self.ph = rng.uniform(0.0, 1.0, 28).astype(np.float32)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        cx, cy = int(self.w * 0.50), int(self.h * 0.52)
        for k in range(3):
            cyc = (t * 1.4 + k * 0.33) % 1.0
            rx, ry = int(self.w * (0.15 + 0.38 * cyc)), int(self.h * (0.14 + 0.34 * cyc))
            al = math.sin(math.pi * cyc) * 0.94
            cv2.ellipse(glow, (cx, cy), (rx, ry), 0, 0, 360, (100 * al, 214 * al, 255 * al), 12, cv2.LINE_AA)
            cv2.ellipse(core, (cx, cy), (rx, ry), 0, 0, 360, (245 * al, 252 * al, 255 * al), 2, cv2.LINE_AA)
        for b in range(10):
            a = t * 3.4 + b * (2.0 * math.pi / 10.0)
            r_x = self.w * (0.16 + 0.16 * (0.5 + 0.5 * math.sin(t * 2.8 + b)))
            r_y = self.h * (0.16 + 0.16 * (0.5 + 0.5 * math.sin(t * 2.8 + b)))
            bx, by = int(cx + math.cos(a) * r_x), int(cy + math.sin(a) * r_y)
            cv2.circle(glow, (bx, by), 16, (105, 218, 255), -1, cv2.LINE_AA)
            cv2.circle(core, (bx, by), 5, (252, 255, 255), -1, cv2.LINE_AA)
        return np.clip(bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 9.0) * 0.78 + cv2.GaussianBlur(core, (0, 0), 1.4) * 0.92, 0, 255).astype(np.uint8)


class HolyFlameArrayField:
    """Blinding pure-white-silver Hỏa Trận celestial flame array, ascending white fire pillars & platinum ash for Ignis (`s07a`)."""
    def __init__(self, w: int, h: int, count: int = 46, seed: int = 2608):
        self.w, self.h, self.count = w, h, count
        rng = np.random.default_rng(seed)
        self.xs = rng.uniform(0.05 * w, 0.95 * w, count).astype(np.float32)
        self.ys = rng.uniform(0.08 * h, 0.94 * h, count).astype(np.float32)
        self.ph = rng.uniform(0.0, 1.0, count).astype(np.float32)

    def _draw_hex(self, img: np.ndarray, cx: int, cy: int, rx: float, ry: float, rot: float, col: tuple, thick: int):
        pts1, pts2 = [], []
        for k in range(3):
            a1 = rot + k * (2.0 * math.pi / 3.0)
            a2 = a1 + math.pi / 3.0
            pts1.append([int(cx + rx * math.cos(a1)), int(cy + ry * math.sin(a1))])
            pts2.append([int(cx + rx * math.cos(a2)), int(cy + ry * math.sin(a2))])
        cv2.polylines(img, [np.array(pts1, np.int32)], True, col, thick, cv2.LINE_AA)
        cv2.polylines(img, [np.array(pts2, np.int32)], True, col, thick, cv2.LINE_AA)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        cx, cy = int(self.w * 0.50), int(self.h * 0.56)
        for k in range(3):
            cyc = (t * 0.95 + k * 0.333) % 1.0
            rx, ry = int(self.w * (0.20 + 0.30 * cyc)), int(self.h * (0.16 + 0.24 * cyc))
            al = math.sin(math.pi * cyc) * 0.95
            rot = t * (0.70 if k % 2 == 0 else -0.58) + k * 0.6
            cv2.ellipse(glow, (cx, cy), (rx, ry), 0, 0, 360, (238 * al, 246 * al, 255 * al), 11, cv2.LINE_AA)
            self._draw_hex(glow, cx, cy, rx * 0.85, ry * 0.85, rot, (226 * al, 242 * al, 255 * al), 7)
            self._draw_hex(core, cx, cy, rx * 0.85, ry * 0.85, rot, (255 * al, 255 * al, 255 * al), 2)
        for i in range(self.count):
            cyc = (t * 1.35 + self.ph[i]) % 1.0
            px = int(self.xs[i] + math.sin(t * 2.5 + i) * 20.0)
            py = int((self.ys[i] - cyc * self.h * 0.42) % self.h)
            al = math.sin(math.pi * cyc) * 0.92
            cv2.line(glow, (px, py), (px, py - 68), (238 * al, 248 * al, 255 * al), 7, cv2.LINE_AA)
            cv2.line(core, (px, py), (px, py - 68), (255 * al, 255 * al, 255 * al), 2, cv2.LINE_AA)
        return np.clip(bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 9.0) * 0.76 + cv2.GaussianBlur(core, (0, 0), 1.4) * 0.92, 0, 255).astype(np.uint8)


class WhiteFlameCombatField:
    """Real-time 1080p blinding White Holy Flame combat VFX (`fireball`, `rain`, `purify`, `aftermath`) for Ignis & S2B_MOVIE Climax."""
    def __init__(self, w: int, h: int, mode: str = "purify", seed: int = 2650):
        self.w, self.h, self.mode = w, h, mode
        rng = np.random.default_rng(seed)
        self.ph = rng.uniform(0.0, 1.0, 38).astype(np.float32)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        if self.mode == "rain":
            for k in range(20):
                cyc = (t * 1.85 + self.ph[k]) % 1.0
                al = math.sin(math.pi * cyc) * 0.94
                x0 = int(self.w * (0.14 + 0.76 * ((k * 0.149) % 1.0)) + 75 * cyc)
                y0 = int(self.h * (-0.06 + 1.04 * cyc))
                cv2.line(glow, (x0, y0), (x0 + 36, y0 + 115), (236 * al, 246 * al, 255 * al), 11, cv2.LINE_AA)
                cv2.line(core, (x0, y0), (x0 + 36, y0 + 115), (255 * al, 255 * al, 255 * al), 3, cv2.LINE_AA)
                cv2.circle(glow, (x0 + 36, y0 + 115), 14, (242 * al, 250 * al, 255 * al), -1, cv2.LINE_AA)
        elif self.mode == "purify":
            cx, cy = int(self.w * 0.50), int(self.h * 0.52)
            pw = int(self.w * (0.18 + 0.06 * math.sin(t * 5.0)))
            al_p = max(0.32, 1.0 - 0.35 * min(1.0, t / 2.2))
            cv2.rectangle(glow, (cx - pw, 0), (cx + pw, self.h), (235 * al_p, 246 * al_p, 255 * al_p), -1)
            for k in range(3):
                cyc = (t * 1.45 + k * 0.30) % 1.0
                rx, ry = int(self.w * (0.14 + 0.48 * cyc)), int(self.h * (0.12 + 0.38 * cyc))
                al = math.sin(math.pi * cyc) * 0.98
                cv2.ellipse(glow, (cx, cy), (rx, ry), 0, 0, 360, (238 * al, 248 * al, 255 * al), 16, cv2.LINE_AA)
                cv2.ellipse(core, (cx, cy), (rx, ry), 0, 0, 360, (255 * al, 255 * al, 255 * al), 4, cv2.LINE_AA)
        for i in range(26):
            cyc = (t * 1.3 + self.ph[i]) % 1.0
            px = int((self.w * ((i * 0.167) % 1.0) + math.sin(t * 2.6 + i) * 24.0) % self.w)
            py = int(self.h * (0.94 - 0.80 * cyc))
            al = math.sin(math.pi * cyc) * 0.88
            cv2.circle(glow, (px, py), 8, (238 * al, 248 * al, 255 * al), -1, cv2.LINE_AA)
            cv2.circle(core, (px, py), 2, (255 * al, 255 * al, 255 * al), -1, cv2.LINE_AA)
        return np.clip(bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 10.0) * 0.68 + cv2.GaussianBlur(core, (0, 0), 1.5) * 0.88, 0, 255).astype(np.uint8)


class GoldenKingdomField:
    """Imperial molten-gold Vương Quốc Vàng octagonal rune sanctuary, ascending golden pillars & liquid-gold sparks for Gildur (`s07a`)."""
    def __init__(self, w: int, h: int, count: int = 48, seed: int = 2708):
        self.w, self.h, self.count = w, h, count
        rng = np.random.default_rng(seed)
        self.xs = rng.uniform(0.06 * w, 0.94 * w, count).astype(np.float32)
        self.ys = rng.uniform(0.10 * h, 0.95 * h, count).astype(np.float32)
        self.ph = rng.uniform(0.0, 1.0, count).astype(np.float32)

    def _draw_crown_poly(self, img: np.ndarray, cx: int, cy: int, rx: float, ry: float, rot: float, col: tuple, thick: int):
        pts = [[int(cx + rx * math.cos(rot + k * math.pi / 4.0)), int(cy + ry * math.sin(rot + k * math.pi / 4.0))] for k in range(8)]
        cv2.polylines(img, [np.array(pts, np.int32)], True, col, thick, cv2.LINE_AA)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        cx, cy = int(self.w * 0.50), int(self.h * 0.86)
        for k in range(3):
            cyc = (t * 1.15 + k * 0.333) % 1.0
            rx, ry = int(self.w * (0.22 + 0.32 * cyc)), int(self.h * (0.06 + 0.09 * cyc))
            al = math.sin(math.pi * cyc) * 0.96
            rot = t * (0.65 if k % 2 == 0 else -0.52) + k * 0.45
            cv2.ellipse(glow, (cx, cy), (rx, ry), 0, 0, 360, (52 * al, 198 * al, 255 * al), 12, cv2.LINE_AA)
            cv2.ellipse(core, (cx, cy), (rx, ry), 0, 0, 360, (210 * al, 246 * al, 255 * al), 3, cv2.LINE_AA)
            self._draw_crown_poly(glow, cx, cy, rx * 0.86, ry * 0.86, rot, (48 * al, 188 * al, 255 * al), 7)
            self._draw_crown_poly(core, cx, cy, rx * 0.86, ry * 0.86, rot, (225 * al, 250 * al, 255 * al), 2)
        # Rising golden energy columns framing motionless channeling Gildur (aligned with s07a pillars)
        for sx_frac in (0.14, 0.86):
            px = int(self.w * sx_frac)
            al_c = 0.42 + 0.25 * math.sin(t * 4.5 + sx_frac * 9.0)
            cv2.line(glow, (px, int(self.h * 0.92)), (px, int(self.h * 0.08)), (58 * al_c, 202 * al_c, 255 * al_c), 20, cv2.LINE_AA)
            cv2.line(core, (px, int(self.h * 0.92)), (px, int(self.h * 0.10)), (225 * al_c, 248 * al_c, 255 * al_c), 4, cv2.LINE_AA)
        for i in range(self.count):
            cyc = (t * 1.45 + self.ph[i]) % 1.0
            px = int(self.xs[i] + math.sin(t * 2.8 + i) * 18.0)
            py = int((self.ys[i] - cyc * self.h * 0.44) % self.h)
            al = math.sin(math.pi * cyc) * 0.92
            cv2.line(glow, (px, py), (px, py - 58), (62 * al, 204 * al, 255 * al), 7, cv2.LINE_AA)
            cv2.line(core, (px, py), (px, py - 58), (235 * al, 252 * al, 255 * al), 2, cv2.LINE_AA)
        return np.clip(bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 9.0) * 0.76 + cv2.GaussianBlur(core, (0, 0), 1.4) * 0.92, 0, 255).astype(np.uint8)


class GoldenCombatField:
    """Real-time 1080p Molten Gold combat VFX (`blast`, `punch`, `kingdom`, `aftermath`) for Gildur (`EP27`)."""
    def __init__(self, w: int, h: int, mode: str = "kingdom", seed: int = 2750):
        self.w, self.h, self.mode = w, h, mode
        rng = np.random.default_rng(seed)
        self.ph = rng.uniform(0.0, 1.0, 40).astype(np.float32)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        if self.mode == "blast":
            # Bàn Tay Vàng golden shield shimmer at (0.52, 0.31) + Vụ Nổ Vàng diagonal molten blast (0.29,0.39)->(0.73,0.74)
            sx, sy = int(self.w * 0.52), int(self.h * 0.31)
            sh_al = 0.48 + 0.22 * math.sin(t * 6.5)
            cv2.ellipse(glow, (sx, sy), (int(self.w * 0.11), int(self.h * 0.11)), 0, -70, 70, (60 * sh_al, 206 * sh_al, 255 * sh_al), 10, cv2.LINE_AA)
            cv2.ellipse(core, (sx, sy), (int(self.w * 0.11), int(self.h * 0.11)), 0, -70, 70, (235 * sh_al, 252 * sh_al, 255 * sh_al), 3, cv2.LINE_AA)
            for k in range(2):
                cyc = (t * 1.65 + k * 0.50) % 1.0
                al = math.sin(math.pi * cyc) * 0.94
                bx, by = int(self.w * (0.29 + 0.44 * cyc)), int(self.h * (0.39 + 0.35 * cyc))
                cv2.line(glow, (int(self.w * 0.29), int(self.h * 0.39)), (bx, by), (55 * al, 196 * al, 255 * al), 14, cv2.LINE_AA)
                cv2.line(core, (int(self.w * 0.29), int(self.h * 0.39)), (bx, by), (242 * al, 254 * al, 255 * al), 4, cv2.LINE_AA)
                rx, ry = int(self.w * (0.09 + 0.24 * cyc)), int(self.h * (0.05 + 0.12 * cyc))
                cv2.ellipse(glow, (int(self.w * 0.73), int(self.h * 0.74)), (rx, ry), 0, 0, 360, (52 * al, 198 * al, 255 * al), 11, cv2.LINE_AA)
                cv2.ellipse(core, (int(self.w * 0.73), int(self.h * 0.74)), (rx, ry), 0, 0, 360, (238 * al, 252 * al, 255 * al), 3, cv2.LINE_AA)
        elif self.mode == "punch":
            # Quả Đấm Vàng dash streaks + heavy Bàn Tay Vàng shield-smash crescent at (0.63, 0.53) & floor ring at (0.55, 0.78)
            for k in range(5):
                cyc = (t * 2.1 + self.ph[k]) % 1.0
                al = math.sin(math.pi * cyc) * 0.88
                y0 = int(self.h * (0.44 + 0.04 * k))
                x0 = int(self.w * (0.08 + 0.42 * cyc))
                cv2.line(glow, (x0, y0), (x0 + 180, y0 + 22), (54 * al, 200 * al, 255 * al), 10, cv2.LINE_AA)
                cv2.line(core, (x0, y0), (x0 + 180, y0 + 22), (240 * al, 254 * al, 255 * al), 3, cv2.LINE_AA)
            for k in range(2):
                cyc = (t * 1.85 + k * 0.50) % 1.0
                al = math.sin(math.pi * cyc) * 0.96
                rx, ry = int(self.w * (0.09 + 0.28 * cyc)), int(self.h * (0.09 + 0.22 * cyc))
                cv2.ellipse(glow, (int(self.w * 0.63), int(self.h * 0.53)), (rx, ry), -10, -75, 75, (52 * al, 198 * al, 255 * al), 14, cv2.LINE_AA)
                cv2.ellipse(core, (int(self.w * 0.63), int(self.h * 0.53)), (rx, ry), -10, -75, 75, (242 * al, 254 * al, 255 * al), 4, cv2.LINE_AA)
                frx, fry = int(self.w * (0.14 + 0.30 * cyc)), int(self.h * (0.05 + 0.09 * cyc))
                cv2.ellipse(glow, (int(self.w * 0.55), int(self.h * 0.78)), (frx, fry), 0, 0, 360, (54 * al, 200 * al, 255 * al), 10, cv2.LINE_AA)
        elif self.mode == "kingdom":
            # Vương Quốc Vàng 0.5s rhythmic pulsing golden stun rings centered on floor circle (0.50, 0.72) + flanking golden beams
            cx, cy = int(self.w * 0.50), int(self.h * 0.72)
            for k in range(4):
                cyc = (t * 2.0 + k * 0.25) % 1.0
                rx, ry = int(self.w * (0.16 + 0.44 * cyc)), int(self.h * (0.08 + 0.18 * cyc))
                al = math.sin(math.pi * cyc) * 0.96
                cv2.ellipse(glow, (cx, cy), (rx, ry), 0, 0, 360, (54 * al, 202 * al, 255 * al), 15, cv2.LINE_AA)
                cv2.ellipse(core, (cx, cy), (rx, ry), 0, 0, 360, (242 * al, 254 * al, 255 * al), 4, cv2.LINE_AA)
            for b, bx_f in enumerate((0.12, 0.22, 0.78, 0.88)):
                cyc = (t * 2.4 + b * 0.25) % 1.0
                al = math.sin(math.pi * cyc) * 0.88
                bx = int(self.w * bx_f)
                y_top = int(self.h * (0.06 + 0.48 * cyc))
                cv2.line(glow, (bx, y_top), (bx, y_top + 170), (58 * al, 206 * al, 255 * al), 12, cv2.LINE_AA)
                cv2.line(core, (bx, y_top), (bx, y_top + 170), (242 * al, 254 * al, 255 * al), 3, cv2.LINE_AA)
        for i in range(28):
            cyc = (t * 1.35 + self.ph[i]) % 1.0
            px = int((self.w * ((i * 0.173) % 1.0) + math.sin(t * 2.8 + i) * 26.0) % self.w)
            py = int(self.h * (0.94 - 0.82 * cyc))
            al = math.sin(math.pi * cyc) * 0.88
            cv2.circle(glow, (px, py), 8, (60 * al, 206 * al, 255 * al), -1, cv2.LINE_AA)
            cv2.circle(core, (px, py), 2, (242 * al, 254 * al, 255 * al), -1, cv2.LINE_AA)
        return np.clip(bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 9.5) * 0.72 + cv2.GaussianBlur(core, (0, 0), 1.5) * 0.90, 0, 255).astype(np.uint8)


class SteelBodyMoltenField:
    """Incandescent Iron-Mountain Thân Thể Thép spiraling molten-forge aura, wound-sealing crimson helices & rising forge sparks for Taara (`s07a`)."""
    def __init__(self, w: int, h: int, count: int = 52, seed: int = 2808):
        self.w, self.h, self.count = w, h, count
        rng = np.random.default_rng(seed)
        self.xs = rng.uniform(0.08 * w, 0.92 * w, count).astype(np.float32)
        self.ys = rng.uniform(0.12 * h, 0.96 * h, count).astype(np.float32)
        self.ph = rng.uniform(0.0, 1.0, count).astype(np.float32)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        cx, cy_base = int(self.w * 0.50), int(self.h * 0.86)
        # Expanding crimson-lava ground regeneration rings around Taara's boots (avoiding her face at y~0.20)
        for k in range(3):
            cyc = (t * 1.25 + k * 0.333) % 1.0
            rx, ry = int(self.w * (0.20 + 0.34 * cyc)), int(self.h * (0.05 + 0.08 * cyc))
            al = math.sin(math.pi * cyc) * 0.96
            cv2.ellipse(glow, (cx, cy_base), (rx, ry), 0, 0, 360, (28 * al, 96 * al, 255 * al), 14, cv2.LINE_AA)
            cv2.ellipse(core, (cx, cy_base), (rx, ry), 0, 0, 360, (140 * al, 218 * al, 255 * al), 3, cv2.LINE_AA)
        # Twin spiraling molten-steel regeneration ribbons rising from boots (0.86) to shoulders (0.28)
        for strand in range(2):
            pts = []
            for s in range(22):
                u = s / 21.0
                ang = u * 3.4 * math.pi + t * 5.2 + strand * math.pi
                rad = self.w * (0.26 - 0.06 * u)
                px = int(cx + rad * math.cos(ang))
                py = int(self.h * (0.86 - 0.58 * u))
                pts.append([px, py])
            al_h = 0.65 + 0.25 * math.sin(t * 4.2 + strand * 1.7)
            arr = np.array(pts, np.int32)
            cv2.polylines(glow, [arr], False, (32 * al_h, 112 * al_h, 255 * al_h), 12, cv2.LINE_AA)
            cv2.polylines(core, [arr], False, (170 * al_h, 228 * al_h, 255 * al_h), 3, cv2.LINE_AA)
        # Rising incandescent forge embers & crimson molten streaks
        for i in range(self.count):
            cyc = (t * 1.55 + self.ph[i]) % 1.0
            px = int(self.xs[i] + math.sin(t * 3.4 + i) * 22.0)
            py = int((self.ys[i] - cyc * self.h * 0.48) % self.h)
            al = math.sin(math.pi * cyc) * 0.92
            cv2.line(glow, (px, py), (px + int(math.sin(i) * 8), py - 48), (34 * al, 115 * al, 255 * al), 7, cv2.LINE_AA)
            cv2.line(core, (px, py), (px + int(math.sin(i) * 8), py - 48), (185 * al, 232 * al, 255 * al), 2, cv2.LINE_AA)
        return np.clip(bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 9.5) * 0.78 + cv2.GaussianBlur(core, (0, 0), 1.4) * 0.92, 0, 255).astype(np.uint8)


class SteelBodyCombatField:
    """Real-time 1080p Iron-Mountain Molten Steel combat VFX (`leap`, `whirlwind`, `rampage`, `aftermath`) for Taara (`EP28`)."""
    def __init__(self, w: int, h: int, mode: str = "rampage", seed: int = 2850):
        self.w, self.h, self.mode = w, h, mode
        rng = np.random.default_rng(seed)
        self.ph = rng.uniform(0.0, 1.0, 44).astype(np.float32)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        if self.mode == "leap":
            # Trăn Trối hammer impact lava crater shockwaves at (0.57, 0.83) + jagged fissures
            cx, cy = int(self.w * 0.57), int(self.h * 0.83)
            for k in range(3):
                cyc = (t * 1.75 + k * 0.333) % 1.0
                al = math.sin(math.pi * cyc) * 0.96
                rx, ry = int(self.w * (0.12 + 0.40 * cyc)), int(self.h * (0.05 + 0.14 * cyc))
                cv2.ellipse(glow, (cx, cy), (rx, ry), 0, 0, 360, (28 * al, 98 * al, 255 * al), 14, cv2.LINE_AA)
                cv2.ellipse(core, (cx, cy), (rx, ry), 0, 0, 360, (165 * al, 224 * al, 255 * al), 3, cv2.LINE_AA)
            for a_idx, ang in enumerate((-2.5, -1.9, -1.1, -0.4, 0.35, 2.75)):
                cyc = (t * 1.9 + a_idx * 0.16) % 1.0
                al = math.sin(math.pi * cyc) * 0.88
                dist = self.w * (0.14 + 0.32 * cyc)
                ex, ey = int(cx + dist * math.cos(ang)), int(cy + dist * 0.42 * math.sin(ang))
                cv2.line(glow, (cx, cy), (ex, ey), (32 * al, 110 * al, 255 * al), 10, cv2.LINE_AA)
                cv2.line(core, (cx, cy), (ex, ey), (195 * al, 236 * al, 255 * al), 3, cv2.LINE_AA)
        elif self.mode == "whirlwind":
            # Đập Tan + Chiến Ý sweeping crimson-molten whirlwind arc & shield-shatter burst at (0.76, 0.54)
            cx, cy = int(self.w * 0.44), int(self.h * 0.58)
            for k in range(2):
                cyc = (t * 2.0 + k * 0.50) % 1.0
                al = math.sin(math.pi * cyc) * 0.96
                rx, ry = int(self.w * (0.32 + 0.14 * cyc)), int(self.h * (0.07 + 0.05 * cyc))
                cv2.ellipse(glow, (cx, cy), (rx, ry), 8, 12, 195, (30 * al, 102 * al, 255 * al), 16, cv2.LINE_AA)
                cv2.ellipse(core, (cx, cy), (rx, ry), 8, 12, 195, (180 * al, 232 * al, 255 * al), 4, cv2.LINE_AA)
                # Shield impact crescent on the right at (0.76, 0.54)
                irx, iry = int(self.w * (0.08 + 0.24 * cyc)), int(self.h * (0.08 + 0.20 * cyc))
                cv2.ellipse(glow, (int(self.w * 0.76), int(self.h * 0.54)), (irx, iry), -12, -80, 80, (34 * al, 114 * al, 255 * al), 14, cv2.LINE_AA)
                cv2.ellipse(core, (int(self.w * 0.76), int(self.h * 0.54)), (irx, iry), -12, -80, 80, (195 * al, 238 * al, 255 * al), 4, cv2.LINE_AA)
        elif self.mode == "rampage":
            # Thân Thể Thép cataclysmic gate-shattering shockwaves at (0.36, 0.85) + splintering spear sparks at shoulders
            cx, cy = int(self.w * 0.36), int(self.h * 0.85)
            for k in range(4):
                cyc = (t * 2.1 + k * 0.25) % 1.0
                rx, ry = int(self.w * (0.14 + 0.48 * cyc)), int(self.h * (0.06 + 0.16 * cyc))
                al = math.sin(math.pi * cyc) * 0.98
                cv2.ellipse(glow, (cx, cy), (rx, ry), 0, 0, 360, (28 * al, 96 * al, 255 * al), 16, cv2.LINE_AA)
                cv2.ellipse(core, (cx, cy), (rx, ry), 0, 0, 360, (180 * al, 232 * al, 255 * al), 4, cv2.LINE_AA)
            # Deflected golden-spear spark bursts off Taara's invincible iron shoulders (strictly clear of face at 0.50,0.40)
            for idx, (sx_f, sy_f) in enumerate(((0.34, 0.47), (0.67, 0.43))):
                cyc = (t * 2.8 + idx * 0.5) % 1.0
                al = math.sin(math.pi * cyc) * 0.90
                sx, sy = int(self.w * sx_f), int(self.h * sy_f)
                for sp in range(5):
                    ang = -2.2 + sp * 0.85 + idx * 0.4
                    ln = 42 + 68 * cyc
                    cv2.line(glow, (sx, sy), (int(sx + ln * math.cos(ang)), int(sy + ln * math.sin(ang))), (45 * al, 155 * al, 255 * al), 7, cv2.LINE_AA)
                    cv2.line(core, (sx, sy), (int(sx + ln * math.cos(ang)), int(sy + ln * math.sin(ang))), (215 * al, 244 * al, 255 * al), 2, cv2.LINE_AA)
        for i in range(30):
            cyc = (t * 1.45 + self.ph[i]) % 1.0
            px = int((self.w * ((i * 0.173) % 1.0) + math.sin(t * 3.1 + i) * 28.0) % self.w)
            py = int(self.h * (0.95 - 0.84 * cyc))
            al = math.sin(math.pi * cyc) * 0.90
            cv2.circle(glow, (px, py), 8, (32 * al, 112 * al, 255 * al), -1, cv2.LINE_AA)
            cv2.circle(core, (px, py), 2, (195 * al, 236 * al, 255 * al), -1, cv2.LINE_AA)
        return np.clip(bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 9.5) * 0.74 + cv2.GaussianBlur(core, (0, 0), 1.5) * 0.90, 0, 255).astype(np.uint8)


class FrenzyWhirlwindField:
    """Heroic Nordic Hiên Ngang anti-CC amber-gold battle whirlwind, Man Lực stun sparks & vitality motes for Ormarr (`s07a`)."""
    def __init__(self, w: int, h: int, count: int = 48, seed: int = 2908):
        self.w, self.h, self.count = w, h, count
        rng = np.random.default_rng(seed)
        self.xs = rng.uniform(0.08 * w, 0.92 * w, count).astype(np.float32)
        self.ys = rng.uniform(0.14 * h, 0.96 * h, count).astype(np.float32)
        self.ph = rng.uniform(0.0, 1.0, count).astype(np.float32)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        cx, cy_base = int(self.w * 0.50), int(self.h * 0.86)
        # Expanding golden-amber Nordic battle shock rings around boots (clear of face at y~0.27)
        for k in range(3):
            cyc = (t * 1.30 + k * 0.333) % 1.0
            rx, ry = int(self.w * (0.20 + 0.36 * cyc)), int(self.h * (0.05 + 0.08 * cyc))
            al = math.sin(math.pi * cyc) * 0.95
            cv2.ellipse(glow, (cx, cy_base), (rx, ry), 0, 0, 360, (48 * al, 178 * al, 255 * al), 14, cv2.LINE_AA)
            cv2.ellipse(core, (cx, cy_base), (rx, ry), 0, 0, 360, (190 * al, 238 * al, 255 * al), 3, cv2.LINE_AA)
        # Twin counter-rotating amber whirlwind wind-ribbons around torso & legs (y=0.45..0.85)
        for strand in range(2):
            pts = []
            for s in range(22):
                u = s / 21.0
                ang = u * 3.2 * math.pi + t * 5.8 + strand * math.pi
                rad = self.w * (0.34 - 0.06 * u)
                px = int(cx + rad * math.cos(ang))
                py = int(self.h * (0.85 - 0.42 * u))
                pts.append([px, py])
            al_h = 0.62 + 0.25 * math.sin(t * 4.5 + strand * 1.6)
            arr = np.array(pts, np.int32)
            cv2.polylines(glow, [arr], False, (52 * al_h, 184 * al_h, 255 * al_h), 12, cv2.LINE_AA)
            cv2.polylines(core, [arr], False, (215 * al_h, 245 * al_h, 255 * al_h), 3, cv2.LINE_AA)
        # Rising amber sparks & warm vitality motes
        for i in range(self.count):
            cyc = (t * 1.45 + self.ph[i]) % 1.0
            px = int(self.xs[i] + math.sin(t * 3.0 + i) * 24.0)
            py = int((self.ys[i] - cyc * self.h * 0.46) % self.h)
            al = math.sin(math.pi * cyc) * 0.90
            col = (95 * al, 240 * al, 180 * al) if i % 5 == 0 else (56 * al, 188 * al, 255 * al)
            cv2.circle(glow, (px, py), 8, col, -1, cv2.LINE_AA)
            cv2.circle(core, (px, py), 2, (225 * al, 248 * al, 255 * al), -1, cv2.LINE_AA)
        return np.clip(bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 9.5) * 0.76 + cv2.GaussianBlur(core, (0, 0), 1.4) * 0.90, 0, 255).astype(np.uint8)


class FrenzyCombatField:
    """Real-time 1080p Nordic Man Lực & Hiên Ngang combat VFX (`charge`, `slam`, `frenzy`, `aftermath`) for Ormarr (`EP29`)."""
    def __init__(self, w: int, h: int, mode: str = "frenzy", seed: int = 2950):
        self.w, self.h, self.mode = w, h, mode
        rng = np.random.default_rng(seed)
        self.ph = rng.uniform(0.0, 1.0, 44).astype(np.float32)

    def _bolt(self, glow: np.ndarray, core: np.ndarray, p0: tuple[int, int], p1: tuple[int, int], col: tuple[float, float, float], seed: int):
        rng = np.random.default_rng(seed)
        pts = [p0]
        for s in range(1, 6):
            u = s / 6.0
            jx = int(rng.uniform(-22, 22))
            jy = int(rng.uniform(-22, 22))
            pts.append((int(p0[0] + (p1[0] - p0[0]) * u + jx), int(p0[1] + (p1[1] - p0[1]) * u + jy)))
        pts.append(p1)
        arr = np.array(pts, np.int32)
        cv2.polylines(glow, [arr], False, col, 10, cv2.LINE_AA)
        cv2.polylines(core, [arr], False, (220, 248, 255), 3, cv2.LINE_AA)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        if self.mode == "charge":
            # Búa Cuồng explosive upward hammer arc at (0.16, 0.28) + Man Lực golden stun burst onto airborne upper-left raider (0.25, 0.19)
            for k in range(2):
                cyc = (t * 1.9 + k * 0.50) % 1.0
                al = math.sin(math.pi * cyc) * 0.96
                rx, ry = int(self.w * (0.14 + 0.22 * cyc)), int(self.h * (0.12 + 0.14 * cyc))
                cv2.ellipse(glow, (int(self.w * 0.19), int(self.h * 0.28)), (rx, ry), 25, -45, 135, (52 * al, 186 * al, 255 * al), 14, cv2.LINE_AA)
                cv2.ellipse(core, (int(self.w * 0.19), int(self.h * 0.28)), (rx, ry), 25, -45, 135, (220 * al, 248 * al, 255 * al), 4, cv2.LINE_AA)
            if int(t * 12) % 2 == 0:
                self._bolt(glow, core, (int(self.w * 0.16), int(self.h * 0.28)), (int(self.w * 0.28), int(self.h * 0.18)), (55, 192, 255), int(t * 24) + 2951)
                self._bolt(glow, core, (int(self.w * 0.16), int(self.h * 0.30)), (int(self.w * 0.10), int(self.h * 0.46)), (55, 192, 255), int(t * 24) + 2955)
        elif self.mode == "slam":
            # Búa Tạ seismic shockwave at (0.48, 0.84) + golden Man Lực stun arcs leaping to raiders at (0.79, 0.39) & (0.91, 0.52)
            cx, cy = int(self.w * 0.48), int(self.h * 0.84)
            for k in range(3):
                cyc = (t * 1.85 + k * 0.333) % 1.0
                al = math.sin(math.pi * cyc) * 0.96
                rx, ry = int(self.w * (0.12 + 0.42 * cyc)), int(self.h * (0.05 + 0.14 * cyc))
                cv2.ellipse(glow, (cx, cy), (rx, ry), 0, 0, 360, (52 * al, 188 * al, 255 * al), 14, cv2.LINE_AA)
                cv2.ellipse(core, (cx, cy), (rx, ry), 0, 0, 360, (225 * al, 248 * al, 255 * al), 3, cv2.LINE_AA)
            self._bolt(glow, core, (cx, cy), (int(self.w * 0.79), int(self.h * 0.42)), (56, 194, 255), int(t * 18) + 2961)
            self._bolt(glow, core, (int(self.w * 0.68), int(self.h * 0.78)), (int(self.w * 0.90), int(self.h * 0.54)), (56, 194, 255), int(t * 18) + 2965)
        elif self.mode == "frenzy":
            # Hiên Ngang 360° dual-weapon cyclone rings centered at (0.50, 0.55) matching Ormarr's golden spin arc
            cx, cy = int(self.w * 0.50), int(self.h * 0.55)
            for k in range(3):
                cyc = (t * 2.2 + k * 0.333) % 1.0
                al = math.sin(math.pi * cyc) * 0.98
                rx, ry = int(self.w * (0.34 + 0.22 * cyc)), int(self.h * (0.09 + 0.08 * cyc))
                ang0 = int((t * 360.0 + k * 120.0) % 360)
                cv2.ellipse(glow, (cx, cy), (rx, ry), 0, ang0, ang0 + 210, (54 * al, 190 * al, 255 * al), 16, cv2.LINE_AA)
                cv2.ellipse(core, (cx, cy), (rx, ry), 0, ang0, ang0 + 210, (228 * al, 250 * al, 255 * al), 4, cv2.LINE_AA)
            self._bolt(glow, core, (int(self.w * 0.16), int(self.h * 0.52)), (int(self.w * 0.28), int(self.h * 0.66)), (58, 196, 255), int(t * 20) + 2971)
            self._bolt(glow, core, (int(self.w * 0.84), int(self.h * 0.54)), (int(self.w * 0.72), int(self.h * 0.68)), (58, 196, 255), int(t * 20) + 2975)
        for i in range(28):
            cyc = (t * 1.40 + self.ph[i]) % 1.0
            px = int((self.w * ((i * 0.173) % 1.0) + math.sin(t * 3.0 + i) * 28.0) % self.w)
            py = int(self.h * (0.94 - 0.82 * cyc))
            al = math.sin(math.pi * cyc) * 0.88
            cv2.circle(glow, (px, py), 8, (58 * al, 194 * al, 255 * al), -1, cv2.LINE_AA)
            cv2.circle(core, (px, py), 2, (225 * al, 248 * al, 255 * al), -1, cv2.LINE_AA)
        return np.clip(bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 9.5) * 0.74 + cv2.GaussianBlur(core, (0, 0), 1.5) * 0.90, 0, 255).astype(np.uint8)


class PlagueSuperbugField:
    """Luminous emerald-green Siêu Khuẩn protective barrier dome, orbiting spore rings & rising necrotic mist for Preyta (`s07a`)."""
    def __init__(self, w: int, h: int, count: int = 52, seed: int = 3008):
        self.w, self.h, self.count = w, h, count
        rng = np.random.default_rng(seed)
        self.xs = rng.uniform(0.06 * w, 0.94 * w, count).astype(np.float32)
        self.ys = rng.uniform(0.10 * h, 0.95 * h, count).astype(np.float32)
        self.ph = rng.uniform(0.0, 1.0, count).astype(np.float32)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        cx, cy = int(self.w * 0.50), int(self.h * 0.52)
        # Luminous Siêu Khuẩn protective barrier shell around Preyta & Plague Wyvern
        sh_al = 0.58 + 0.24 * math.sin(t * 4.8)
        cv2.ellipse(glow, (cx, cy), (int(self.w * 0.42), int(self.h * 0.34)), 0, 0, 360, (78 * sh_al, 255 * sh_al, 95 * sh_al), 14, cv2.LINE_AA)
        cv2.ellipse(core, (cx, cy), (int(self.w * 0.42), int(self.h * 0.34)), 0, 0, 360, (205 * sh_al, 255 * sh_al, 215 * sh_al), 3, cv2.LINE_AA)
        # Pulsing spore-wave halos expanding outward
        for k in range(3):
            cyc = (t * 1.2 + k * 0.333) % 1.0
            rx, ry = int(self.w * (0.24 + 0.34 * cyc)), int(self.h * (0.14 + 0.22 * cyc))
            al = math.sin(math.pi * cyc) * 0.88
            ang0 = int((t * 180.0 + k * 120.0) % 360)
            cv2.ellipse(glow, (cx, cy), (rx, ry), -12 if k % 2 == 0 else 12, ang0, ang0 + 210, (68 * al, 248 * al, 88 * al), 11, cv2.LINE_AA)
            cv2.ellipse(core, (cx, cy), (rx, ry), -12 if k % 2 == 0 else 12, ang0, ang0 + 210, (210 * al, 255 * al, 220 * al), 2, cv2.LINE_AA)
        # Drifting emerald plague spores & toxic miasma streaks
        for i in range(self.count):
            cyc = (t * 1.35 + self.ph[i]) % 1.0
            px = int(self.xs[i] + math.sin(t * 2.6 + i) * 28.0)
            py = int((self.ys[i] - cyc * self.h * 0.44) % self.h)
            al = math.sin(math.pi * cyc) * 0.90
            cv2.circle(glow, (px, py), 9, (72 * al, 252 * al, 92 * al), -1, cv2.LINE_AA)
            cv2.circle(core, (px, py), 2, (218 * al, 255 * al, 228 * al), -1, cv2.LINE_AA)
        return np.clip(bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 10.0) * 0.74 + cv2.GaussianBlur(core, (0, 0), 1.5) * 0.88, 0, 255).astype(np.uint8)


class PlagueCombatField:
    """Real-time 1080p Emerald Necrotic Plague combat VFX (`breath`, `bomb`, `plague`, `aftermath`) for Preyta (`EP30`)."""
    def __init__(self, w: int, h: int, mode: str = "plague", seed: int = 3050):
        self.w, self.h, self.mode = w, h, mode
        rng = np.random.default_rng(seed)
        self.ph = rng.uniform(0.0, 1.0, 44).astype(np.float32)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        if self.mode == "breath":
            # Hơi Độc Hại diagonal cascading emerald breath wave sweeping from wyvern jaws (0.58, 0.44) to Veda shields (0.81, 0.72)
            for k in range(3):
                cyc = (t * 1.8 + k * 0.333) % 1.0
                al = math.sin(math.pi * cyc) * 0.95
                x0, y0 = int(self.w * 0.58), int(self.h * 0.44)
                x1, y1 = int(self.w * (0.58 + 0.24 * cyc)), int(self.h * (0.44 + 0.29 * cyc))
                cv2.line(glow, (x0, y0), (x1, y1), (72 * al, 252 * al, 92 * al), 22, cv2.LINE_AA)
                cv2.line(core, (x0, y0), (x1, y1), (218 * al, 255 * al, 226 * al), 5, cv2.LINE_AA)
                rx, ry = int(self.w * (0.12 + 0.24 * cyc)), int(self.h * (0.05 + 0.11 * cyc))
                cv2.ellipse(glow, (int(self.w * 0.81), int(self.h * 0.72)), (rx, ry), 0, 0, 360, (66 * al, 246 * al, 86 * al), 12, cv2.LINE_AA)
        elif self.mode == "bomb":
            # Bom Hoại Tử explosive emerald knockback blast rings centered on the exact necrotic orb at (0.62, 0.72)
            cx, cy = int(self.w * 0.62), int(self.h * 0.72)
            for k in range(3):
                cyc = (t * 1.9 + k * 0.333) % 1.0
                al = math.sin(math.pi * cyc) * 0.96
                rx, ry = int(self.w * (0.10 + 0.38 * cyc)), int(self.h * (0.06 + 0.19 * cyc))
                cv2.ellipse(glow, (cx, cy), (rx, ry), 0, 0, 360, (74 * al, 255 * al, 94 * al), 15, cv2.LINE_AA)
                cv2.ellipse(core, (cx, cy), (rx, ry), 0, 0, 360, (220 * al, 255 * al, 228 * al), 4, cv2.LINE_AA)
        elif self.mode == "plague":
            # Siêu Khuẩn sky shield rim at (0.50, 0.32) + 4 cascading diagonal emerald plasma detonations across Veda line
            sh_al = 0.52 + 0.22 * math.sin(t * 6.0)
            cv2.ellipse(glow, (int(self.w * 0.50), int(self.h * 0.32)), (int(self.w * 0.34), int(self.h * 0.19)), 0, 0, 360, (78 * sh_al, 255 * sh_al, 98 * sh_al), 11, cv2.LINE_AA)
            for k, (tx_f, ty_f) in enumerate(((0.29, 0.85), (0.80, 0.78), (0.45, 0.70), (0.10, 0.71))):
                cyc = (t * 2.2 + k * 0.25) % 1.0
                al = math.sin(math.pi * cyc) * 0.96
                bx = int(self.w * (0.50 + (tx_f - 0.50) * cyc))
                by = int(self.h * (0.46 + (ty_f - 0.46) * cyc))
                cv2.line(glow, (int(self.w * 0.50), int(self.h * 0.46)), (bx, by), (72 * al, 252 * al, 92 * al), 14, cv2.LINE_AA)
                cv2.line(core, (int(self.w * 0.50), int(self.h * 0.46)), (bx, by), (222 * al, 255 * al, 230 * al), 4, cv2.LINE_AA)
                rx, ry = int(self.w * (0.09 + 0.22 * cyc)), int(self.h * (0.05 + 0.11 * cyc))
                cv2.ellipse(glow, (int(self.w * tx_f), int(self.h * ty_f)), (rx, ry), 0, 0, 360, (70 * al, 250 * al, 90 * al), 12, cv2.LINE_AA)
        for i in range(30):
            cyc = (t * 1.35 + self.ph[i]) % 1.0
            px = int((self.w * ((i * 0.173) % 1.0) + math.sin(t * 2.7 + i) * 30.0) % self.w)
            py = int(self.h * (0.95 - 0.84 * cyc))
            al = math.sin(math.pi * cyc) * 0.88
            cv2.circle(glow, (px, py), 9, (74 * al, 252 * al, 94 * al), -1, cv2.LINE_AA)
            cv2.circle(core, (px, py), 2, (220 * al, 255 * al, 228 * al), -1, cv2.LINE_AA)
        return np.clip(bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 10.0) * 0.74 + cv2.GaussianBlur(core, (0, 0), 1.5) * 0.88, 0, 255).astype(np.uint8)


class NetherLaserChargeField:
    """Luminous emerald-obsidian hex barrier & converging Tia Sáng Tử Vong core charge for Natalya (`s07a`)."""
    def __init__(self, w: int, h: int, count: int = 54, seed: int = 3108):
        self.w, self.h, self.count = w, h, count
        rng = np.random.default_rng(seed)
        self.xs = rng.uniform(0.06 * w, 0.94 * w, count).astype(np.float32)
        self.ys = rng.uniform(0.08 * h, 0.96 * h, count).astype(np.float32)
        self.ph = rng.uniform(0.0, 1.0, count).astype(np.float32)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        cx, cy = int(self.w * 0.50), int(self.h * 0.50)
        ox, oy = int(self.w * 0.50), int(self.h * 0.46)
        # Shimmering emerald protective hex barrier pulse matching s07a sphere
        sh_al = 0.56 + 0.26 * math.sin(t * 5.2)
        cv2.ellipse(glow, (cx, cy), (int(self.w * 0.47), int(self.h * 0.39)), 0, 0, 360, (86 * sh_al, 255 * sh_al, 108 * sh_al), 14, cv2.LINE_AA)
        cv2.ellipse(core, (cx, cy), (int(self.w * 0.47), int(self.h * 0.39)), 0, 0, 360, (218 * sh_al, 255 * sh_al, 224 * sh_al), 3, cv2.LINE_AA)
        # Converging energy streams pulling inward into the blazing palm core at (0.50, 0.46)
        for k in range(6):
            cyc = (t * 1.65 + k * 0.166) % 1.0
            ang = k * (math.pi / 3.0) + t * 0.85
            r_out = 1.0 - cyc
            sx = int(ox + math.cos(ang) * self.w * 0.40 * r_out)
            sy = int(oy + math.sin(ang) * self.h * 0.28 * r_out)
            al = math.sin(math.pi * cyc) * 0.92
            cv2.line(glow, (sx, sy), (ox, oy), (80 * al, 255 * al, 102 * al), 10, cv2.LINE_AA)
            cv2.line(core, (sx, sy), (ox, oy), (226 * al, 255 * al, 232 * al), 2, cv2.LINE_AA)
        # Intense white-hot condensing core pulse between Natalya's palms
        cp = 0.65 + 0.35 * math.sin(t * 8.4)
        cv2.circle(glow, (ox, oy), int(self.w * (0.055 + 0.025 * cp)), (92 * cp, 255 * cp, 118 * cp), -1, cv2.LINE_AA)
        cv2.circle(core, (ox, oy), int(self.w * (0.020 + 0.010 * cp)), (242 * cp, 255 * cp, 244 * cp), -1, cv2.LINE_AA)
        # Rising neon-emerald nether embers
        for i in range(self.count):
            cyc = (t * 1.40 + self.ph[i]) % 1.0
            px = int(self.xs[i] + math.sin(t * 2.8 + i) * 26.0)
            py = int((self.ys[i] - cyc * self.h * 0.46) % self.h)
            al = math.sin(math.pi * cyc) * 0.90
            cv2.circle(glow, (px, py), 8, (78 * al, 255 * al, 104 * al), -1, cv2.LINE_AA)
            cv2.circle(core, (px, py), 2, (225 * al, 255 * al, 232 * al), -1, cv2.LINE_AA)
        return np.clip(bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 10.0) * 0.72 + cv2.GaussianBlur(core, (0, 0), 1.5) * 0.90, 0, 255).astype(np.uint8)


class NetherCombatField:
    """Real-time 1080p Neon-Emerald Nether Flame & Death Laser VFX (`spirits`, `nova`, `beam`, `aftermath`) for Natalya (`EP31`)."""
    def __init__(self, w: int, h: int, mode: str = "beam", seed: int = 3150):
        self.w, self.h, self.mode = w, h, mode
        rng = np.random.default_rng(seed)
        self.ph = rng.uniform(0.0, 1.0, 44).astype(np.float32)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        if self.mode == "spirits":
            # Ác Quỷ Tụ Hội: 5 emerald demonic spirit bolts streaking from Natalya's palms (0.31, 0.29) -> Veda shields
            targets = ((0.52, 0.71), (0.66, 0.64), (0.86, 0.58), (0.59, 0.68), (0.76, 0.61))
            for k, (tx_f, ty_f) in enumerate(targets):
                cyc = (t * 2.0 + k * 0.20) % 1.0
                al = math.sin(math.pi * cyc) * 0.94
                x0, y0 = int(self.w * (0.30 + (k % 2) * 0.08)), int(self.h * 0.29)
                bx = int(x0 + (self.w * tx_f - x0) * cyc)
                by = int(y0 + (self.h * ty_f - y0) * cyc)
                cv2.line(glow, (x0, y0), (bx, by), (78 * al, 255 * al, 102 * al), 14, cv2.LINE_AA)
                cv2.line(core, (x0, y0), (bx, by), (226 * al, 255 * al, 232 * al), 4, cv2.LINE_AA)
                cv2.circle(glow, (bx, by), 18, (86 * al, 255 * al, 112 * al), -1, cv2.LINE_AA)
                rx, ry = int(self.w * (0.08 + 0.16 * cyc)), int(self.h * (0.04 + 0.08 * cyc))
                cv2.ellipse(glow, (int(self.w * tx_f), int(self.h * ty_f)), (rx, ry), 0, 0, 360, (74 * al, 252 * al, 98 * al), 10, cv2.LINE_AA)
        elif self.mode == "nova":
            # Quả Cầu Hắc Ám vertical tether from hand (0.51, 0.25) -> giant swirling stun vortex at (0.50, 0.78)
            cx, cy = int(self.w * 0.50), int(self.h * 0.78)
            pu = 0.62 + 0.34 * math.sin(t * 7.5)
            cv2.line(glow, (int(self.w * 0.51), int(self.h * 0.25)), (cx, cy), (76 * pu, 255 * pu, 104 * pu), 14, cv2.LINE_AA)
            cv2.line(core, (int(self.w * 0.51), int(self.h * 0.25)), (cx, cy), (225 * pu, 255 * pu, 232 * pu), 4, cv2.LINE_AA)
            for k in range(3):
                cyc = (t * 1.9 + k * 0.333) % 1.0
                al = math.sin(math.pi * cyc) * 0.96
                rx, ry = int(self.w * (0.11 + 0.36 * cyc)), int(self.h * (0.06 + 0.17 * cyc))
                ang0 = int((t * 240.0 + k * 120.0) % 360)
                cv2.ellipse(glow, (cx, cy), (rx, ry), 0, ang0, ang0 + 250, (82 * al, 255 * al, 106 * al), 15, cv2.LINE_AA)
                cv2.ellipse(core, (cx, cy), (rx, ry), 0, ang0, ang0 + 250, (232 * al, 255 * al, 236 * al), 4, cv2.LINE_AA)
        elif self.mode == "beam":
            # Tia Sáng Tử Vong colossal continuous laser from jaws (0.72, 0.25) -> crater (0.43, 0.72) + shield dome (0.57, 0.27)
            sh_al = 0.55 + 0.24 * math.sin(t * 6.5)
            cv2.ellipse(glow, (int(self.w * 0.57), int(self.h * 0.27)), (int(self.w * 0.34), int(self.h * 0.20)), 0, 0, 360, (82 * sh_al, 255 * sh_al, 108 * sh_al), 11, cv2.LINE_AA)
            x0, y0 = int(self.w * 0.72), int(self.h * 0.25)
            x1, y1 = int(self.w * 0.43), int(self.h * 0.72)
            bp = 0.78 + 0.22 * math.sin(t * 14.0)
            cv2.line(glow, (x0, y0), (x1, y1), (86 * bp, 255 * bp, 114 * bp), 36, cv2.LINE_AA)
            cv2.line(core, (x0, y0), (x1, y1), (242 * bp, 255 * bp, 245 * bp), 10, cv2.LINE_AA)
            # Spiraling plasma lightning rings racing down the laser beam
            for k in range(5):
                cyc = (t * 2.8 + k * 0.20) % 1.0
                al = math.sin(math.pi * cyc) * 0.96
                bx = int(x0 + (x1 - x0) * cyc)
                by = int(y0 + (y1 - y0) * cyc)
                cv2.ellipse(glow, (bx, by), (int(self.w * (0.04 + 0.05 * cyc)), int(self.h * (0.018 + 0.02 * cyc))), -32, 0, 360, (84 * al, 255 * al, 112 * al), 9, cv2.LINE_AA)
                cv2.ellipse(core, (bx, by), (int(self.w * (0.04 + 0.05 * cyc)), int(self.h * (0.018 + 0.02 * cyc))), -32, 0, 360, (236 * al, 255 * al, 240 * al), 3, cv2.LINE_AA)
            # Explosive shockwave rings erupting at the crater (0.43, 0.72)
            for k in range(3):
                cyc = (t * 2.3 + k * 0.333) % 1.0
                al = math.sin(math.pi * cyc) * 0.96
                rx, ry = int(self.w * (0.10 + 0.36 * cyc)), int(self.h * (0.05 + 0.17 * cyc))
                cv2.ellipse(glow, (x1, y1), (rx, ry), 0, 0, 360, (84 * al, 255 * al, 110 * al), 15, cv2.LINE_AA)
                cv2.ellipse(core, (x1, y1), (rx, ry), 0, 0, 360, (238 * al, 255 * al, 242 * al), 4, cv2.LINE_AA)
        for i in range(30):
            cyc = (t * 1.40 + self.ph[i]) % 1.0
            px = int((self.w * ((i * 0.173) % 1.0) + math.sin(t * 2.8 + i) * 28.0) % self.w)
            py = int(self.h * (0.95 - 0.85 * cyc))
            al = math.sin(math.pi * cyc) * 0.88
            cv2.circle(glow, (px, py), 8, (80 * al, 255 * al, 104 * al), -1, cv2.LINE_AA)
            cv2.circle(core, (px, py), 2, (226 * al, 255 * al, 234 * al), -1, cv2.LINE_AA)
        return np.clip(bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 10.0) * 0.72 + cv2.GaussianBlur(core, (0, 0), 1.5) * 0.90, 0, 255).astype(np.uint8)


class DeathEmbraceField:
    """Blood-crimson Sát Vực runic arena ring, sword-pillar surge & taut energy chain pulses for Omen (`s07a`)."""
    def __init__(self, w: int, h: int, count: int = 54, seed: int = 3208):
        self.w, self.h, self.count = w, h, count
        rng = np.random.default_rng(seed)
        self.xs = rng.uniform(0.06 * w, 0.94 * w, count).astype(np.float32)
        self.ys = rng.uniform(0.08 * h, 0.96 * h, count).astype(np.float32)
        self.ph = rng.uniform(0.0, 1.0, count).astype(np.float32)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        # Pulsing vertical Trụ Kiếm Sát Vực crimson core column (0.50, 0.56 -> 0.85) + planted blade ignition (0.50, 0.50)
        pu = 0.62 + 0.34 * math.sin(t * 6.0)
        cv2.line(glow, (int(self.w * 0.50), int(self.h * 0.56)), (int(self.w * 0.50), int(self.h * 0.85)), (58 * pu, 62 * pu, 255 * pu), 18, cv2.LINE_AA)
        cv2.line(core, (int(self.w * 0.50), int(self.h * 0.56)), (int(self.w * 0.50), int(self.h * 0.85)), (198 * pu, 212 * pu, 255 * pu), 4, cv2.LINE_AA)
        cv2.circle(glow, (int(self.w * 0.50), int(self.h * 0.50)), int(self.w * (0.04 + 0.02 * pu)), (64 * pu, 76 * pu, 255 * pu), -1, cv2.LINE_AA)
        # Burning circular Sát Vực execution arena ring centered at (0.50, 0.85)
        ax, ay = int(self.w * 0.50), int(self.h * 0.85)
        for k in range(3):
            cyc = (t * 1.45 + k * 0.333) % 1.0
            al = math.sin(math.pi * cyc) * 0.94
            rx, ry = int(self.w * (0.36 + 0.10 * cyc)), int(self.h * (0.08 + 0.03 * cyc))
            ang0 = int((t * 190.0 + k * 120.0) % 360)
            cv2.ellipse(glow, (ax, ay), (rx, ry), 0, ang0, ang0 + 230, (52 * al, 56 * al, 255 * al), 14, cv2.LINE_AA)
            cv2.ellipse(core, (ax, ay), (rx, ry), 0, ang0, ang0 + 230, (205 * al, 215 * al, 255 * al), 3, cv2.LINE_AA)
        # Energy surges racing outward along the 4 taut red chains binding the raiders
        px0, py0 = int(self.w * 0.50), int(self.h * 0.69)
        for k, (tx_f, ty_f) in enumerate(((0.24, 0.74), (0.74, 0.74), (0.34, 0.82), (0.71, 0.82))):
            cyc = (t * 2.1 + k * 0.25) % 1.0
            al = math.sin(math.pi * cyc) * 0.92
            bx = int(px0 + (self.w * tx_f - px0) * cyc)
            by = int(py0 + (self.h * ty_f - py0) * cyc)
            cv2.line(glow, (px0, py0), (bx, by), (60 * al, 68 * al, 255 * al), 9, cv2.LINE_AA)
            cv2.circle(core, (bx, by), 4, (220 * al, 228 * al, 255 * al), -1, cv2.LINE_AA)
        # Rising blood-crimson embers across Shadow Cave
        for i in range(self.count):
            cyc = (t * 1.38 + self.ph[i]) % 1.0
            px = int(self.xs[i] + math.sin(t * 2.6 + i) * 24.0)
            py = int((self.ys[i] - cyc * self.h * 0.44) % self.h)
            al = math.sin(math.pi * cyc) * 0.90
            cv2.circle(glow, (px, py), 8, (56 * al, 68 * al, 255 * al), -1, cv2.LINE_AA)
            cv2.circle(core, (px, py), 2, (218 * al, 225 * al, 255 * al), -1, cv2.LINE_AA)
        return np.clip(bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 10.0) * 0.72 + cv2.GaussianBlur(core, (0, 0), 1.5) * 0.90, 0, 255).astype(np.uint8)


class AbyssalDuelField:
    """Real-time 1080p Blood-Crimson Sát Khí, Sát Kiếm, Sát Niệm & Sát Vực melee VFX (`beckon`, `parry`, `execute`, `aftermath`) for Omen (`EP32`)."""
    def __init__(self, w: int, h: int, mode: str = "execute", seed: int = 3250):
        self.w, self.h, self.mode = w, h, mode
        rng = np.random.default_rng(seed)
        self.ph = rng.uniform(0.0, 1.0, 44).astype(np.float32)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        if self.mode == "beckon":
            # Sát Kiếm crimson chain-whip surging from Omen's right hand (0.17, 0.33) -> trapped raiders (0.77, 0.62) & (0.66, 0.72)
            x0, y0 = int(self.w * 0.17), int(self.h * 0.33)
            for k, (tx_f, ty_f) in enumerate(((0.77, 0.62), (0.66, 0.72), (0.86, 0.70))):
                cyc = (t * 2.2 + k * 0.33) % 1.0
                al = math.sin(math.pi * cyc) * 0.95
                bx = int(x0 + (self.w * tx_f - x0) * cyc)
                by = int(y0 + (self.h * ty_f - y0) * cyc)
                cv2.line(glow, (x0, y0), (bx, by), (58 * al, 64 * al, 255 * al), 14, cv2.LINE_AA)
                cv2.line(core, (x0, y0), (bx, by), (218 * al, 224 * al, 255 * al), 3, cv2.LINE_AA)
                rx, ry = int(self.w * (0.07 + 0.15 * cyc)), int(self.h * (0.04 + 0.08 * cyc))
                cv2.ellipse(glow, (int(self.w * tx_f), int(self.h * ty_f)), (rx, ry), 0, 0, 360, (54 * al, 60 * al, 255 * al), 10, cv2.LINE_AA)
        elif self.mode == "parry":
            # Sát Niệm crimson deflection barrier centered at (0.50, 0.35) + rebounding battle-axe impact sparks at (0.62, 0.57)
            sh_al = 0.56 + 0.28 * math.sin(t * 7.2)
            cv2.ellipse(glow, (int(self.w * 0.50), int(self.h * 0.35)), (int(self.w * 0.40), int(self.h * 0.24)), 0, 0, 360, (56 * sh_al, 68 * sh_al, 255 * sh_al), 14, cv2.LINE_AA)
            cv2.ellipse(core, (int(self.w * 0.50), int(self.h * 0.35)), (int(self.w * 0.40), int(self.h * 0.24)), 0, 0, 360, (212 * sh_al, 220 * sh_al, 255 * sh_al), 3, cv2.LINE_AA)
            cx, cy = int(self.w * 0.62), int(self.h * 0.57)
            for k in range(3):
                cyc = (t * 2.2 + k * 0.333) % 1.0
                al = math.sin(math.pi * cyc) * 0.96
                rx, ry = int(self.w * (0.08 + 0.28 * cyc)), int(self.h * (0.05 + 0.15 * cyc))
                cv2.ellipse(glow, (cx, cy), (rx, ry), 0, 0, 360, (66 * al, 118 * al, 255 * al), 14, cv2.LINE_AA)
                cv2.ellipse(core, (cx, cy), (rx, ry), 0, 0, 360, (226 * al, 238 * al, 255 * al), 4, cv2.LINE_AA)
        elif self.mode == "execute":
            # Sát Vực twin blood-crimson crescent scythe waves sweeping outward from (0.50, 0.36) + arena pulse at (0.50, 0.53)
            cx, cy = int(self.w * 0.50), int(self.h * 0.36)
            for k in range(4):
                cyc = (t * 2.6 + k * 0.25) % 1.0
                al = math.sin(math.pi * cyc) * 0.96
                rx, ry = int(self.w * (0.28 + 0.22 * cyc)), int(self.h * (0.14 + 0.12 * cyc))
                # Left & right symmetrical crimson crescent slash arcs
                cv2.ellipse(glow, (cx, cy), (rx, ry), 0, 140, 265, (58 * al, 64 * al, 255 * al), 18, cv2.LINE_AA)
                cv2.ellipse(core, (cx, cy), (rx, ry), 0, 140, 265, (226 * al, 232 * al, 255 * al), 5, cv2.LINE_AA)
                cv2.ellipse(glow, (cx, cy), (rx, ry), 0, -85, 40, (58 * al, 64 * al, 255 * al), 18, cv2.LINE_AA)
                cv2.ellipse(core, (cx, cy), (rx, ry), 0, -85, 40, (226 * al, 232 * al, 255 * al), 5, cv2.LINE_AA)
            # Shockwave blasts hammering the hurled raiders in the lower half
            for k, (tx_f, ty_f) in enumerate(((0.20, 0.65), (0.84, 0.65), (0.50, 0.74))):
                cyc = (t * 2.2 + k * 0.33) % 1.0
                al = math.sin(math.pi * cyc) * 0.92
                rx, ry = int(self.w * (0.08 + 0.20 * cyc)), int(self.h * (0.04 + 0.10 * cyc))
                cv2.ellipse(glow, (int(self.w * tx_f), int(self.h * ty_f)), (rx, ry), 0, 0, 360, (56 * al, 68 * al, 255 * al), 12, cv2.LINE_AA)
        for i in range(30):
            cyc = (t * 1.40 + self.ph[i]) % 1.0
            px = int((self.w * ((i * 0.173) % 1.0) + math.sin(t * 2.8 + i) * 28.0) % self.w)
            py = int(self.h * (0.95 - 0.85 * cyc))
            al = math.sin(math.pi * cyc) * 0.88
            cv2.circle(glow, (px, py), 8, (58 * al, 70 * al, 255 * al), -1, cv2.LINE_AA)
            cv2.circle(core, (px, py), 2, (220 * al, 228 * al, 255 * al), -1, cv2.LINE_AA)
        return np.clip(bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 10.0) * 0.72 + cv2.GaussianBlur(core, (0, 0), 1.5) * 0.90, 0, 255).astype(np.uint8)


class DoomspearSkyField:
    """Electric sapphire-blue & violet Không Kích sky lightning & ground target sigil for Zephys (`s07a`)."""
    def __init__(self, w: int, h: int, count: int = 54, seed: int = 3308):
        self.w, self.h, self.count = w, h, count
        rng = np.random.default_rng(seed)
        self.xs = rng.uniform(0.06 * w, 0.94 * w, count).astype(np.float32)
        self.ys = rng.uniform(0.08 * h, 0.96 * h, count).astype(np.float32)
        self.ph = rng.uniform(0.0, 1.0, count).astype(np.float32)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        # Electric sapphire-violet spear charge apex at upper-right spearhead (0.73, 0.09) — clear of face
        sx, sy = int(self.w * 0.73), int(self.h * 0.09)
        pu = 0.62 + 0.34 * math.sin(t * 6.8)
        cv2.circle(glow, (sx, sy), int(self.w * (0.055 + 0.022 * pu)), (255 * pu, 148 * pu, 118 * pu), -1, cv2.LINE_AA)
        cv2.circle(core, (sx, sy), int(self.w * (0.018 + 0.008 * pu)), (255 * pu, 232 * pu, 224 * pu), -1, cv2.LINE_AA)
        # Locking ground Không Kích target ring below at (0.50, 0.87) matching keyframe sigil
        ax, ay = int(self.w * 0.50), int(self.h * 0.87)
        for k in range(3):
            cyc = (t * 1.55 + k * 0.333) % 1.0
            al = math.sin(math.pi * cyc) * 0.94
            rx, ry = int(self.w * (0.36 + 0.10 * cyc)), int(self.h * (0.068 + 0.025 * cyc))
            ang0 = int((t * 210.0 + k * 120.0) % 360)
            cv2.ellipse(glow, (ax, ay), (rx, ry), 0, ang0, ang0 + 230, (255 * al, 142 * al, 112 * al), 14, cv2.LINE_AA)
            cv2.ellipse(core, (ax, ay), (rx, ry), 0, ang0, ang0 + 230, (255 * al, 232 * al, 224 * al), 3, cv2.LINE_AA)
        # Converging storm lightning streaks snapping into Zephys's raised spearhead (kept in upper sky)
        for k in range(4):
            cyc = (t * 2.0 + k * 0.25) % 1.0
            al = math.sin(math.pi * cyc) * 0.88
            ang = -math.pi * 0.95 + k * (math.pi * 0.36)
            ox = int(sx + math.cos(ang) * self.w * 0.26 * (1.0 - cyc))
            oy = int(max(4, sy + math.sin(ang) * self.h * 0.11 * (1.0 - cyc)))
            cv2.line(glow, (ox, oy), (sx, sy), (255 * al, 152 * al, 128 * al), 9, cv2.LINE_AA)
            cv2.line(core, (ox, oy), (sx, sy), (255 * al, 238 * al, 232 * al), 2, cv2.LINE_AA)
        # Rising blue-violet soul sparks through rain
        for i in range(self.count):
            cyc = (t * 1.45 + self.ph[i]) % 1.0
            px = int(self.xs[i] + math.sin(t * 2.8 + i) * 22.0)
            py = int((self.ys[i] - cyc * self.h * 0.45) % self.h)
            al = math.sin(math.pi * cyc) * 0.88
            cv2.circle(glow, (px, py), 8, (255 * al, 150 * al, 122 * al), -1, cv2.LINE_AA)
            cv2.circle(core, (px, py), 2, (255 * al, 234 * al, 226 * al), -1, cv2.LINE_AA)
        return np.clip(bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 10.0) * 0.72 + cv2.GaussianBlur(core, (0, 0), 1.5) * 0.90, 0, 255).astype(np.uint8)


class DoomspearCombatField:
    """Real-time 1080p Sapphire-Violet Doomspear combat VFX (`dash`, `flurry`, `skystrike`, `aftermath`) for Zephys (`EP33`)."""
    def __init__(self, w: int, h: int, mode: str = "skystrike", seed: int = 3350):
        self.w, self.h, self.mode = w, h, mode
        rng = np.random.default_rng(seed)
        self.ph = rng.uniform(0.0, 1.0, 44).astype(np.float32)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        if self.mode == "dash":
            # Đâm Lao piercing diagonal sapphire-violet lightning thrust onto Veda sunburst shields (0.50,0.47)->(0.76,0.61)
            x0, y0 = int(self.w * 0.50), int(self.h * 0.47)
            x1, y1 = int(self.w * 0.76), int(self.h * 0.61)
            for k in range(3):
                cyc = (t * 2.3 + k * 0.333) % 1.0
                al = math.sin(math.pi * cyc) * 0.96
                bx = int(x0 + (x1 - x0) * cyc)
                by = int(y0 + (y1 - y0) * cyc)
                cv2.line(glow, (x0, y0), (bx, by), (255 * al, 152 * al, 118 * al), 18, cv2.LINE_AA)
                cv2.line(core, (x0, y0), (bx, by), (255 * al, 238 * al, 232 * al), 4, cv2.LINE_AA)
                rx, ry = int(self.w * (0.07 + 0.18 * cyc)), int(self.h * (0.04 + 0.09 * cyc))
                cv2.ellipse(glow, (x1, y1), (rx, ry), 0, 0, 360, (255 * al, 146 * al, 114 * al), 11, cv2.LINE_AA)
        elif self.mode == "flurry":
            # Liên Kích 5 rapid overlapping glowing cyan-violet afterimage spear thrusts (aligned to s06 tips, clear of face)
            sx, sy = int(self.w * 0.55), int(self.h * 0.46)
            targets = ((0.17, 0.58), (0.41, 0.67), (0.62, 0.65), (0.82, 0.60), (0.94, 0.53))
            for k, (tx_f, ty_f) in enumerate(targets):
                cyc = (t * 2.8 + k * 0.20) % 1.0
                al = math.sin(math.pi * cyc) * 0.96
                bx = int(sx + (self.w * tx_f - sx) * cyc)
                by = int(sy + (self.h * ty_f - sy) * cyc)
                cv2.line(glow, (sx, sy), (bx, by), (255 * al, 156 * al, 128 * al), 14, cv2.LINE_AA)
                cv2.line(core, (sx, sy), (bx, by), (255 * al, 240 * al, 236 * al), 4, cv2.LINE_AA)
                cv2.circle(glow, (bx, by), 15, (255 * al, 168 * al, 142 * al), -1, cv2.LINE_AA)
        elif self.mode == "skystrike":
            # Không Kích ground impact at (0.49, 0.76) + blazing spear blade (0.49, 0.62->0.76) + radial shockwaves (zero face overlap)
            cx, cy = int(self.w * 0.49), int(self.h * 0.76)
            bp = 0.72 + 0.28 * math.sin(t * 11.0)
            cv2.line(glow, (cx, int(self.h * 0.61)), (cx, cy), (255 * bp, 154 * bp, 126 * bp), 22, cv2.LINE_AA)
            cv2.line(core, (cx, int(self.h * 0.61)), (cx, cy), (255 * bp, 242 * bp, 238 * bp), 6, cv2.LINE_AA)
            cv2.circle(glow, (cx, cy), int(self.w * (0.065 + 0.025 * bp)), (255 * bp, 162 * bp, 134 * bp), -1, cv2.LINE_AA)
            for k in range(4):
                cyc = (t * 2.4 + k * 0.25) % 1.0
                al = math.sin(math.pi * cyc) * 0.96
                rx, ry = int(self.w * (0.10 + 0.40 * cyc)), int(self.h * (0.04 + 0.13 * cyc))
                cv2.ellipse(glow, (cx, cy), (rx, ry), 0, 0, 360, (255 * al, 148 * al, 120 * al), 15, cv2.LINE_AA)
                cv2.ellipse(core, (cx, cy), (rx, ry), 0, 0, 360, (255 * al, 238 * al, 232 * al), 4, cv2.LINE_AA)
            for ang_deg in (-155, -25, 145, 38):
                rad = math.radians(ang_deg)
                cyc = (t * 2.9 + (ang_deg % 90) / 90.0) % 1.0
                al = math.sin(math.pi * cyc) * 0.92
                ex = int(cx + math.cos(rad) * self.w * (0.18 + 0.36 * cyc))
                ey = int(cy + math.sin(rad) * self.h * (0.08 + 0.14 * cyc))
                cv2.line(glow, (cx, cy), (ex, ey), (255 * al, 152 * al, 124 * al), 10, cv2.LINE_AA)
                cv2.line(core, (cx, cy), (ex, ey), (255 * al, 238 * al, 232 * al), 3, cv2.LINE_AA)
        elif self.mode == "aftermath":
            # Smoldering sapphire-violet crater glow at (0.50, 0.66) on s07c
            cx, cy = int(self.w * 0.50), int(self.h * 0.66)
            pu = 0.50 + 0.30 * math.sin(t * 3.2)
            cv2.ellipse(glow, (cx, cy), (int(self.w * 0.16), int(self.h * 0.055)), 0, 0, 360, (255 * pu, 130 * pu, 108 * pu), -1, cv2.LINE_AA)
        for i in range(30):
            cyc = (t * 1.45 + self.ph[i]) % 1.0
            px = int((self.w * ((i * 0.173) % 1.0) + math.sin(t * 2.8 + i) * 26.0) % self.w)
            py = int(self.h * (0.95 - 0.85 * cyc))
            al = math.sin(math.pi * cyc) * 0.88
            cv2.circle(glow, (px, py), 8, (255 * al, 154 * al, 126 * al), -1, cv2.LINE_AA)
            cv2.circle(core, (px, py), 2, (255 * al, 236 * al, 230 * al), -1, cv2.LINE_AA)
        return np.clip(bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 10.0) * 0.72 + cv2.GaussianBlur(core, (0, 0), 1.5) * 0.90, 0, 255).astype(np.uint8)


class ExecutionChainField:
    """Sacred Dawn-Gold & Blood-Crimson Hành Quyết taut chain tether + ground execution sigil for Enzo (`s07a`)."""
    def __init__(self, w: int, h: int, count: int = 54, seed: int = 3408):
        self.w, self.h, self.count = w, h, count
        rng = np.random.default_rng(seed)
        self.xs = rng.uniform(0.06 * w, 0.94 * w, count).astype(np.float32)
        self.ys = rng.uniform(0.08 * h, 0.96 * h, count).astype(np.float32)
        self.ph = rng.uniform(0.0, 1.0, count).astype(np.float32)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        # Radiant golden dawn shafts streaming from upper-right sky behind Enzo (keep face clear!)
        for bi, (bx0, bx1) in enumerate(((0.76, 0.56), (0.64, 0.42))):
            al = 0.22 + 0.14 * math.sin(t * 2.6 + bi * 1.4)
            cv2.line(glow, (int(self.w * bx0), 0), (int(self.w * bx1), int(self.h * 0.44)), (120 * al, 206 * al, 255 * al), 44, cv2.LINE_AA)
        # Locking golden-crimson ground Hành Quyết rune sigil at (0.50, 0.82) matching s07a keyframe
        ax, ay = int(self.w * 0.50), int(self.h * 0.82)
        for k in range(3):
            cyc = (t * 1.60 + k * 0.333) % 1.0
            al = math.sin(math.pi * cyc) * 0.94
            rx, ry = int(self.w * (0.28 + 0.10 * cyc)), int(self.h * (0.056 + 0.022 * cyc))
            ang0 = int((t * 195.0 + k * 120.0) % 360)
            col_g = (96 * al, 194 * al, 255 * al) if k % 2 == 0 else (68 * al, 84 * al, 255 * al)
            cv2.ellipse(glow, (ax, ay), (rx, ry), 0, ang0, ang0 + 235, col_g, 13, cv2.LINE_AA)
            cv2.ellipse(core, (ax, ay), (rx, ry), 0, ang0, ang0 + 235, (215 * al, 240 * al, 255 * al), 3, cv2.LINE_AA)
        # Taut blazing Câu Hồn chain link matching s07a diagonal (0.64, 0.39) -> (0.34, 0.63) + twin sickle aura glow
        p0, p1 = (int(self.w * 0.64), int(self.h * 0.39)), (int(self.w * 0.34), int(self.h * 0.63))
        pu = 0.66 + 0.34 * math.sin(t * 7.2)
        cv2.line(glow, p0, p1, (84 * pu, 166 * pu, 255 * pu), 14, cv2.LINE_AA)
        cv2.line(core, p0, p1, (226 * pu, 244 * pu, 255 * pu), 3, cv2.LINE_AA)
        for sx_f, sy_f in ((0.29, 0.43), (0.71, 0.43)):
            cv2.circle(glow, (int(self.w * sx_f), int(self.h * sy_f)), int(self.w * (0.048 + 0.015 * pu)), (90 * pu, 178 * pu, 255 * pu), -1, cv2.LINE_AA)
        # Rising sacred dawn-gold & crimson sparks
        for i in range(self.count):
            cyc = (t * 1.40 + self.ph[i]) % 1.0
            px = int(self.xs[i] + math.sin(t * 2.6 + i) * 22.0)
            py = int((self.ys[i] - cyc * self.h * 0.44) % self.h)
            al = math.sin(math.pi * cyc) * 0.86
            col = (108 * al, 198 * al, 255 * al) if (i % 3 != 0) else (68 * al, 80 * al, 255 * al)
            cv2.circle(glow, (px, py), 8, col, -1, cv2.LINE_AA)
            cv2.circle(core, (px, py), 2, (232 * al, 244 * al, 255 * al), -1, cv2.LINE_AA)
        return np.clip(bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 10.0) * 0.70 + cv2.GaussianBlur(core, (0, 0), 1.5) * 0.88, 0, 255).astype(np.uint8)


class JudgmentReapCombatField:
    """Real-time 1080p Dawn-Gold & Crimson Tỏa Liêm combat VFX (`hook`, `pursuit`, `execute`, `aftermath`) for Enzo (`EP34`)."""
    def __init__(self, w: int, h: int, mode: str = "execute", seed: int = 3450):
        self.w, self.h, self.mode = w, h, mode
        rng = np.random.default_rng(seed)
        self.ph = rng.uniform(0.0, 1.0, 44).astype(np.float32)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        if self.mode == "hook":
            # Câu Hồn blazing golden-crimson hooked chain matching s05 hand (0.35, 0.39) -> Commander chest (0.76, 0.52)
            x0, y0 = int(self.w * 0.35), int(self.h * 0.39)
            x1, y1 = int(self.w * 0.76), int(self.h * 0.52)
            for k in range(3):
                cyc = (t * 2.3 + k * 0.333) % 1.0
                al = math.sin(math.pi * cyc) * 0.96
                bx = int(x0 + (x1 - x0) * cyc)
                by = int(y0 + (y1 - y0) * cyc)
                cv2.line(glow, (x0, y0), (bx, by), (88 * al, 178 * al, 255 * al), 15, cv2.LINE_AA)
                cv2.line(core, (x0, y0), (bx, by), (225 * al, 242 * al, 255 * al), 4, cv2.LINE_AA)
                rx, ry = int(self.w * (0.06 + 0.16 * cyc)), int(self.h * (0.04 + 0.08 * cyc))
                cv2.ellipse(glow, (x1, y1), (rx, ry), 0, 0, 360, (66 * al, 92 * al, 255 * al), 11, cv2.LINE_AA)
        elif self.mode == "pursuit":
            # Truy Bức golden dash trails + taut crimson-gold chain matching s06 hands (0.86, 0.48) -> Commander (0.24, 0.69)
            sx, sy = int(self.w * 0.86), int(self.h * 0.48)
            tx, ty = int(self.w * 0.24), int(self.h * 0.69)
            for k in range(3):
                cyc = (t * 2.6 + k * 0.333) % 1.0
                al = math.sin(math.pi * cyc) * 0.95
                bx = int(sx + (tx - sx) * cyc)
                by = int(sy + (ty - sy) * cyc)
                cv2.line(glow, (sx, sy), (bx, by), (94 * al, 186 * al, 255 * al), 14, cv2.LINE_AA)
                cv2.line(core, (sx, sy), (bx, by), (228 * al, 244 * al, 255 * al), 4, cv2.LINE_AA)
                rx, ry = int(self.w * (0.07 + 0.18 * cyc)), int(self.h * (0.04 + 0.09 * cyc))
                cv2.ellipse(glow, (tx, ty), (rx, ry), 0, 0, 360, (66 * al, 96 * al, 255 * al), 12, cv2.LINE_AA)
        elif self.mode == "execute":
            # Hành Quyết twin symmetrical sweeping golden-white & blood-crimson crescent slashes below Enzo's face + radial shockwaves
            cx, cy = int(self.w * 0.50), int(self.h * 0.54)
            for k in range(4):
                cyc = (t * 2.5 + k * 0.25) % 1.0
                al = math.sin(math.pi * cyc) * 0.96
                rx, ry = int(self.w * (0.28 + 0.22 * cyc)), int(self.h * (0.11 + 0.10 * cyc))
                col_g = (98 * al, 198 * al, 255 * al) if k % 2 == 0 else (64 * al, 82 * al, 255 * al)
                cv2.ellipse(glow, (cx, cy), (rx, ry), 0, 145, 250, col_g, 18, cv2.LINE_AA)
                cv2.ellipse(core, (cx, cy), (rx, ry), 0, 145, 250, (232 * al, 246 * al, 255 * al), 5, cv2.LINE_AA)
                cv2.ellipse(glow, (cx, cy), (rx, ry), 0, -70, 35, col_g, 18, cv2.LINE_AA)
                cv2.ellipse(core, (cx, cy), (rx, ry), 0, -70, 35, (232 * al, 246 * al, 255 * al), 5, cv2.LINE_AA)
            for k, (tx_f, ty_f) in enumerate(((0.20, 0.68), (0.82, 0.68), (0.50, 0.78))):
                cyc = (t * 2.3 + k * 0.33) % 1.0
                al = math.sin(math.pi * cyc) * 0.90
                rx, ry = int(self.w * (0.08 + 0.20 * cyc)), int(self.h * (0.04 + 0.09 * cyc))
                cv2.ellipse(glow, (int(self.w * tx_f), int(self.h * ty_f)), (rx, ry), 0, 0, 360, (86 * al, 166 * al, 255 * al), 12, cv2.LINE_AA)
        elif self.mode == "aftermath":
            # Soft warm sunrise glow & fading crimson-gold brushstroke wisps at battlefield center (0.50, 0.64)
            cx, cy = int(self.w * 0.50), int(self.h * 0.64)
            pu = 0.45 + 0.25 * math.sin(t * 3.0)
            cv2.ellipse(glow, (cx, cy), (int(self.w * 0.18), int(self.h * 0.06)), 0, 0, 360, (112 * pu, 198 * pu, 255 * pu), -1, cv2.LINE_AA)
        for i in range(30):
            cyc = (t * 1.40 + self.ph[i]) % 1.0
            px = int((self.w * ((i * 0.173) % 1.0) + math.sin(t * 2.7 + i) * 26.0) % self.w)
            py = int(self.h * (0.95 - 0.85 * cyc))
            al = math.sin(math.pi * cyc) * 0.86
            col = (106 * al, 196 * al, 255 * al) if (i % 3 != 0) else (66 * al, 84 * al, 255 * al)
            cv2.circle(glow, (px, py), 8, col, -1, cv2.LINE_AA)
            cv2.circle(core, (px, py), 2, (232 * al, 246 * al, 255 * al), -1, cv2.LINE_AA)
        return np.clip(bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 10.0) * 0.70 + cv2.GaussianBlur(core, (0, 0), 1.5) * 0.88, 0, 255).astype(np.uint8)


class InfernoFistChargeField:
    """Blazing Molten Orange-Crimson Tả Xung Hữu Đột fighting-chi vortex & ground fire ring for Raz (`s07a`)."""
    def __init__(self, w: int, h: int, count: int = 56, seed: int = 3508):
        self.w, self.h, self.count = w, h, count
        rng = np.random.default_rng(seed)
        self.xs = rng.uniform(0.06 * w, 0.94 * w, count).astype(np.float32)
        self.ys = rng.uniform(0.08 * h, 0.96 * h, count).astype(np.float32)
        self.ph = rng.uniform(0.0, 1.0, count).astype(np.float32)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        # Swirling molten orange-red ground fire rings matching s07a cracked molten stone (0.50, 0.80)
        ax, ay = int(self.w * 0.50), int(self.h * 0.80)
        for k in range(3):
            cyc = (t * 1.75 + k * 0.333) % 1.0
            al = math.sin(math.pi * cyc) * 0.94
            rx, ry = int(self.w * (0.26 + 0.18 * cyc)), int(self.h * (0.055 + 0.032 * cyc))
            ang0 = int((t * 230.0 + k * 120.0) % 360)
            col_g = (48 * al, 128 * al, 255 * al) if k % 2 == 0 else (38 * al, 74 * al, 255 * al)
            cv2.ellipse(glow, (ax, ay), (rx, ry), 0, ang0, ang0 + 240, col_g, 15, cv2.LINE_AA)
            cv2.ellipse(core, (ax, ay), (rx, ry), 0, ang0, ang0 + 240, (186 * al, 232 * al, 255 * al), 3, cv2.LINE_AA)
        # Twin blazing gauntlet flare cores matching s07a fists (0.17, 0.50) & (0.84, 0.52)
        pu = 0.65 + 0.35 * math.sin(t * 7.8)
        for fx_f, fy_f in ((0.17, 0.50), (0.84, 0.52)):
            cv2.circle(glow, (int(self.w * fx_f), int(self.h * fy_f)), int(self.w * (0.055 + 0.020 * pu)), (52 * pu, 134 * pu, 255 * pu), -1, cv2.LINE_AA)
            cv2.circle(core, (int(self.w * fx_f), int(self.h * fy_f)), int(self.w * (0.018 + 0.008 * pu)), (204 * pu, 238 * pu, 255 * pu), -1, cv2.LINE_AA)
        # Rising blazing ember sparks
        for i in range(self.count):
            cyc = (t * 1.55 + self.ph[i]) % 1.0
            px = int(self.xs[i] + math.sin(t * 3.1 + i) * 26.0)
            py = int((self.ys[i] - cyc * self.h * 0.48) % self.h)
            al = math.sin(math.pi * cyc) * 0.90
            col = (54 * al, 146 * al, 255 * al) if (i % 3 != 0) else (42 * al, 84 * al, 255 * al)
            cv2.circle(glow, (px, py), 9, col, -1, cv2.LINE_AA)
            cv2.circle(core, (px, py), 2, (220 * al, 244 * al, 255 * al), -1, cv2.LINE_AA)
        return np.clip(bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 10.0) * 0.72 + cv2.GaussianBlur(core, (0, 0), 1.5) * 0.90, 0, 255).astype(np.uint8)


class BlazingFistCombatField:
    """Real-time 1080p Molten Ember-Orange boxing chi VFX (`vacuum`, `uppercut`, `flurry`, `aftermath`) for Raz (`EP35`)."""
    def __init__(self, w: int, h: int, mode: str = "flurry", seed: int = 3550):
        self.w, self.h, self.mode = w, h, mode
        rng = np.random.default_rng(seed)
        self.ph = rng.uniform(0.0, 1.0, 44).astype(np.float32)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        if self.mode == "vacuum":
            # Cú Đấm Chân Không blazing fireball shockwave matching s05 fist (0.74, 0.35) -> blast right (0.96, 0.34) + shield shatter (0.79, 0.51)
            x0, y0 = int(self.w * 0.74), int(self.h * 0.35)
            x1, y1 = int(self.w * 0.96), int(self.h * 0.34)
            sx1, sy1 = int(self.w * 0.79), int(self.h * 0.51)
            for k in range(3):
                cyc = (t * 2.5 + k * 0.333) % 1.0
                al = math.sin(math.pi * cyc) * 0.96
                bx = int(x0 + (x1 - x0) * cyc)
                by = int(y0 + (y1 - y0) * cyc)
                cv2.line(glow, (x0, y0), (bx, by), (52 * al, 142 * al, 255 * al), 18, cv2.LINE_AA)
                cv2.line(core, (x0, y0), (bx, by), (210 * al, 240 * al, 255 * al), 5, cv2.LINE_AA)
                cv2.circle(glow, (bx, by), int(self.w * (0.045 + 0.03 * cyc)), (46 * al, 132 * al, 255 * al), -1, cv2.LINE_AA)
                rx, ry = int(self.w * (0.06 + 0.14 * cyc)), int(self.h * (0.035 + 0.08 * cyc))
                cv2.ellipse(glow, (sx1, sy1), (rx, ry), 0, 0, 360, (48 * al, 118 * al, 255 * al), 12, cv2.LINE_AA)
        elif self.mode == "uppercut":
            # Cú Đấm Thăng Hoa roaring vertical fire column matching s06 vortex (0.60, 0.72) -> (0.76, 0.08) (clear of face at 0.37)
            x0, y0, x1, y1 = int(self.w * 0.60), int(self.h * 0.72), int(self.w * 0.76), int(self.h * 0.08)
            for k in range(3):
                cyc = (t * 2.6 + k * 0.333) % 1.0
                al = math.sin(math.pi * cyc) * 0.95
                bx = int(x0 + (x1 - x0) * cyc)
                by = int(y0 + (y1 - y0) * cyc)
                rx, ry = int(self.w * (0.12 + 0.14 * cyc)), int(self.h * (0.035 + 0.045 * cyc))
                cv2.ellipse(glow, (bx, by), (rx, ry), 0, 0, 360, (48 * al, 128 * al, 255 * al), 14, cv2.LINE_AA)
                cv2.ellipse(core, (bx, by), (rx, ry), 0, 0, 360, (206 * al, 238 * al, 255 * al), 4, cv2.LINE_AA)
        elif self.mode == "flurry":
            # Tả Xung Hữu Đột colossal radial twin-fist molten inferno shockwave below Raz's face + directional blast rings
            cx, cy = int(self.w * 0.50), int(self.h * 0.56)
            for k in range(4):
                cyc = (t * 2.5 + k * 0.25) % 1.0
                al = math.sin(math.pi * cyc) * 0.96
                rx, ry = int(self.w * (0.14 + 0.36 * cyc)), int(self.h * (0.07 + 0.15 * cyc))
                col_g = (52 * al, 146 * al, 255 * al) if k % 2 == 0 else (38 * al, 84 * al, 255 * al)
                cv2.ellipse(glow, (cx, cy), (rx, ry), 0, 0, 360, col_g, 16, cv2.LINE_AA)
                cv2.ellipse(core, (cx, cy), (rx, ry), 0, 0, 360, (214 * al, 242 * al, 255 * al), 4, cv2.LINE_AA)
            for k, (tx_f, ty_f) in enumerate(((0.18, 0.66), (0.82, 0.66), (0.50, 0.78))):
                cyc = (t * 2.4 + k * 0.33) % 1.0
                al = math.sin(math.pi * cyc) * 0.92
                rx, ry = int(self.w * (0.08 + 0.20 * cyc)), int(self.h * (0.04 + 0.09 * cyc))
                cv2.ellipse(glow, (int(self.w * tx_f), int(self.h * ty_f)), (rx, ry), 0, 0, 360, (48 * al, 126 * al, 255 * al), 12, cv2.LINE_AA)
        elif self.mode == "aftermath":
            # Warm ember glow behind bridge contrasting bright sunlit sky of Norman ahead
            cx, cy = int(self.w * 0.50), int(self.h * 0.68)
            pu = 0.45 + 0.25 * math.sin(t * 3.0)
            cv2.ellipse(glow, (cx, cy), (int(self.w * 0.18), int(self.h * 0.06)), 0, 0, 360, (66 * pu, 152 * pu, 255 * pu), -1, cv2.LINE_AA)
        for i in range(30):
            cyc = (t * 1.50 + self.ph[i]) % 1.0
            px = int((self.w * ((i * 0.173) % 1.0) + math.sin(t * 2.9 + i) * 28.0) % self.w)
            py = int(self.h * (0.95 - 0.85 * cyc))
            al = math.sin(math.pi * cyc) * 0.88
            col = (54 * al, 144 * al, 255 * al) if (i % 3 != 0) else (42 * al, 84 * al, 255 * al)
            cv2.circle(glow, (px, py), 8, col, -1, cv2.LINE_AA)
            cv2.circle(core, (px, py), 2, (220 * al, 244 * al, 255 * al), -1, cv2.LINE_AA)
        return np.clip(bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 10.0) * 0.72 + cv2.GaussianBlur(core, (0, 0), 1.5) * 0.90, 0, 255).astype(np.uint8)


class DroneDropField:
    """Bioluminescent Emerald-Violet Hiểm Họa Không Trung aerial lock-on reticle & insectoid wing shimmer for Kriknak (`s07a`)."""
    def __init__(self, w: int, h: int, count: int = 52, seed: int = 3608):
        self.w, self.h, self.count = w, h, count
        rng = np.random.default_rng(seed)
        self.xs = rng.uniform(0.06 * w, 0.94 * w, count).astype(np.float32)
        self.ys = rng.uniform(0.08 * h, 0.94 * h, count).astype(np.float32)
        self.ph = rng.uniform(0.0, 1.0, count).astype(np.float32)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        # Spinning lethal emerald-violet aerial target lock reticle on crypt floor below (0.50, 0.80)
        ax, ay = int(self.w * 0.50), int(self.h * 0.80)
        for k in range(3):
            cyc = (t * 1.65 + k * 0.333) % 1.0
            al = math.sin(math.pi * cyc) * 0.94
            rx, ry = int(self.w * (0.24 + 0.19 * cyc)), int(self.h * (0.052 + 0.030 * cyc))
            ang0 = int((t * 240.0 + k * 120.0) % 360)
            col_g = (118 * al, 255 * al, 96 * al) if k % 2 == 0 else (238 * al, 84 * al, 212 * al)
            cv2.ellipse(glow, (ax, ay), (rx, ry), 0, ang0, ang0 + 235, col_g, 14, cv2.LINE_AA)
            cv2.ellipse(core, (ax, ay), (rx, ry), 0, ang0, ang0 + 235, (215 * al, 255 * al, 224 * al), 3, cv2.LINE_AA)
        # High-frequency emerald-violet wing-vibration shimmer rays flanking soaring Kriknak
        pu = 0.60 + 0.40 * math.sin(t * 11.5)
        for wx_f, wy_f in ((0.20, 0.34), (0.80, 0.34)):
            cv2.circle(glow, (int(self.w * wx_f), int(self.h * wy_f)), int(self.w * (0.060 + 0.022 * pu)), (120 * pu, 255 * pu, 110 * pu), -1, cv2.LINE_AA)
            cv2.circle(core, (int(self.w * wx_f), int(self.h * wy_f)), int(self.w * (0.018 + 0.008 * pu)), (225 * pu, 255 * pu, 232 * pu), -1, cv2.LINE_AA)
        for i in range(self.count):
            cyc = (t * 1.65 + self.ph[i]) % 1.0
            px = int(self.xs[i] + math.sin(t * 3.8 + i) * 24.0)
            py = int((self.ys[i] + cyc * self.h * 0.35) % self.h)
            al = math.sin(math.pi * cyc) * 0.88
            col = (122 * al, 255 * al, 102 * al) if (i % 3 != 0) else (236 * al, 92 * al, 218 * al)
            cv2.circle(glow, (px, py), 8, col, -1, cv2.LINE_AA)
            cv2.circle(core, (px, py), 2, (226 * al, 255 * al, 234 * al), -1, cv2.LINE_AA)
        return np.clip(bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 10.0) * 0.72 + cv2.GaussianBlur(core, (0, 0), 1.5) * 0.90, 0, 255).astype(np.uint8)


class BeetleCombatField:
    """Real-time 1080p Emerald-Violet insectoid venom & chitin shockwave VFX (`larva`, `charge`, `dive`, `aftermath`) for Kriknak (`EP36`)."""
    def __init__(self, w: int, h: int, mode: str = "dive", seed: int = 3650):
        self.w, self.h, self.mode = w, h, mode
        rng = np.random.default_rng(seed)
        self.ph = rng.uniform(0.0, 1.0, 44).astype(np.float32)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        if self.mode == "larva":
            # Ấu Trùng Quỷ glowing emerald-violet parasitic insects streaming from left/upper-left into armored target on right!
            x0, y0 = int(self.w * 0.42), int(self.h * 0.38)
            x1, y1 = int(self.w * 0.80), int(self.h * 0.56)
            for k in range(4):
                cyc = (t * 2.4 + k * 0.25) % 1.0
                al = math.sin(math.pi * cyc) * 0.95
                bx = int(x0 + (x1 - x0) * cyc + math.sin(cyc * 9.0 + k * 1.7) * 28.0)
                by = int(y0 + (y1 - y0) * cyc + math.cos(cyc * 7.0 + k) * 24.0)
                col = (118 * al, 255 * al, 98 * al) if k % 2 == 0 else (238 * al, 84 * al, 212 * al)
                cv2.circle(glow, (bx, by), int(self.w * (0.032 + 0.02 * cyc)), col, -1, cv2.LINE_AA)
                cv2.circle(core, (bx, by), 6, (226 * al, 255 * al, 232 * al), -1, cv2.LINE_AA)
            cyc2 = (t * 2.2) % 1.0
            al2 = math.sin(math.pi * cyc2) * 0.92
            cv2.ellipse(glow, (x1, y1), (int(self.w * (0.07 + 0.16 * cyc2)), int(self.h * (0.04 + 0.08 * cyc2))), 0, 0, 360, (118 * al2, 255 * al2, 102 * al2), 12, cv2.LINE_AA)
        elif self.mode == "charge":
            # Bọ Húc high-speed diagonal obsidian-emerald slash trails slicing across right/lower center (clear of face!)
            for k in range(3):
                cyc = (t * 2.6 + k * 0.333) % 1.0
                al = math.sin(math.pi * cyc) * 0.95
                p0 = (int(self.w * (0.14 + 0.06 * k)), int(self.h * (0.58 + 0.05 * k)))
                p1 = (int(self.w * (0.88 - 0.04 * k)), int(self.h * (0.48 + 0.06 * k)))
                bx = int(p0[0] + (p1[0] - p0[0]) * cyc)
                by = int(p0[1] + (p1[1] - p0[1]) * cyc)
                col = (122 * al, 255 * al, 104 * al) if k % 2 == 0 else (238 * al, 86 * al, 216 * al)
                cv2.line(glow, p0, (bx, by), col, 16, cv2.LINE_AA)
                cv2.line(core, p0, (bx, by), (226 * al, 255 * al, 234 * al), 4, cv2.LINE_AA)
        elif self.mode == "dive":
            # Hiểm Họa Không Trung colossal radial emerald-violet crater impact below Kriknak's horn & wings!
            cx, cy = int(self.w * 0.50), int(self.h * 0.62)
            for k in range(4):
                cyc = (t * 2.4 + k * 0.25) % 1.0
                al = math.sin(math.pi * cyc) * 0.96
                rx, ry = int(self.w * (0.14 + 0.36 * cyc)), int(self.h * (0.07 + 0.15 * cyc))
                col_g = (118 * al, 255 * al, 96 * al) if k % 2 == 0 else (238 * al, 84 * al, 212 * al)
                cv2.ellipse(glow, (cx, cy), (rx, ry), 0, 0, 360, col_g, 16, cv2.LINE_AA)
                cv2.ellipse(core, (cx, cy), (rx, ry), 0, 0, 360, (226 * al, 255 * al, 234 * al), 4, cv2.LINE_AA)
            for k, (tx_f, ty_f) in enumerate(((0.18, 0.70), (0.82, 0.70), (0.50, 0.80))):
                cyc = (t * 2.3 + k * 0.33) % 1.0
                al = math.sin(math.pi * cyc) * 0.92
                rx, ry = int(self.w * (0.08 + 0.19 * cyc)), int(self.h * (0.04 + 0.08 * cyc))
                cv2.ellipse(glow, (int(self.w * tx_f), int(self.h * ty_f)), (rx, ry), 0, 0, 360, (124 * al, 255 * al, 108 * al), 12, cv2.LINE_AA)
        elif self.mode == "aftermath":
            # Quiet luminous violet-emerald spirit mist resonating from Kriknak's grafted horn
            cx, cy = int(self.w * 0.50), int(self.h * 0.64)
            pu = 0.45 + 0.25 * math.sin(t * 2.8)
            cv2.ellipse(glow, (cx, cy), (int(self.w * 0.20), int(self.h * 0.06)), 0, 0, 360, (215 * pu, 110 * pu, 230 * pu), -1, cv2.LINE_AA)
        for i in range(28):
            cyc = (t * 1.50 + self.ph[i]) % 1.0
            px = int((self.w * ((i * 0.173) % 1.0) + math.sin(t * 3.0 + i) * 26.0) % self.w)
            py = int(self.h * (0.94 - 0.82 * cyc))
            al = math.sin(math.pi * cyc) * 0.86
            col = (122 * al, 255 * al, 102 * al) if (i % 3 != 0) else (236 * al, 88 * al, 214 * al)
            cv2.circle(glow, (px, py), 8, col, -1, cv2.LINE_AA)
            cv2.circle(core, (px, py), 2, (226 * al, 255 * al, 234 * al), -1, cv2.LINE_AA)
        return np.clip(bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 10.0) * 0.72 + cv2.GaussianBlur(core, (0, 0), 1.5) * 0.90, 0, 255).astype(np.uint8)


class DetonationVortexField:
    """5-stack Voodoo Tà Thuật & Độc Dược emerald-violet arcane rings & rising poison sparks for Mganga (`s07a`)."""
    def __init__(self, w: int, h: int, count: int = 52, seed: int = 3708):
        self.w, self.h, self.count = w, h, count
        rng = np.random.default_rng(seed)
        self.xs = rng.uniform(0.06 * w, 0.94 * w, count).astype(np.float32)
        self.ys = rng.uniform(0.08 * h, 0.94 * h, count).astype(np.float32)
        self.ph = rng.uniform(0.0, 1.0, count).astype(np.float32)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        # Pulsing 5-stack Voodoo sigil circles locking all 3 trapped pursuers on lower marsh floor (0.50, 0.78)
        for idx, (cx_f, cy_f) in enumerate(((0.28, 0.78), (0.52, 0.80), (0.74, 0.77))):
            ax, ay = int(self.w * cx_f), int(self.h * cy_f)
            cyc = (t * 1.75 + idx * 0.33) % 1.0
            al = math.sin(math.pi * cyc) * 0.94
            rx, ry = int(self.w * (0.11 + 0.09 * cyc)), int(self.h * (0.026 + 0.022 * cyc))
            ang0 = int((t * 210.0 + idx * 120.0) % 360)
            col_g = (112 * al, 255 * al, 96 * al) if idx % 2 == 0 else (240 * al, 84 * al, 218 * al)
            cv2.ellipse(glow, (ax, ay), (rx, ry), 0, ang0, ang0 + 250, col_g, 11, cv2.LINE_AA)
            cv2.ellipse(core, (ax, ay), (rx, ry), 0, ang0, ang0 + 250, (226 * al, 255 * al, 234 * al), 2, cv2.LINE_AA)
        # Twin glowing alchemy flare halos framing Mganga's outstretched gloved hands (upper-left & upper-right)
        pu = 0.60 + 0.40 * math.sin(t * 9.5)
        for wx_f, wy_f in ((0.22, 0.36), (0.78, 0.36)):
            cv2.circle(glow, (int(self.w * wx_f), int(self.h * wy_f)), int(self.w * (0.055 + 0.020 * pu)), (118 * pu, 255 * pu, 108 * pu), -1, cv2.LINE_AA)
            cv2.circle(core, (int(self.w * wx_f), int(self.h * wy_f)), int(self.w * (0.016 + 0.008 * pu)), (225 * pu, 255 * pu, 234 * pu), -1, cv2.LINE_AA)
        for i in range(self.count):
            cyc = (t * 1.45 + self.ph[i]) % 1.0
            px = int(self.xs[i] + math.sin(t * 3.2 + i) * 24.0)
            py = int((self.ys[i] - cyc * self.h * 0.38) % self.h)
            al = math.sin(math.pi * cyc) * 0.88
            col = (118 * al, 255 * al, 100 * al) if (i % 3 != 0) else (238 * al, 88 * al, 218 * al)
            cv2.circle(glow, (px, py), 8, col, -1, cv2.LINE_AA)
            cv2.circle(core, (px, py), 2, (226 * al, 255 * al, 234 * al), -1, cv2.LINE_AA)
        return np.clip(bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 10.0) * 0.72 + cv2.GaussianBlur(core, (0, 0), 1.5) * 0.90, 0, 255).astype(np.uint8)


class VoodooCombatField:
    """Real-time 1080p Emerald-Violet Voodoo potion & detonation VFX (`toxic`, `wave`, `burst`, `aftermath`) for Mganga (`EP37`)."""
    def __init__(self, w: int, h: int, mode: str = "burst", seed: int = 3750):
        self.w, self.h, self.mode = w, h, mode
        rng = np.random.default_rng(seed)
        self.ph = rng.uniform(0.0, 1.0, 44).astype(np.float32)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        if self.mode == "toxic":
            # Độc Khí toxic flask arc & billowing emerald-violet poison clouds engulfing distant pursuers on right
            x0, y0 = int(self.w * 0.34), int(self.h * 0.44)
            x1, y1 = int(self.w * 0.76), int(self.h * 0.62)
            for k in range(4):
                cyc = (t * 2.1 + k * 0.25) % 1.0
                al = math.sin(math.pi * cyc) * 0.92
                bx = int(x0 + (x1 - x0) * cyc)
                by = int(y0 + (y1 - y0) * cyc - math.sin(math.pi * cyc) * self.h * 0.08)
                col = (114 * al, 255 * al, 96 * al) if k % 2 == 0 else (238 * al, 84 * al, 218 * al)
                cv2.circle(glow, (bx, by), int(self.w * (0.030 + 0.025 * cyc)), col, -1, cv2.LINE_AA)
                cv2.circle(core, (bx, by), 5, (226 * al, 255 * al, 234 * al), -1, cv2.LINE_AA)
            cyc2 = (t * 1.9) % 1.0
            al2 = math.sin(math.pi * cyc2) * 0.88
            cv2.ellipse(glow, (x1, y1), (int(self.w * (0.09 + 0.18 * cyc2)), int(self.h * (0.045 + 0.08 * cyc2))), 0, 0, 360, (114 * al2, 255 * al2, 98 * al2), 12, cv2.LINE_AA)
        elif self.mode == "wave":
            # Độc Tố undulating neon green-violet energy wave streaming across marsh + emerald healing halo on left
            for k in range(3):
                cyc = (t * 2.4 + k * 0.333) % 1.0
                al = math.sin(math.pi * cyc) * 0.94
                p0 = (int(self.w * 0.28), int(self.h * (0.50 + 0.04 * k)))
                p1 = (int(self.w * 0.86), int(self.h * (0.56 + 0.04 * k)))
                bx = int(p0[0] + (p1[0] - p0[0]) * cyc)
                by = int(p0[1] + (p1[1] - p0[1]) * cyc + math.sin(cyc * 10.0 + k) * 26.0)
                col = (116 * al, 255 * al, 102 * al) if k % 2 == 0 else (238 * al, 86 * al, 218 * al)
                cv2.line(glow, p0, (bx, by), col, 15, cv2.LINE_AA)
                cv2.line(core, p0, (bx, by), (226 * al, 255 * al, 234 * al), 4, cv2.LINE_AA)
            pu = 0.55 + 0.45 * math.sin(t * 7.2)
            cv2.ellipse(glow, (int(self.w * 0.28), int(self.h * 0.56)), (int(self.w * 0.14), int(self.h * 0.045)), 0, 0, 360, (124 * pu, 255 * pu, 134 * pu), 8, cv2.LINE_AA)
        elif self.mode == "burst":
            # Độc Dược colossal 5-stack voodoo explosion pillars erupting across lower marsh (clear of Mganga's head!)
            cx, cy = int(self.w * 0.50), int(self.h * 0.68)
            for k in range(4):
                cyc = (t * 2.4 + k * 0.25) % 1.0
                al = math.sin(math.pi * cyc) * 0.96
                rx, ry = int(self.w * (0.14 + 0.36 * cyc)), int(self.h * (0.065 + 0.14 * cyc))
                col_g = (114 * al, 255 * al, 96 * al) if k % 2 == 0 else (240 * al, 84 * al, 220 * al)
                cv2.ellipse(glow, (cx, cy), (rx, ry), 0, 0, 360, col_g, 16, cv2.LINE_AA)
                cv2.ellipse(core, (cx, cy), (rx, ry), 0, 0, 360, (226 * al, 255 * al, 234 * al), 4, cv2.LINE_AA)
            for k, (tx_f, ty_f) in enumerate(((0.20, 0.72), (0.80, 0.72), (0.50, 0.80))):
                cyc = (t * 2.2 + k * 0.33) % 1.0
                al = math.sin(math.pi * cyc) * 0.92
                rx, ry = int(self.w * (0.08 + 0.18 * cyc)), int(self.h * (0.04 + 0.08 * cyc))
                cv2.ellipse(glow, (int(self.w * tx_f), int(self.h * ty_f)), (rx, ry), 0, 0, 360, (238 * al, 92 * al, 220 * al), 12, cv2.LINE_AA)
        elif self.mode == "aftermath":
            cx, cy = int(self.w * 0.50), int(self.h * 0.64)
            pu = 0.45 + 0.25 * math.sin(t * 2.8)
            cv2.ellipse(glow, (cx, cy), (int(self.w * 0.22), int(self.h * 0.06)), 0, 0, 360, (118 * pu, 245 * pu, 132 * pu), -1, cv2.LINE_AA)
        for i in range(28):
            cyc = (t * 1.45 + self.ph[i]) % 1.0
            px = int((self.w * ((i * 0.173) % 1.0) + math.sin(t * 3.0 + i) * 26.0) % self.w)
            py = int(self.h * (0.94 - 0.82 * cyc))
            al = math.sin(math.pi * cyc) * 0.86
            col = (118 * al, 255 * al, 100 * al) if (i % 3 != 0) else (238 * al, 88 * al, 218 * al)
            cv2.circle(glow, (px, py), 8, col, -1, cv2.LINE_AA)
            cv2.circle(core, (px, py), 2, (226 * al, 255 * al, 234 * al), -1, cv2.LINE_AA)
        return np.clip(bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 10.0) * 0.72 + cv2.GaussianBlur(core, (0, 0), 1.5) * 0.90, 0, 255).astype(np.uint8)


class DarkDominionField:
    """Ma Lực Bóng Tối obsidian-crimson taunt vortex & 10-stack crimson-gold revenge aura for Mina (`s07a`)."""
    def __init__(self, w: int, h: int, count: int = 52, seed: int = 3808):
        self.w, self.h, self.count = w, h, count
        rng = np.random.default_rng(seed)
        self.xs = rng.uniform(0.06 * w, 0.94 * w, count).astype(np.float32)
        self.ys = rng.uniform(0.08 * h, 0.94 * h, count).astype(np.float32)
        self.ph = rng.uniform(0.0, 1.0, count).astype(np.float32)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        # Expanding crimson-violet Dark Dominion taunt vortex rings across courtyard floor (0.50, 0.74)
        ax, ay = int(self.w * 0.50), int(self.h * 0.74)
        for k in range(3):
            cyc = (t * 1.55 + k * 0.333) % 1.0
            al = math.sin(math.pi * cyc) * 0.95
            rx, ry = int(self.w * (0.20 + 0.28 * cyc)), int(self.h * (0.048 + 0.052 * cyc))
            ang0 = int((t * 200.0 + k * 120.0) % 360)
            col_g = (95 * al, 56 * al, 255 * al) if k % 2 == 0 else (218 * al, 68 * al, 198 * al)
            cv2.ellipse(glow, (ax, ay), (rx, ry), 0, ang0, ang0 + 250, col_g, 14, cv2.LINE_AA)
            cv2.ellipse(core, (ax, ay), (rx, ry), 0, ang0, ang0 + 250, (226 * al, 224 * al, 255 * al), 3, cv2.LINE_AA)
        # Pulsing 10-stack crimson-gold revenge flare framing Mina's colossal scythe edge
        pu = 0.60 + 0.40 * math.sin(t * 9.5)
        for wx_f, wy_f in ((0.22, 0.32), (0.78, 0.36)):
            cv2.circle(glow, (int(self.w * wx_f), int(self.h * wy_f)), int(self.w * (0.055 + 0.020 * pu)), (88 * pu, 118 * pu, 255 * pu), -1, cv2.LINE_AA)
            cv2.circle(core, (int(self.w * wx_f), int(self.h * wy_f)), int(self.w * (0.016 + 0.008 * pu)), (220 * pu, 238 * pu, 255 * pu), -1, cv2.LINE_AA)
        for i in range(self.count):
            cyc = (t * 1.50 + self.ph[i]) % 1.0
            px = int(self.xs[i] + math.sin(t * 3.4 + i) * 24.0)
            py = int((self.ys[i] - cyc * self.h * 0.38) % self.h)
            al = math.sin(math.pi * cyc) * 0.88
            col = (92 * al, 58 * al, 255 * al) if (i % 3 != 0) else (105 * al, 195 * al, 255 * al)
            cv2.circle(glow, (px, py), 8, col, -1, cv2.LINE_AA)
            cv2.circle(core, (px, py), 2, (230 * al, 232 * al, 255 * al), -1, cv2.LINE_AA)
        return np.clip(bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 10.0) * 0.72 + cv2.GaussianBlur(core, (0, 0), 1.5) * 0.90, 0, 255).astype(np.uint8)


class ReaperScytheField:
    """Real-time 1080p Crimson-Gold & Shadow scythe combat VFX (`whirl`, `hook`, `reap`, `aftermath`) for Mina (`EP38`)."""
    def __init__(self, w: int, h: int, mode: str = "reap", seed: int = 3850):
        self.w, self.h, self.mode = w, h, mode
        rng = np.random.default_rng(seed)
        self.ph = rng.uniform(0.0, 1.0, 44).astype(np.float32)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        if self.mode == "whirl":
            # Vũ Điệu Lưỡi Hái 360 blazing crimson-gold cleave ring (lower-center clear of Mina's face!)
            cx, cy = int(self.w * 0.50), int(self.h * 0.56)
            for k in range(3):
                cyc = (t * 2.4 + k * 0.333) % 1.0
                al = math.sin(math.pi * cyc) * 0.94
                rx, ry = int(self.w * (0.24 + 0.24 * cyc)), int(self.h * (0.065 + 0.055 * cyc))
                ang0 = int((t * 320.0 + k * 120.0) % 360)
                col = (90 * al, 64 * al, 255 * al) if k % 2 == 0 else (112 * al, 205 * al, 255 * al)
                cv2.ellipse(glow, (cx, cy), (rx, ry), -10, ang0, ang0 + 210, col, 15, cv2.LINE_AA)
                cv2.ellipse(core, (cx, cy), (rx, ry), -10, ang0, ang0 + 210, (232 * al, 238 * al, 255 * al), 4, cv2.LINE_AA)
        elif self.mode == "hook":
            # Lưỡi Hái Tử Thần phantom spectral crimson-violet hook trails pulling enemies right-to-left!
            for k in range(3):
                cyc = (t * 2.5 + k * 0.333) % 1.0
                al = math.sin(math.pi * cyc) * 0.94
                p0 = (int(self.w * 0.88), int(self.h * (0.50 + 0.06 * k)))
                p1 = (int(self.w * 0.24), int(self.h * (0.54 + 0.04 * k)))
                bx = int(p0[0] + (p1[0] - p0[0]) * cyc)
                by = int(p0[1] + (p1[1] - p0[1]) * cyc)
                col = (94 * al, 60 * al, 255 * al) if k % 2 == 0 else (220 * al, 74 * al, 205 * al)
                cv2.line(glow, p0, (bx, by), col, 15, cv2.LINE_AA)
                cv2.line(core, p0, (bx, by), (235 * al, 232 * al, 255 * al), 4, cv2.LINE_AA)
        elif self.mode == "reap":
            # Ma Lực Bóng Tối + 10-stack Lưỡi Hái Phục Hận colossal golden-crimson concentric whirlwind blast!
            cx, cy = int(self.w * 0.50), int(self.h * 0.62)
            for k in range(4):
                cyc = (t * 2.5 + k * 0.25) % 1.0
                al = math.sin(math.pi * cyc) * 0.96
                rx, ry = int(self.w * (0.16 + 0.36 * cyc)), int(self.h * (0.07 + 0.14 * cyc))
                col_g = (88 * al, 60 * al, 255 * al) if k % 2 == 0 else (112 * al, 208 * al, 255 * al)
                cv2.ellipse(glow, (cx, cy), (rx, ry), 0, 0, 360, col_g, 16, cv2.LINE_AA)
                cv2.ellipse(core, (cx, cy), (rx, ry), 0, 0, 360, (236 * al, 240 * al, 255 * al), 4, cv2.LINE_AA)
        elif self.mode == "aftermath":
            cx, cy = int(self.w * 0.50), int(self.h * 0.66)
            pu = 0.42 + 0.22 * math.sin(t * 2.6)
            cv2.ellipse(glow, (cx, cy), (int(self.w * 0.20), int(self.h * 0.055)), 0, 0, 360, (125 * pu, 86 * pu, 225 * pu), -1, cv2.LINE_AA)
        for i in range(28):
            cyc = (t * 1.48 + self.ph[i]) % 1.0
            px = int((self.w * ((i * 0.173) % 1.0) + math.sin(t * 3.0 + i) * 26.0) % self.w)
            py = int(self.h * (0.94 - 0.82 * cyc))
            al = math.sin(math.pi * cyc) * 0.86
            col = (94 * al, 62 * al, 255 * al) if (i % 3 != 0) else (115 * al, 202 * al, 255 * al)
            cv2.circle(glow, (px, py), 8, col, -1, cv2.LINE_AA)
            cv2.circle(core, (px, py), 2, (235 * al, 236 * al, 255 * al), -1, cv2.LINE_AA)
        return np.clip(bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 10.0) * 0.72 + cv2.GaussianBlur(core, (0, 0), 1.5) * 0.90, 0, 255).astype(np.uint8)


class ZipBloatVortexField:
    """Béo Đô Đô dimensional golden-cyan bloat aura & swirling pocket-space rings for Zip (`s07a`)."""
    def __init__(self, w: int, h: int, count: int = 52, seed: int = 3908):
        self.w, self.h, self.count = w, h, count
        rng = np.random.default_rng(seed)
        self.xs = rng.uniform(0.06 * w, 0.94 * w, count).astype(np.float32)
        self.ys = rng.uniform(0.08 * h, 0.94 * h, count).astype(np.float32)
        self.ph = rng.uniform(0.0, 1.0, count).astype(np.float32)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        ax, ay = int(self.w * 0.50), int(self.h * 0.58)
        for k in range(3):
            cyc = (t * 1.70 + k * 0.333) % 1.0
            al = math.sin(math.pi * cyc) * 0.95
            rx, ry = int(self.w * (0.18 + 0.30 * cyc)), int(self.h * (0.07 + 0.11 * cyc))
            ang0 = int((t * 240.0 + k * 120.0) % 360)
            col_g = (255 * al, 220 * al, 74 * al) if k % 2 == 0 else (92 * al, 212 * al, 255 * al)
            cv2.ellipse(glow, (ax, ay), (rx, ry), 0, ang0, ang0 + 240, col_g, 14, cv2.LINE_AA)
            cv2.ellipse(core, (ax, ay), (rx, ry), 0, ang0, ang0 + 240, (242 * al, 248 * al, 255 * al), 3, cv2.LINE_AA)
        for i in range(self.count):
            cyc = (t * 1.60 + self.ph[i]) % 1.0
            px = int(self.xs[i] + math.sin(t * 3.8 + i) * 26.0)
            py = int((self.ys[i] - cyc * self.h * 0.36) % self.h)
            al = math.sin(math.pi * cyc) * 0.88
            col = (255 * al, 218 * al, 84 * al) if (i % 3 != 0) else (105 * al, 215 * al, 255 * al)
            cv2.circle(glow, (px, py), 8, col, -1, cv2.LINE_AA)
            cv2.circle(core, (px, py), 2, (240 * al, 248 * al, 255 * al), -1, cv2.LINE_AA)
        return np.clip(bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 10.0) * 0.72 + cv2.GaussianBlur(core, (0, 0), 1.5) * 0.90, 0, 255).astype(np.uint8)


class ZipChaosField:
    """Real-time 1080p Violet-Cyan-Gold combat VFX (`hex`, `gobble`, `roll`, `aftermath`) for Zip (`EP39`)."""
    def __init__(self, w: int, h: int, mode: str = "roll", seed: int = 3950):
        self.w, self.h, self.mode = w, h, mode
        rng = np.random.default_rng(seed)
        self.ph = rng.uniform(0.0, 1.0, 44).astype(np.float32)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        if self.mode == "hex":
            # Ác Hận jagged violet-cyan hex chain lightning linking targets across lower-mid courtyard!
            rng = np.random.default_rng(int(t * 16) + 3951)
            for k in range(3):
                p0 = (self.w * 0.28, self.h * (0.56 + 0.04 * k))
                p1 = (self.w * 0.86, self.h * (0.48 + 0.08 * k))
                pts = [p0]
                for s in range(1, 6):
                    u = s / 6.0
                    pts.append((p0[0] + (p1[0] - p0[0]) * u + float(rng.uniform(-22, 22)), p0[1] + (p1[1] - p0[1]) * u + float(rng.uniform(-26, 26))))
                pts.append(p1)
                al = 0.65 + 0.35 * math.sin(t * 12.0 + k * 2.1)
                col = (255 * al, 128 * al, 225 * al) if k % 2 == 0 else (255 * al, 224 * al, 88 * al)
                for a, b in zip(pts[:-1], pts[1:]):
                    cv2.line(glow, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), col, 13, cv2.LINE_AA)
                    cv2.line(core, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), (245 * al, 240 * al, 255 * al), 3, cv2.LINE_AA)
        elif self.mode == "gobble":
            # Khí Thôn cyan-blue pocket-dimension suction rings funneling right-to-left into Zip's mouth!
            cx, cy = int(self.w * 0.36), int(self.h * 0.56)
            for k in range(4):
                cyc = 1.0 - ((t * 2.4 + k * 0.25) % 1.0)
                al = math.sin(math.pi * cyc) * 0.94
                rx, ry = int(self.w * (0.08 + 0.36 * cyc)), int(self.h * (0.05 + 0.14 * cyc))
                ang0 = int((t * 260.0 + k * 90.0) % 360)
                col = (255 * al, 225 * al, 78 * al) if k % 2 == 0 else (245 * al, 140 * al, 230 * al)
                cv2.ellipse(glow, (cx, cy), (rx, ry), -12, ang0, ang0 + 210, col, 14, cv2.LINE_AA)
                cv2.ellipse(core, (cx, cy), (rx, ry), -12, ang0, ang0 + 210, (242 * al, 250 * al, 255 * al), 3, cv2.LINE_AA)
        elif self.mode == "roll":
            # Lăn Long Lóc explosive golden-cyan concentric shockwave rings + high-velocity wall-bounce trail!
            cx, cy = int(self.w * 0.50), int(self.h * 0.54)
            for k in range(4):
                cyc = (t * 2.7 + k * 0.25) % 1.0
                al = math.sin(math.pi * cyc) * 0.96
                rx, ry = int(self.w * (0.14 + 0.38 * cyc)), int(self.h * (0.08 + 0.18 * cyc))
                col = (255 * al, 224 * al, 84 * al) if k % 2 == 0 else (96 * al, 212 * al, 255 * al)
                cv2.ellipse(glow, (cx, cy), (rx, ry), 0, 0, 360, col, 16, cv2.LINE_AA)
                cv2.ellipse(core, (cx, cy), (rx, ry), 0, 0, 360, (244 * al, 250 * al, 255 * al), 4, cv2.LINE_AA)
        elif self.mode == "aftermath":
            cx, cy = int(self.w * 0.50), int(self.h * 0.66)
            pu = 0.40 + 0.22 * math.sin(t * 2.6)
            cv2.ellipse(glow, (cx, cy), (int(self.w * 0.22), int(self.h * 0.055)), 0, 0, 360, (225 * pu, 195 * pu, 96 * pu), -1, cv2.LINE_AA)
        for i in range(28):
            cyc = (t * 1.55 + self.ph[i]) % 1.0
            px = int((self.w * ((i * 0.173) % 1.0) + math.sin(t * 3.2 + i) * 26.0) % self.w)
            py = int(self.h * (0.94 - 0.82 * cyc))
            al = math.sin(math.pi * cyc) * 0.86
            col = (255 * al, 222 * al, 88 * al) if (i % 3 != 0) else (106 * al, 214 * al, 255 * al)
            cv2.circle(glow, (px, py), 8, col, -1, cv2.LINE_AA)
            cv2.circle(core, (px, py), 2, (242 * al, 248 * al, 255 * al), -1, cv2.LINE_AA)
        return np.clip(bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 10.0) * 0.72 + cv2.GaussianBlur(core, (0, 0), 1.5) * 0.90, 0, 255).astype(np.uint8)


class SoulDevourerField:
    """Nuốt Chửng hollow belly emerald-violet soul furnace vortex & shield aura for Grakk (`s07a`)."""
    def __init__(self, w: int, h: int, count: int = 54, seed: int = 4008):
        self.w, self.h, self.count = w, h, count
        rng = np.random.default_rng(seed)
        self.xs = rng.uniform(0.06 * w, 0.94 * w, count).astype(np.float32)
        self.ys = rng.uniform(0.08 * h, 0.94 * h, count).astype(np.float32)
        self.ph = rng.uniform(0.0, 1.0, count).astype(np.float32)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        ax, ay = int(self.w * 0.50), int(self.h * 0.54)
        for k in range(4):
            cyc = 1.0 - ((t * 1.75 + k * 0.25) % 1.0)
            al = math.sin(math.pi * cyc) * 0.95
            rx, ry = int(self.w * (0.10 + 0.38 * cyc)), int(self.h * (0.06 + 0.16 * cyc))
            ang0 = int((t * 230.0 + k * 90.0) % 360)
            col_g = (145 * al, 255 * al, 118 * al) if k % 2 == 0 else (238 * al, 96 * al, 186 * al)
            cv2.ellipse(glow, (ax, ay), (rx, ry), 0, ang0, ang0 + 230, col_g, 14, cv2.LINE_AA)
            cv2.ellipse(core, (ax, ay), (rx, ry), 0, ang0, ang0 + 230, (232 * al, 255 * al, 236 * al), 3, cv2.LINE_AA)
        for i in range(self.count):
            cyc = (t * 1.55 + self.ph[i]) % 1.0
            px = int(self.xs[i] + (ax - self.xs[i]) * (cyc ** 1.3))
            py = int(self.ys[i] + (ay - self.ys[i]) * (cyc ** 1.3))
            al = math.sin(math.pi * cyc) * 0.88
            col = (142 * al, 255 * al, 122 * al) if (i % 3 != 0) else (232 * al, 108 * al, 198 * al)
            cv2.circle(glow, (px, py), 8, col, -1, cv2.LINE_AA)
            cv2.circle(core, (px, py), 2, (236 * al, 255 * al, 240 * al), -1, cv2.LINE_AA)
        return np.clip(bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 10.0) * 0.72 + cv2.GaussianBlur(core, (0, 0), 1.5) * 0.90, 0, 255).astype(np.uint8)


class GluttonChainField:
    """Real-time 1080p Emerald-Violet soul-chain & devour combat VFX (`quake`, `hook`, `devour`, `aftermath`) for Grakk (`EP40`)."""
    def __init__(self, w: int, h: int, mode: str = "devour", seed: int = 4050):
        self.w, self.h, self.mode = w, h, mode
        rng = np.random.default_rng(seed)
        self.ph = rng.uniform(0.0, 1.0, 44).astype(np.float32)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        if self.mode == "quake":
            cx, cy = int(self.w * 0.50), int(self.h * 0.70)
            for k in range(3):
                cyc = (t * 2.4 + k * 0.333) % 1.0
                al = math.sin(math.pi * cyc) * 0.94
                rx, ry = int(self.w * (0.18 + 0.34 * cyc)), int(self.h * (0.045 + 0.075 * cyc))
                col = (138 * al, 255 * al, 116 * al) if k % 2 == 0 else (235 * al, 92 * al, 188 * al)
                cv2.ellipse(glow, (cx, cy), (rx, ry), 0, 0, 360, col, 15, cv2.LINE_AA)
                cv2.ellipse(core, (cx, cy), (rx, ry), 0, 0, 360, (232 * al, 255 * al, 238 * al), 4, cv2.LINE_AA)
        elif self.mode == "hook":
            for k in range(3):
                cyc = (t * 2.5 + k * 0.333) % 1.0
                al = math.sin(math.pi * cyc) * 0.94
                p0 = (int(self.w * 0.86), int(self.h * (0.48 + 0.05 * k)))
                p1 = (int(self.w * 0.22), int(self.h * (0.54 + 0.04 * k)))
                bx = int(p0[0] + (p1[0] - p0[0]) * cyc)
                by = int(p0[1] + (p1[1] - p0[1]) * cyc)
                col = (142 * al, 255 * al, 120 * al) if k % 2 == 0 else (235 * al, 102 * al, 194 * al)
                cv2.line(glow, p0, (bx, by), col, 14, cv2.LINE_AA)
                cv2.line(core, p0, (bx, by), (235 * al, 255 * al, 240 * al), 3, cv2.LINE_AA)
        elif self.mode == "devour":
            cx, cy = int(self.w * 0.50), int(self.h * 0.56)
            for k in range(4):
                cyc = 1.0 - ((t * 2.6 + k * 0.25) % 1.0)
                al = math.sin(math.pi * cyc) * 0.96
                rx, ry = int(self.w * (0.12 + 0.38 * cyc)), int(self.h * (0.07 + 0.17 * cyc))
                col = (138 * al, 255 * al, 118 * al) if k % 2 == 0 else (238 * al, 96 * al, 192 * al)
                cv2.ellipse(glow, (cx, cy), (rx, ry), 0, 0, 360, col, 16, cv2.LINE_AA)
                cv2.ellipse(core, (cx, cy), (rx, ry), 0, 0, 360, (236 * al, 255 * al, 240 * al), 4, cv2.LINE_AA)
        elif self.mode == "aftermath":
            cx, cy = int(self.w * 0.50), int(self.h * 0.66)
            pu = 0.42 + 0.22 * math.sin(t * 2.6)
            cv2.ellipse(glow, (cx, cy), (int(self.w * 0.22), int(self.h * 0.055)), 0, 0, 360, (124 * pu, 232 * pu, 134 * pu), -1, cv2.LINE_AA)
        for i in range(28):
            cyc = (t * 1.50 + self.ph[i]) % 1.0
            px = int((self.w * ((i * 0.173) % 1.0) + math.sin(t * 3.0 + i) * 24.0) % self.w)
            py = int(self.h * (0.94 - 0.82 * cyc))
            al = math.sin(math.pi * cyc) * 0.86
            col = (142 * al, 255 * al, 120 * al) if (i % 3 != 0) else (232 * al, 108 * al, 196 * al)
            cv2.circle(glow, (px, py), 8, col, -1, cv2.LINE_AA)
            cv2.circle(core, (px, py), 2, (236 * al, 255 * al, 240 * al), -1, cv2.LINE_AA)
        return np.clip(bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 10.0) * 0.72 + cv2.GaussianBlur(core, (0, 0), 1.5) * 0.90, 0, 255).astype(np.uint8)


class ThunderSolarChronoField:
    """16:9 Left-Flank Triad Synergy VFX for S2B_MOVIE (s21): Alice Chrono Dome + Tulen Lightning Lances + Yorn Solar Arrows."""
    def __init__(self, w: int, h: int, count: int = 38, seed: int = 3321):
        self.w, self.h, self.count = w, h, count
        rng = np.random.default_rng(seed)
        self.ph = rng.uniform(0.0, 1.0, count).astype(np.float32)

    def _bolt(self, glow: np.ndarray, core: np.ndarray, p0: tuple[float, float], p1: tuple[float, float], segs: int, jit: float, col: tuple[float, float, float], rng):
        pts = [p0]
        for s in range(1, segs):
            u = s / segs
            pts.append((p0[0] + (p1[0] - p0[0]) * u + float(rng.uniform(-jit, jit)), p0[1] + (p1[1] - p0[1]) * u + float(rng.uniform(-jit * 0.6, jit * 0.6))))
        pts.append(p1)
        for a, b in zip(pts[:-1], pts[1:]):
            cv2.line(glow, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), col, 10, cv2.LINE_AA)
            cv2.line(core, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), (255, 248, 220), 2, cv2.LINE_AA)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        ax, ay = int(self.w * 0.28), int(self.h * 0.58)
        for k in range(2):
            cyc = (t * 0.95 + k * 0.5) % 1.0
            rx, ry = int(self.w * (0.14 + 0.16 * cyc)), int(self.h * (0.18 + 0.18 * cyc))
            al = math.sin(math.pi * cyc) * 0.85
            rot = int((t * 85 + k * 90) % 360)
            cv2.ellipse(glow, (ax, ay), (rx, ry), 0, rot, rot + 250, (215 * al, 235 * al, 105 * al), 9, cv2.LINE_AA)
            cv2.ellipse(core, (ax, ay), (rx, ry), 0, rot, rot + 250, (245 * al, 252 * al, 210 * al), 2, cv2.LINE_AA)
        rng = np.random.default_rng(int(t * 14) + 3321)
        for bi in range(3):
            al = 0.60 + 0.40 * math.sin(t * 10.5 + bi * 2.0)
            self._bolt(glow, core, (self.w * (0.22 + 0.10 * bi), self.h * (0.24 + 0.12 * bi)), (self.w * (0.78 + 0.06 * bi), self.h * (0.42 + 0.10 * bi)), 7, 26.0, (255 * al, 215 * al, 95 * al), rng)
        for k in range(10):
            cyc = (t * 1.9 + self.ph[k]) % 1.0
            al = math.sin(math.pi * cyc) * 0.92
            x0, y0 = int(self.w * (0.18 + 0.62 * cyc)), int(self.h * (0.22 + 0.06 * (k % 5) + 0.28 * cyc))
            cv2.line(glow, (x0, y0), (x0 + 135, y0 + 36), (75 * al, 215 * al, 255 * al), 9, cv2.LINE_AA)
            cv2.line(core, (x0, y0), (x0 + 135, y0 + 36), (225 * al, 248 * al, 255 * al), 2, cv2.LINE_AA)
        return np.clip(bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 9.0) * 0.72 + cv2.GaussianBlur(core, (0, 0), 1.5) * 0.90, 0, 255).astype(np.uint8)


class HolyWarSanctuaryClimaxField:
    """16:9 Grand Climax VFX for S2B_MOVIE (s23): Ignis's Reborn White Holy Flame Array converging with all 6 Sanctuary Guardians!"""
    def __init__(self, w: int, h: int, count: int = 48, seed: int = 3323):
        self.w, self.h, self.count = w, h, count
        rng = np.random.default_rng(seed)
        self.xs = rng.uniform(0.04 * w, 0.96 * w, count).astype(np.float32)
        self.ys = rng.uniform(0.08 * h, 0.92 * h, count).astype(np.float32)
        self.ph = rng.uniform(0.0, 1.0, count).astype(np.float32)
        self.len_s = rng.uniform(110.0, 260.0, count).astype(np.float32)
        self.thick = rng.uniform(2.5, 5.2, count).astype(np.float32)

    def _draw_hex(self, img: np.ndarray, cx: int, cy: int, rx: float, ry: float, rot: float, col: tuple, thick: int):
        pts1, pts2 = [], []
        for k in range(3):
            a1 = rot + k * (2.0 * math.pi / 3.0)
            a2 = a1 + math.pi / 3.0
            pts1.append([int(cx + rx * math.cos(a1)), int(cy + ry * math.sin(a1))])
            pts2.append([int(cx + rx * math.cos(a2)), int(cy + ry * math.sin(a2))])
        cv2.polylines(img, [np.array(pts1, np.int32)], True, col, thick, cv2.LINE_AA)
        cv2.polylines(img, [np.array(pts2, np.int32)], True, col, thick, cv2.LINE_AA)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        cx, cy = int(self.w * 0.50), int(self.h * 0.52)
        for k in range(3):
            cyc = (t * 0.95 + k * 0.333) % 1.0
            rx, ry = int(self.w * (0.18 + 0.34 * cyc)), int(self.h * (0.20 + 0.34 * cyc))
            al = math.sin(math.pi * cyc) * 0.95
            rot = t * (0.75 if k % 2 == 0 else -0.60) + k * 0.8
            cv2.ellipse(glow, (cx, cy), (rx, ry), 0, 0, 360, (242 * al, 248 * al, 255 * al), 12, cv2.LINE_AA)
            cv2.ellipse(core, (cx, cy), (rx, ry), 0, 0, 360, (255 * al, 255 * al, 255 * al), 3, cv2.LINE_AA)
            self._draw_hex(glow, cx, cy, rx * 0.86, ry * 0.86, rot, (225 * al, 242 * al, 255 * al), 7)
            self._draw_hex(core, cx, cy, rx * 0.86, ry * 0.86, rot, (255 * al, 255 * al, 255 * al), 2)
        pillars = [
            (0.14, (255, 215, 110)), (0.27, (95, 224, 255)), (0.39, (220, 245, 140)),
            (0.61, (225, 252, 215)), (0.73, (135, 232, 255)), (0.86, (125, 212, 255)),
        ]
        for bi, (bx_f, col_g) in enumerate(pillars):
            bcyc = (t * 1.25 + bi * 0.17) % 1.0
            bal = (0.55 + 0.45 * math.sin(math.pi * bcyc)) * 0.86
            x0, y0 = int(self.w * bx_f), int(self.h * 0.92)
            x1, y1 = int(cx + (bx_f - 0.50) * self.w * 0.45), int(self.h * 0.04)
            cv2.line(glow, (x0, y0), (x1, y1), tuple(c * bal for c in col_g), 18, cv2.LINE_AA)
            cv2.line(core, (x0, y0), (x1, y1), (248 * bal, 252 * bal, 255 * bal), 3, cv2.LINE_AA)
        for b in range(10):
            ang = t * 2.1 + b * (2.0 * math.pi / 10.0)
            bx, by = int(cx + math.cos(ang) * self.w * 0.30), int(cy + math.sin(ang) * self.h * 0.24)
            cv2.circle(glow, (bx, by), 15, (145, 228, 255), -1, cv2.LINE_AA)
            cv2.circle(core, (bx, by), 5, (255, 255, 255), -1, cv2.LINE_AA)
        for i in range(self.count):
            cyc = (t * 1.40 + self.ph[i]) % 1.0
            x0, y0 = int(self.xs[i] + math.sin(t * 2.8 + i) * 24.0), int((self.ys[i] - cyc * self.h * 0.40) % self.h)
            x1, y1 = int(x0 + math.cos(t * 2.2 + i) * 28.0), int(y0 - self.len_s[i] * 0.46)
            al = math.sin(math.pi * cyc)
            th = max(2, int(self.thick[i] * al))
            cv2.line(glow, (x0, y0), (x1, y1), (236 * al, 246 * al, 255 * al), th * 2 + 2, cv2.LINE_AA)
            cv2.line(core, (x0, y0), (x1, y1), (255 * al, 255 * al, 255 * al), max(1, th - 1), cv2.LINE_AA)
        return np.clip(bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 10.0) * 0.76 + cv2.GaussianBlur(core, (0, 0), 1.5) * 0.92, 0, 255).astype(np.uint8)


class NorthernPassClashField:
    """16:9 Flank Clash VFX for S2C_MOVIE (s19): Ormarr's Bloody Axe amber shockwaves holding off Taara molten steel, Omen crimson chains & Zephys violet-blue spears."""
    def __init__(self, w: int, h: int, count: int = 40, seed: int = 3619):
        self.w, self.h, self.count = w, h, count
        rng = np.random.default_rng(seed)
        self.xs = rng.uniform(0.05 * w, 0.95 * w, count).astype(np.float32)
        self.ys = rng.uniform(0.08 * h, 0.92 * h, count).astype(np.float32)
        self.ph = rng.uniform(0.0, 1.0, count).astype(np.float32)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        # Left: Ormarr Bloody Axe golden-amber shockwave rings
        ox, oy = int(self.w * 0.34), int(self.h * 0.56)
        for k in range(2):
            cyc = (t * 1.15 + k * 0.5) % 1.0
            rx, ry = int(self.w * (0.10 + 0.22 * cyc)), int(self.h * (0.14 + 0.24 * cyc))
            al = math.sin(math.pi * cyc) * 0.92
            cv2.ellipse(glow, (ox, oy), (rx, ry), 0, -70, 70, (68 * al, 188 * al, 255 * al), 12, cv2.LINE_AA)
            cv2.ellipse(core, (ox, oy), (rx, ry), 0, -70, 70, (220 * al, 244 * al, 255 * al), 3, cv2.LINE_AA)
        # Right: Taara molten arcs, Omen crimson chains & Zephys blue-violet spear streaks surging left
        for k in range(3):
            cyc = (t * 1.45 + k * 0.33) % 1.0
            al = math.sin(math.pi * cyc) * 0.88
            x0, y0 = int(self.w * (0.86 - 0.36 * cyc)), int(self.h * (0.28 + 0.20 * k))
            x1, y1 = int(x0 - 190), int(y0 + (32 if k % 2 == 0 else -28))
            col = (58 * al, 84 * al, 255 * al) if k < 2 else (255 * al, 168 * al, 128 * al)
            cv2.line(glow, (x0, y0), (x1, y1), col, 11, cv2.LINE_AA)
            cv2.line(core, (x0, y0), (x1, y1), (242 * al, 232 * al, 255 * al), 2, cv2.LINE_AA)
        # Swirling snow sparks & battle embers across center collision
        for i in range(self.count):
            cyc = (t * 1.55 + self.ph[i]) % 1.0
            px = int((self.xs[i] - cyc * self.w * 0.16) % self.w)
            py = int((self.ys[i] + math.sin(t * 3.0 + i) * 28.0) % self.h)
            al = math.sin(math.pi * cyc) * 0.85
            col = (95 * al, 195 * al, 255 * al) if i % 2 == 0 else (235 * al, 240 * al, 255 * al)
            cv2.circle(glow, (px, py), 6, col, -1, cv2.LINE_AA)
            cv2.circle(core, (px, py), 2, (255 * al, 255 * al, 255 * al), -1, cv2.LINE_AA)
        return np.clip(bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 9.0) * 0.72 + cv2.GaussianBlur(core, (0, 0), 1.5) * 0.90, 0, 255).astype(np.uint8)


class AbyssalBorderTrapField:
    """16:9 Bridge Pincer Trap VFX for S2C_MOVIE (s20): Preyta+Natalya emerald necrotic storm from left colliding with Enzo's golden-crimson dawn execution chains from upper-right."""
    def __init__(self, w: int, h: int, count: int = 38, seed: int = 3620):
        self.w, self.h, self.count = w, h, count
        rng = np.random.default_rng(seed)
        self.ph = rng.uniform(0.0, 1.0, count).astype(np.float32)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        # Left: Preyta & Natalya surging emerald toxic streams
        for k in range(5):
            cyc = (t * 1.35 + k * 0.20) % 1.0
            al = math.sin(math.pi * cyc) * 0.90
            x0, y0 = int(self.w * (0.04 + 0.34 * cyc)), int(self.h * (0.28 + 0.11 * k))
            x1, y1 = int(x0 + 210), int(y0 + math.sin(t * 4.0 + k) * 34)
            cv2.line(glow, (x0, y0), (x1, y1), (86 * al, 255 * al, 118 * al), 13, cv2.LINE_AA)
            cv2.line(core, (x0, y0), (x1, y1), (218 * al, 255 * al, 224 * al), 3, cv2.LINE_AA)
        # Right: Enzo's razor-sharp golden-crimson execution chains sweeping diagonally downward toward center
        for k in range(4):
            cyc = (t * 1.45 + k * 0.25) % 1.0
            al = math.sin(math.pi * cyc) * 0.92
            p0 = (int(self.w * (0.94 - 0.08 * k)), int(self.h * (0.06 + 0.08 * k)))
            p1 = (int(self.w * (0.50 + 0.06 * math.sin(t * 3.5 + k))), int(self.h * (0.52 + 0.08 * k)))
            cv2.line(glow, p0, p1, (108 * al, 198 * al, 255 * al), 9, cv2.LINE_AA)
            cv2.line(core, p0, p1, (242 * al, 248 * al, 255 * al), 2, cv2.LINE_AA)
            # Chain glow nodes
            for s in range(1, 6):
                u = s / 6.0
                nx, ny = int(p0[0] + (p1[0] - p0[0]) * u), int(p0[1] + (p1[1] - p0[1]) * u)
                cv2.circle(glow, (nx, ny), 8, (88 * al, 162 * al, 255 * al), -1, cv2.LINE_AA)
        return np.clip(bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 9.5) * 0.74 + cv2.GaussianBlur(core, (0, 0), 1.5) * 0.90, 0, 255).astype(np.uint8)


class BorderBreakoutClimaxField:
    """16:9 Grand Climax VFX for S2C_MOVIE (s22): Raz's Norman crimson-gold Blazing Fist spiral shattering emerald plague & golden chains!"""
    def __init__(self, w: int, h: int, count: int = 48, seed: int = 3622):
        self.w, self.h, self.count = w, h, count
        rng = np.random.default_rng(seed)
        self.xs = rng.uniform(0.06 * w, 0.94 * w, count).astype(np.float32)
        self.ys = rng.uniform(0.08 * h, 0.92 * h, count).astype(np.float32)
        self.ph = rng.uniform(0.0, 1.0, count).astype(np.float32)
        self.ang = rng.uniform(0.0, 2.0 * math.pi, count).astype(np.float32)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        cx, cy = int(self.w * 0.50), int(self.h * 0.54)
        # Expanding crimson-gold Norman inferno pressure rings
        for k in range(3):
            cyc = (t * 1.20 + k * 0.333) % 1.0
            rx, ry = int(self.w * (0.14 + 0.36 * cyc)), int(self.h * (0.16 + 0.36 * cyc))
            al = math.sin(math.pi * cyc) * 0.96
            cv2.ellipse(glow, (cx, cy), (rx, ry), 0, 0, 360, (54 * al, 152 * al, 255 * al), 14, cv2.LINE_AA)
            cv2.ellipse(core, (cx, cy), (rx, ry), 0, 0, 360, (226 * al, 246 * al, 255 * al), 3, cv2.LINE_AA)
        # Radial blazing punch shockbeams shattering outer emerald & gold trap
        for b in range(12):
            a = t * 1.4 + b * (2.0 * math.pi / 12.0)
            r0 = self.w * 0.08
            r1 = self.w * (0.34 + 0.14 * math.sin(t * 4.5 + b))
            p0 = (int(cx + math.cos(a) * r0), int(cy + math.sin(a) * r0 * 0.65))
            p1 = (int(cx + math.cos(a) * r1), int(cy + math.sin(a) * r1 * 0.65))
            cv2.line(glow, p0, p1, (64, 168, 255), 10, cv2.LINE_AA)
            cv2.line(core, p0, p1, (238, 248, 255), 2, cv2.LINE_AA)
        # Blazing embers & shattered green/gold sparks flying outward
        for i in range(self.count):
            cyc = (t * 1.60 + self.ph[i]) % 1.0
            r = cyc * self.w * 0.48
            px = int(cx + math.cos(self.ang[i]) * r)
            py = int(cy + math.sin(self.ang[i]) * r * 0.62)
            al = math.sin(math.pi * cyc)
            col = (58 * al, 156 * al, 255 * al) if i % 3 != 0 else ((92 * al, 255 * al, 128 * al) if px < cx else (112 * al, 212 * al, 255 * al))
            cv2.circle(glow, (px, py), 7, col, -1, cv2.LINE_AA)
            cv2.circle(core, (px, py), 2, (255 * al, 252 * al, 240 * al), -1, cv2.LINE_AA)
        return np.clip(bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 10.0) * 0.76 + cv2.GaussianBlur(core, (0, 0), 1.5) * 0.92, 0, 255).astype(np.uint8)


class MarjaKriknakCryptField:
    """16:9 Left-Flank Synergy VFX for S2D_MOVIE (s16): Marja's violet-black Soul Swarm & Kriknak's emerald-violet Drone Drop strike!"""
    def __init__(self, w: int, h: int, count: int = 44, seed: int = 4116):
        self.w, self.h, self.count = w, h, count
        rng = np.random.default_rng(seed)
        self.xs = rng.uniform(0.05 * w, 0.95 * w, count).astype(np.float32)
        self.ys = rng.uniform(0.08 * h, 0.92 * h, count).astype(np.float32)
        self.ph = rng.uniform(0.0, 1.0, count).astype(np.float32)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        # Left violet shadow-insect wave from Marja + Right emerald-lime dive trails from Kriknak
        for k in range(3):
            cyc = (t * 1.45 + k * 0.333) % 1.0
            al = math.sin(math.pi * cyc) * 0.92
            ax, ay = int(self.w * 0.30), int(self.h * 0.56)
            cv2.ellipse(glow, (ax, ay), (int(self.w * (0.12 + 0.22 * cyc)), int(self.h * (0.14 + 0.20 * cyc))), 0, 0, 360, (224 * al, 84 * al, 196 * al), 11, cv2.LINE_AA)
            dx0, dy0 = int(self.w * (0.78 - 0.18 * cyc)), int(self.h * (0.14 + 0.52 * cyc))
            cv2.line(glow, (dx0 + 95, dy0 - 95), (dx0, dy0), (118 * al, 255 * al, 128 * al), 12, cv2.LINE_AA)
            cv2.line(core, (dx0 + 95, dy0 - 95), (dx0, dy0), (232 * al, 255 * al, 236 * al), 3, cv2.LINE_AA)
        for i in range(self.count):
            cyc = (t * 1.55 + self.ph[i]) % 1.0
            px = int((self.xs[i] + math.sin(t * 3.4 + i) * 32.0) % self.w)
            py = int((self.ys[i] - cyc * self.h * 0.30) % self.h)
            al = math.sin(math.pi * cyc) * 0.85
            col = (224 * al, 92 * al, 204 * al) if i % 2 == 0 else (118 * al, 255 * al, 134 * al)
            cv2.circle(glow, (px, py), 7, col, -1, cv2.LINE_AA)
            cv2.circle(core, (px, py), 2, (240 * al, 245 * al, 255 * al), -1, cv2.LINE_AA)
        return np.clip(bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 9.5) * 0.72 + cv2.GaussianBlur(core, (0, 0), 1.5) * 0.90, 0, 255).astype(np.uint8)


class MinaZipChaosField:
    """16:9 Right-Flank Synergy VFX for S2D_MOVIE (s18): Mina's crimson Dark Dominion taunt ring + Zip's blazing gold-cyan rolling cannonball arc!"""
    def __init__(self, w: int, h: int, count: int = 46, seed: int = 4118):
        self.w, self.h, self.count = w, h, count
        rng = np.random.default_rng(seed)
        self.xs = rng.uniform(0.05 * w, 0.95 * w, count).astype(np.float32)
        self.ys = rng.uniform(0.08 * h, 0.92 * h, count).astype(np.float32)
        self.ph = rng.uniform(0.0, 1.0, count).astype(np.float32)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        cx, cy = int(self.w * 0.42), int(self.h * 0.68)
        for k in range(3):
            cyc = (t * 1.65 + k * 0.333) % 1.0
            al = math.sin(math.pi * cyc) * 0.94
            cv2.ellipse(glow, (cx, cy), (int(self.w * (0.14 + 0.24 * cyc)), int(self.h * (0.06 + 0.08 * cyc))), 0, 0, 360, (94 * al, 62 * al, 255 * al), 12, cv2.LINE_AA)
            cv2.ellipse(core, (cx, cy), (int(self.w * (0.14 + 0.24 * cyc)), int(self.h * (0.06 + 0.08 * cyc))), 0, 0, 360, (232 * al, 232 * al, 255 * al), 3, cv2.LINE_AA)
            # Zip blazing cyan-gold rolling shock arc across mid-right!
            zx, zy = int(self.w * (0.76 - 0.14 * cyc)), int(self.h * 0.50)
            cv2.ellipse(glow, (zx, zy), (int(self.w * (0.08 + 0.16 * cyc)), int(self.h * (0.12 + 0.18 * cyc))), 0, 0, 360, (255 * al, 224 * al, 84 * al), 11, cv2.LINE_AA)
        for i in range(self.count):
            cyc = (t * 1.60 + self.ph[i]) % 1.0
            px = int((self.xs[i] + math.cos(t * 3.5 + i) * 28.0) % self.w)
            py = int((self.ys[i] - cyc * self.h * 0.34) % self.h)
            al = math.sin(math.pi * cyc) * 0.86
            col = (94 * al, 64 * al, 255 * al) if i % 2 == 0 else (255 * al, 222 * al, 88 * al)
            cv2.circle(glow, (px, py), 7, col, -1, cv2.LINE_AA)
            cv2.circle(core, (px, py), 2, (242 * al, 246 * al, 255 * al), -1, cv2.LINE_AA)
        return np.clip(bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 9.5) * 0.72 + cv2.GaussianBlur(core, (0, 0), 1.5) * 0.90, 0, 255).astype(np.uint8)


class AbyssDevourerClimaxField:
    """16:9 Grand Climax VFX for S2D_MOVIE (s19): Grakk's gaping hollow emerald-teal World Devourer singularity pulling all battle energy inward!"""
    def __init__(self, w: int, h: int, count: int = 56, seed: int = 4119):
        self.w, self.h, self.count = w, h, count
        rng = np.random.default_rng(seed)
        self.xs = rng.uniform(0.04 * w, 0.96 * w, count).astype(np.float32)
        self.ys = rng.uniform(0.06 * h, 0.94 * h, count).astype(np.float32)
        self.ph = rng.uniform(0.0, 1.0, count).astype(np.float32)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        cx, cy = int(self.w * 0.50), int(self.h * 0.52)
        for k in range(4):
            cyc = 1.0 - ((t * 1.70 + k * 0.25) % 1.0)
            al = math.sin(math.pi * cyc) * 0.96
            rx, ry = int(self.w * (0.08 + 0.38 * cyc)), int(self.h * (0.10 + 0.36 * cyc))
            ang0 = int((t * 210.0 + k * 90.0) % 360)
            col = (145 * al, 255 * al, 118 * al) if k % 2 == 0 else (238 * al, 224 * al, 96 * al)
            cv2.ellipse(glow, (cx, cy), (rx, ry), 0, ang0, ang0 + 235, col, 14, cv2.LINE_AA)
            cv2.ellipse(core, (cx, cy), (rx, ry), 0, ang0, ang0 + 235, (235 * al, 255 * al, 240 * al), 3, cv2.LINE_AA)
        for i in range(self.count):
            cyc = (t * 1.65 + self.ph[i]) % 1.0
            px = int(self.xs[i] + (cx - self.xs[i]) * (cyc ** 1.35))
            py = int(self.ys[i] + (cy - self.ys[i]) * (cyc ** 1.35))
            al = math.sin(math.pi * cyc) * 0.88
            col = (142 * al, 255 * al, 120 * al) if i % 3 != 0 else (232 * al, 116 * al, 198 * al)
            cv2.circle(glow, (px, py), 7, col, -1, cv2.LINE_AA)
            cv2.circle(core, (px, py), 2, (238 * al, 255 * al, 244 * al), -1, cv2.LINE_AA)
        return np.clip(bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 10.0) * 0.74 + cv2.GaussianBlur(core, (0, 0), 1.5) * 0.92, 0, 255).astype(np.uint8)


class ChaosArrowSummonField:
    """EP41 Tel'Annas (s07a) 1080p Ultimate Summon VFX: Golden Morning Star spiral + harnessed dark-indigo abyssal chaos rings converging on Hỗn Mang Tiễn!"""
    def __init__(self, w: int, h: int, count: int = 52, seed: int = 4107):
        self.w, self.h, self.count = w, h, count
        rng = np.random.default_rng(seed)
        self.ang = rng.uniform(0.0, 2.0 * math.pi, count).astype(np.float32)
        self.ph = rng.uniform(0.0, 1.0, count).astype(np.float32)
        self.rad = rng.uniform(0.18, 0.50, count).astype(np.float32)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        cx, cy = int(self.w * 0.50), int(self.h * 0.44)
        # Dual-helix converging Morning Star gold + mastered dark-indigo chaos rings
        for k in range(3):
            cyc = 1.0 - ((t * 1.45 + k * 0.333) % 1.0)
            al = math.sin(math.pi * cyc) * 0.94
            rx, ry = int(self.w * (0.10 + 0.36 * cyc)), int(self.h * (0.06 + 0.22 * cyc))
            a0 = int((t * 185.0 + k * 120.0) % 360)
            col = (128 * al, 232 * al, 255 * al) if k % 2 == 0 else (235 * al, 128 * al, 188 * al)
            cv2.ellipse(glow, (cx, cy), (rx, ry), 0, a0, a0 + 230, col, 12, cv2.LINE_AA)
            cv2.ellipse(core, (cx, cy), (rx, ry), 0, a0, a0 + 230, (236 * al, 250 * al, 255 * al), 3, cv2.LINE_AA)
        # Starlight rays & converging energy motes
        for i in range(self.count):
            cyc = (t * 1.55 + self.ph[i]) % 1.0
            r = (1.0 - cyc ** 1.25) * self.w * self.rad[i]
            a = self.ang[i] + t * 1.6
            px = int(cx + math.cos(a) * r)
            py = int(cy + math.sin(a) * r * 0.72)
            al = math.sin(math.pi * cyc) * 0.90
            col = (118 * al, 224 * al, 255 * al) if i % 3 != 0 else (142 * al, 246 * al, 174 * al)
            cv2.circle(glow, (px, py), 7, col, -1, cv2.LINE_AA)
            cv2.circle(core, (px, py), 2, (244 * al, 252 * al, 255 * al), -1, cv2.LINE_AA)
        return np.clip(bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 9.5) * 0.72 + cv2.GaussianBlur(core, (0, 0), 1.5) * 0.90, 0, 255).astype(np.uint8)


class MorningStarArrowField:
    """EP41 Tel'Annas combat & aftermath VFX: golden starlight streaks (eagle), dark-star piercing trails (penetrate), chaos blast (impact), dawn motes (aftermath)."""
    def __init__(self, w: int, h: int, mode: str = "eagle", seed: int = 4150):
        self.w, self.h, self.mode = w, h, mode
        rng = np.random.default_rng(seed)
        self.n = 36
        self.xs = rng.uniform(0.06 * w, 0.94 * w, self.n).astype(np.float32)
        self.ys = rng.uniform(0.08 * h, 0.92 * h, self.n).astype(np.float32)
        self.ph = rng.uniform(0.0, 1.0, self.n).astype(np.float32)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        if self.mode in ("eagle", "penetrate"):
            for k in range(3):
                cyc = (t * 1.9 + k * 0.33) % 1.0
                al = math.sin(math.pi * cyc) * 0.88
                x0, y0 = int(self.w * (0.16 + 0.14 * k)), int(self.h * (0.18 + 0.08 * k))
                x1 = int(x0 + self.w * 0.62 * cyc)
                y1 = int(y0 + self.h * 0.44 * cyc)
                col = (128 * al, 232 * al, 255 * al) if (self.mode == "eagle" or k == 1) else (232 * al, 128 * al, 198 * al)
                cv2.line(glow, (x0, y0), (x1, y1), col, 9, cv2.LINE_AA)
                cv2.line(core, (x0, y0), (x1, y1), (240 * al, 252 * al, 255 * al), 2, cv2.LINE_AA)
        elif self.mode == "impact":
            cx, cy = int(self.w * 0.52), int(self.h * 0.54)
            for k in range(3):
                cyc = (t * 1.7 + k * 0.33) % 1.0
                al = math.sin(math.pi * cyc) * 0.94
                rx, ry = int(self.w * (0.10 + 0.42 * cyc)), int(self.h * (0.08 + 0.28 * cyc))
                col = (132 * al, 236 * al, 255 * al) if k % 2 == 0 else (152 * al, 248 * al, 178 * al)
                cv2.ellipse(glow, (cx, cy), (rx, ry), 0, 0, 360, col, 13, cv2.LINE_AA)
                cv2.ellipse(core, (cx, cy), (rx, ry), 0, 0, 360, (245 * al, 255 * al, 255 * al), 3, cv2.LINE_AA)
        for i in range(self.n):
            cyc = (t * 1.15 + self.ph[i]) % 1.0
            al = math.sin(math.pi * cyc) * 0.80
            px = int((self.xs[i] + 38.0 * math.sin(t * 1.4 + i)) % self.w)
            py = int((self.ys[i] - 95.0 * cyc) % self.h)
            col = (132 * al, 234 * al, 255 * al) if i % 2 == 0 else (158 * al, 248 * al, 186 * al)
            cv2.circle(glow, (px, py), 6, col, -1, cv2.LINE_AA)
            cv2.circle(core, (px, py), 2, (248 * al, 255 * al, 250 * al), -1, cv2.LINE_AA)
        return np.clip(bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 8.5) * 0.68 + cv2.GaussianBlur(core, (0, 0), 1.5) * 0.88, 0, 255).astype(np.uint8)



class CocoonBreakSummonField:
    """EP44 Eland'orr (s07a) 1080p Ultimate Summon VFX: Radiant cyan-sapphire & platinum Spirit Butterfly wings expanding behind Eland'orr + spiraling luminous butterfly motes for Phá Kén!"""
    def __init__(self, w: int, h: int, count: int = 58, seed: int = 4407):
        self.w, self.h, self.count = w, h, count
        rng = np.random.default_rng(seed)
        self.ang = rng.uniform(0.0, 2.0 * math.pi, count).astype(np.float32)
        self.ph = rng.uniform(0.0, 1.0, count).astype(np.float32)
        self.rad = rng.uniform(0.14, 0.48, count).astype(np.float32)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        cx, cy = int(self.w * 0.50), int(self.h * 0.44)
        # Expanding symmetrical butterfly wing-aura pulses
        for k in range(3):
            cyc = (t * 1.35 + k * 0.333) % 1.0
            al = math.sin(math.pi * cyc) * 0.92
            wx = int(self.w * (0.14 + 0.30 * cyc))
            wy = int(self.h * (0.08 + 0.16 * cyc))
            col = (255 * al, 232 * al, 138 * al) if k % 2 == 0 else (238 * al, 255 * al, 185 * al)
            cv2.ellipse(glow, (cx - int(wx * 0.58), cy - int(wy * 0.15)), (wx, wy), -24, 0, 360, col, 10, cv2.LINE_AA)
            cv2.ellipse(glow, (cx + int(wx * 0.58), cy - int(wy * 0.15)), (wx, wy), 24, 0, 360, col, 10, cv2.LINE_AA)
            cv2.ellipse(core, (cx - int(wx * 0.58), cy - int(wy * 0.15)), (wx, wy), -24, 0, 360, (255 * al, 252 * al, 235 * al), 2, cv2.LINE_AA)
            cv2.ellipse(core, (cx + int(wx * 0.58), cy - int(wy * 0.15)), (wx, wy), 24, 0, 360, (255 * al, 252 * al, 235 * al), 2, cv2.LINE_AA)
        # Fluttering luminous spirit butterflies spiraling upward
        for i in range(self.count):
            cyc = (t * 1.15 + self.ph[i]) % 1.0
            al = math.sin(math.pi * cyc) * 0.90
            r = self.w * (0.06 + self.rad[i] * (0.4 + 0.7 * cyc))
            a = self.ang[i] + t * 1.9
            px = int(cx + math.cos(a) * r)
            py = int(cy + math.sin(a) * r * 0.80 - cyc * self.h * 0.18)
            flap = int(8 + 6 * abs(math.sin(t * 14.0 + i)))
            col = (255 * al, 238 * al, 148 * al) if i % 3 != 0 else (188 * al, 255 * al, 232 * al)
            cv2.line(glow, (px - flap, py - 4), (px, py + 2), col, 4, cv2.LINE_AA)
            cv2.line(glow, (px + flap, py - 4), (px, py + 2), col, 4, cv2.LINE_AA)
            cv2.circle(core, (px, py), 2, (255 * al, 255 * al, 245 * al), -1, cv2.LINE_AA)
        return np.clip(bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 9.0) * 0.72 + cv2.GaussianBlur(core, (0, 0), 1.5) * 0.90, 0, 255).astype(np.uint8)


class SpiritButterflyField:
    """EP44 Eland'orr combat & aftermath VFX: ranged Tinh Linh Ấn spirit volley (volley), Phi Điệp butterfly dash (butterfly), Điệp Vũ orbiting ring (dance), Phá Kén swarm wave (impact), starry night butterflies (aftermath)."""
    def __init__(self, w: int, h: int, mode: str = "volley", seed: int = 4450):
        self.w, self.h, self.mode = w, h, mode
        rng = np.random.default_rng(seed)
        self.n = 44
        self.xs = rng.uniform(0.05 * w, 0.95 * w, self.n).astype(np.float32)
        self.ys = rng.uniform(0.06 * h, 0.94 * h, self.n).astype(np.float32)
        self.ph = rng.uniform(0.0, 1.0, self.n).astype(np.float32)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        if self.mode == "volley":
            # Tinh Linh Ấn ranged cyan-emerald spirit bolts streaking across camp
            for k in range(3):
                cyc = (t * 1.9 + k * 0.333) % 1.0
                al = math.sin(math.pi * cyc) * 0.90
                x0, y0 = int(self.w * (0.18 + 0.08 * k)), int(self.h * (0.28 + 0.06 * k))
                x1, y1 = int(x0 + self.w * 0.60 * cyc), int(y0 + self.h * 0.34 * cyc)
                cv2.line(glow, (x0, y0), (x1, y1), (255 * al, 238 * al, 142 * al), 9, cv2.LINE_AA)
                cv2.line(core, (x0, y0), (x1, y1), (255 * al, 255 * al, 240 * al), 2, cv2.LINE_AA)
        elif self.mode == "butterfly":
            # Phi Điệp luminous butterfly swap trail arcs
            for k in range(3):
                cyc = (t * 1.75 + k * 0.333) % 1.0
                al = math.sin(math.pi * cyc) * 0.88
                cx = int(self.w * (0.26 + 0.48 * cyc))
                cy = int(self.h * (0.46 + 0.08 * math.sin(math.pi * cyc * 2.0 + k)))
                cv2.ellipse(glow, (cx, cy), (int(self.w * 0.22), int(self.h * 0.05)), -14 + k * 12, 0, 210, (255 * al, 242 * al, 148 * al), 9, cv2.LINE_AA)
                cv2.ellipse(core, (cx, cy), (int(self.w * 0.22), int(self.h * 0.05)), -14 + k * 12, 0, 210, (255 * al, 255 * al, 242 * al), 2, cv2.LINE_AA)
        elif self.mode == "dance":
            # Điệp Vũ radiant circular orbiting butterfly shield ring
            cx, cy = int(self.w * 0.46), int(self.h * 0.42)
            for k in range(3):
                cyc = (t * 1.6 + k * 0.333) % 1.0
                al = math.sin(math.pi * cyc) * 0.90
                a0 = int((t * 240.0 + k * 120.0) % 360)
                cv2.ellipse(glow, (cx, cy), (int(self.w * 0.32), int(self.h * 0.14)), -8, a0, a0 + 180, (255 * al, 236 * al, 145 * al), 10, cv2.LINE_AA)
                cv2.ellipse(core, (cx, cy), (int(self.w * 0.32), int(self.h * 0.14)), -8, a0, a0 + 180, (255 * al, 255 * al, 242 * al), 3, cv2.LINE_AA)
        elif self.mode == "impact":
            # Phá Kén colossal bursting cyan-gold butterfly wave!
            cx, cy = int(self.w * 0.50), int(self.h * 0.48)
            for k in range(4):
                cyc = (t * 1.95 + k * 0.25) % 1.0
                al = math.sin(math.pi * cyc) * 0.95
                rx, ry = int(self.w * (0.12 + 0.44 * cyc)), int(self.h * (0.08 + 0.26 * cyc))
                col = (255 * al, 236 * al, 142 * al) if k % 2 == 0 else (200 * al, 255 * al, 224 * al)
                cv2.ellipse(glow, (cx, cy), (rx, ry), 0, 0, 360, col, 12, cv2.LINE_AA)
                cv2.ellipse(core, (cx, cy), (rx, ry), 0, 0, 360, (255 * al, 255 * al, 246 * al), 3, cv2.LINE_AA)
        for i in range(self.n):
            cyc = (t * 1.15 + self.ph[i]) % 1.0
            al = math.sin(math.pi * cyc) * 0.84
            px = int((self.xs[i] + 54.0 * math.sin(t * 1.8 + i)) % self.w)
            py = int((self.ys[i] - 96.0 * cyc) % self.h)
            flap = int(7 + 5 * abs(math.sin(t * 13.0 + i)))
            col = (255 * al, 238 * al, 146 * al) if i % 2 == 0 else (188 * al, 255 * al, 234 * al)
            cv2.line(glow, (px - flap, py - 3), (px, py + 2), col, 4, cv2.LINE_AA)
            cv2.line(glow, (px + flap, py - 3), (px, py + 2), col, 4, cv2.LINE_AA)
            cv2.circle(core, (px, py), 2, (255 * al, 255 * al, 248 * al), -1, cv2.LINE_AA)
        return np.clip(bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 8.5) * 0.68 + cv2.GaussianBlur(core, (0, 0), 1.5) * 0.88, 0, 255).astype(np.uint8)


class EarthSplitterSummonField:
    """EP43 Lumburr (s07a) 1080p Ultimate Summon VFX: Rising golden-amber tectonic magma ley-lines, levitating granite rock shards, and deep earth tremor rings for Long Trời Lở Đất!"""
    def __init__(self, w: int, h: int, count: int = 56, seed: int = 4307):
        self.w, self.h, self.count = w, h, count
        rng = np.random.default_rng(seed)
        self.xs = rng.uniform(0.08 * w, 0.92 * w, count).astype(np.float32)
        self.ph = rng.uniform(0.0, 1.0, count).astype(np.float32)
        self.rad = rng.uniform(4.0, 11.0, count).astype(np.float32)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        cx, cy = int(self.w * 0.50), int(self.h * 0.72)
        # Expanding golden-amber tectonic ground shockwaves
        for k in range(4):
            cyc = (t * 1.25 + k * 0.25) % 1.0
            al = math.sin(math.pi * cyc) * 0.92
            rx = int(self.w * (0.14 + 0.42 * cyc))
            ry = int(self.h * (0.04 + 0.11 * cyc))
            col = (68 * al, 186 * al, 255 * al) if k % 2 == 0 else (96 * al, 218 * al, 255 * al)
            cv2.ellipse(glow, (cx, cy), (rx, ry), 0, 0, 360, col, 12, cv2.LINE_AA)
            cv2.ellipse(core, (cx, cy), (rx, ry), 0, 0, 360, (195 * al, 240 * al, 255 * al), 3, cv2.LINE_AA)
        # Rising magma ley-line streaks & levitating amber-rimmed rock sparks
        for i in range(self.count):
            cyc = (t * 0.95 + self.ph[i]) % 1.0
            al = math.sin(math.pi * cyc) * 0.88
            px = int((self.xs[i] + 22.0 * math.sin(t * 2.2 + i)) % self.w)
            py = int(self.h * (0.94 - 0.78 * cyc))
            col = (62 * al, 178 * al, 255 * al) if i % 3 != 0 else (118 * al, 232 * al, 255 * al)
            cv2.line(glow, (px, py), (px, py + 24), col, 5, cv2.LINE_AA)
            cv2.circle(core, (px, py), max(2, int(self.rad[i] * 0.32)), (215 * al, 244 * al, 255 * al), -1, cv2.LINE_AA)
        return np.clip(bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 9.5) * 0.72 + cv2.GaussianBlur(core, (0, 0), 1.5) * 0.90, 0, 255).astype(np.uint8)


class TectonicBastionField:
    """EP43 Lumburr combat & aftermath VFX: golden earth-rune bastion shield (protect), ground magma shatter wave (shatter), mountain charge aura (rampage), Earth Splitter fissure blast (impact), sunlit mountain motes (aftermath)."""
    def __init__(self, w: int, h: int, mode: str = "protect", seed: int = 4350):
        self.w, self.h, self.mode = w, h, mode
        rng = np.random.default_rng(seed)
        self.n = 42
        self.xs = rng.uniform(0.05 * w, 0.95 * w, self.n).astype(np.float32)
        self.ys = rng.uniform(0.08 * h, 0.94 * h, self.n).astype(np.float32)
        self.ph = rng.uniform(0.0, 1.0, self.n).astype(np.float32)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        if self.mode == "protect":
            # Ỷ Mạnh Vệ Yếu golden stone-rune protective dome rings shielding wounded elf
            cx, cy = int(self.w * 0.42), int(self.h * 0.56)
            for k in range(3):
                cyc = (t * 1.15 + k * 0.333) % 1.0
                al = math.sin(math.pi * cyc) * 0.88
                rx = int(self.w * (0.20 + 0.24 * cyc))
                ry = int(self.h * (0.14 + 0.16 * cyc))
                a0 = int((t * 140.0 + k * 120.0) % 360)
                cv2.ellipse(glow, (cx, cy), (rx, ry), 0, a0, a0 + 210, (78 * al, 196 * al, 255 * al), 10, cv2.LINE_AA)
                cv2.ellipse(core, (cx, cy), (rx, ry), 0, a0, a0 + 210, (205 * al, 244 * al, 255 * al), 3, cv2.LINE_AA)
        elif self.mode == "shatter":
            # Đất Bằng Dậy Sóng radial magma-stone ground shockwaves
            cx, cy = int(self.w * 0.52), int(self.h * 0.72)
            for k in range(3):
                cyc = (t * 1.85 + k * 0.33) % 1.0
                al = math.sin(math.pi * cyc) * 0.92
                rx = int(self.w * (0.10 + 0.46 * cyc))
                ry = int(self.h * (0.04 + 0.16 * cyc))
                cv2.ellipse(glow, (cx, cy), (rx, ry), 0, 0, 360, (66 * al, 182 * al, 255 * al), 12, cv2.LINE_AA)
                cv2.ellipse(core, (cx, cy), (rx, ry), 0, 0, 360, (205 * al, 242 * al, 255 * al), 3, cv2.LINE_AA)
        elif self.mode == "rampage":
            # Bất Khả Cản Phá forward golden-earth shield barrier arcs
            for k in range(3):
                cyc = (t * 1.9 + k * 0.33) % 1.0
                al = math.sin(math.pi * cyc) * 0.88
                cx = int(self.w * (0.34 + 0.30 * cyc))
                cy = int(self.h * (0.48 + 0.08 * k))
                cv2.ellipse(glow, (cx, cy), (int(self.w * 0.18), int(self.h * 0.16)), 0, -75, 75, (76 * al, 198 * al, 255 * al), 11, cv2.LINE_AA)
                cv2.ellipse(core, (cx, cy), (int(self.w * 0.18), int(self.h * 0.16)), 0, -75, 75, (218 * al, 246 * al, 255 * al), 3, cv2.LINE_AA)
        elif self.mode == "impact":
            # Long Trời Lở Đất blazing central tectonic fissure + massive seismic shockwave rings!
            cx, cy = int(self.w * 0.50), int(self.h * 0.62)
            for k in range(4):
                cyc = (t * 1.95 + k * 0.25) % 1.0
                al = math.sin(math.pi * cyc) * 0.96
                rx, ry = int(self.w * (0.12 + 0.44 * cyc)), int(self.h * (0.05 + 0.22 * cyc))
                col = (58 * al, 172 * al, 255 * al) if k % 2 == 0 else (105 * al, 222 * al, 255 * al)
                cv2.ellipse(glow, (cx, cy), (rx, ry), 0, 0, 360, col, 14, cv2.LINE_AA)
                cv2.ellipse(core, (cx, cy), (rx, ry), 0, 0, 360, (220 * al, 248 * al, 255 * al), 3, cv2.LINE_AA)
            for k in range(3):
                cyc = (t * 2.4 + k * 0.33) % 1.0
                al = math.sin(math.pi * cyc) * 0.90
                x0 = int(self.w * (0.42 + 0.08 * k))
                cv2.line(glow, (x0, int(self.h * 0.92)), (int(self.w * 0.50 + (k - 1) * self.w * 0.18), int(self.h * (0.86 - 0.56 * cyc))), (68 * al, 190 * al, 255 * al), 11, cv2.LINE_AA)
                cv2.line(core, (x0, int(self.h * 0.92)), (int(self.w * 0.50 + (k - 1) * self.w * 0.18), int(self.h * (0.86 - 0.56 * cyc))), (225 * al, 250 * al, 255 * al), 3, cv2.LINE_AA)
        for i in range(self.n):
            cyc = (t * 1.15 + self.ph[i]) % 1.0
            al = math.sin(math.pi * cyc) * 0.80
            px = int((self.xs[i] + 34.0 * math.sin(t * 1.6 + i)) % self.w)
            py = int((self.ys[i] - 88.0 * cyc) % self.h)
            col = (74 * al, 192 * al, 255 * al) if i % 2 == 0 else (126 * al, 232 * al, 205 * al)
            cv2.circle(glow, (px, py), 6, col, -1, cv2.LINE_AA)
            cv2.circle(core, (px, py), 2, (226 * al, 248 * al, 255 * al), -1, cv2.LINE_AA)
        return np.clip(bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 8.5) * 0.68 + cv2.GaussianBlur(core, (0, 0), 1.5) * 0.88, 0, 255).astype(np.uint8)



class CocoonBreakSummonField:
    """EP44 Eland'orr (s07a) 1080p Ultimate Summon VFX: Radiant cyan-sapphire & platinum Spirit Butterfly wings expanding behind Eland'orr + spiraling luminous butterfly motes for Phá Kén!"""
    def __init__(self, w: int, h: int, count: int = 58, seed: int = 4407):
        self.w, self.h, self.count = w, h, count
        rng = np.random.default_rng(seed)
        self.ang = rng.uniform(0.0, 2.0 * math.pi, count).astype(np.float32)
        self.ph = rng.uniform(0.0, 1.0, count).astype(np.float32)
        self.rad = rng.uniform(0.14, 0.48, count).astype(np.float32)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        cx, cy = int(self.w * 0.50), int(self.h * 0.44)
        # Expanding symmetrical butterfly wing-aura pulses
        for k in range(3):
            cyc = (t * 1.35 + k * 0.333) % 1.0
            al = math.sin(math.pi * cyc) * 0.92
            wx = int(self.w * (0.14 + 0.30 * cyc))
            wy = int(self.h * (0.08 + 0.16 * cyc))
            col = (255 * al, 232 * al, 138 * al) if k % 2 == 0 else (238 * al, 255 * al, 185 * al)
            cv2.ellipse(glow, (cx - int(wx * 0.58), cy - int(wy * 0.15)), (wx, wy), -24, 0, 360, col, 10, cv2.LINE_AA)
            cv2.ellipse(glow, (cx + int(wx * 0.58), cy - int(wy * 0.15)), (wx, wy), 24, 0, 360, col, 10, cv2.LINE_AA)
            cv2.ellipse(core, (cx - int(wx * 0.58), cy - int(wy * 0.15)), (wx, wy), -24, 0, 360, (255 * al, 252 * al, 235 * al), 2, cv2.LINE_AA)
            cv2.ellipse(core, (cx + int(wx * 0.58), cy - int(wy * 0.15)), (wx, wy), 24, 0, 360, (255 * al, 252 * al, 235 * al), 2, cv2.LINE_AA)
        # Fluttering luminous spirit butterflies spiraling upward
        for i in range(self.count):
            cyc = (t * 1.15 + self.ph[i]) % 1.0
            al = math.sin(math.pi * cyc) * 0.90
            r = self.w * (0.06 + self.rad[i] * (0.4 + 0.7 * cyc))
            a = self.ang[i] + t * 1.9
            px = int(cx + math.cos(a) * r)
            py = int(cy + math.sin(a) * r * 0.80 - cyc * self.h * 0.18)
            flap = int(8 + 6 * abs(math.sin(t * 14.0 + i)))
            col = (255 * al, 238 * al, 148 * al) if i % 3 != 0 else (188 * al, 255 * al, 232 * al)
            cv2.line(glow, (px - flap, py - 4), (px, py + 2), col, 4, cv2.LINE_AA)
            cv2.line(glow, (px + flap, py - 4), (px, py + 2), col, 4, cv2.LINE_AA)
            cv2.circle(core, (px, py), 2, (255 * al, 255 * al, 245 * al), -1, cv2.LINE_AA)
        return np.clip(bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 9.0) * 0.72 + cv2.GaussianBlur(core, (0, 0), 1.5) * 0.90, 0, 255).astype(np.uint8)


class SpiritButterflyField:
    """EP44 Eland'orr combat & aftermath VFX: ranged Tinh Linh Ấn spirit volley (volley), Phi Điệp butterfly dash (butterfly), Điệp Vũ orbiting ring (dance), Phá Kén swarm wave (impact), starry night butterflies (aftermath)."""
    def __init__(self, w: int, h: int, mode: str = "volley", seed: int = 4450):
        self.w, self.h, self.mode = w, h, mode
        rng = np.random.default_rng(seed)
        self.n = 44
        self.xs = rng.uniform(0.05 * w, 0.95 * w, self.n).astype(np.float32)
        self.ys = rng.uniform(0.06 * h, 0.94 * h, self.n).astype(np.float32)
        self.ph = rng.uniform(0.0, 1.0, self.n).astype(np.float32)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        if self.mode == "volley":
            # Tinh Linh Ấn ranged cyan-emerald spirit bolts streaking across camp
            for k in range(3):
                cyc = (t * 1.9 + k * 0.333) % 1.0
                al = math.sin(math.pi * cyc) * 0.90
                x0, y0 = int(self.w * (0.18 + 0.08 * k)), int(self.h * (0.28 + 0.06 * k))
                x1, y1 = int(x0 + self.w * 0.60 * cyc), int(y0 + self.h * 0.34 * cyc)
                cv2.line(glow, (x0, y0), (x1, y1), (255 * al, 238 * al, 142 * al), 9, cv2.LINE_AA)
                cv2.line(core, (x0, y0), (x1, y1), (255 * al, 255 * al, 240 * al), 2, cv2.LINE_AA)
        elif self.mode == "butterfly":
            # Phi Điệp luminous butterfly swap trail arcs
            for k in range(3):
                cyc = (t * 1.75 + k * 0.333) % 1.0
                al = math.sin(math.pi * cyc) * 0.88
                cx = int(self.w * (0.26 + 0.48 * cyc))
                cy = int(self.h * (0.46 + 0.08 * math.sin(math.pi * cyc * 2.0 + k)))
                cv2.ellipse(glow, (cx, cy), (int(self.w * 0.22), int(self.h * 0.05)), -14 + k * 12, 0, 210, (255 * al, 242 * al, 148 * al), 9, cv2.LINE_AA)
                cv2.ellipse(core, (cx, cy), (int(self.w * 0.22), int(self.h * 0.05)), -14 + k * 12, 0, 210, (255 * al, 255 * al, 242 * al), 2, cv2.LINE_AA)
        elif self.mode == "dance":
            # Điệp Vũ radiant circular orbiting butterfly shield ring
            cx, cy = int(self.w * 0.46), int(self.h * 0.42)
            for k in range(3):
                cyc = (t * 1.6 + k * 0.333) % 1.0
                al = math.sin(math.pi * cyc) * 0.90
                a0 = int((t * 240.0 + k * 120.0) % 360)
                cv2.ellipse(glow, (cx, cy), (int(self.w * 0.32), int(self.h * 0.14)), -8, a0, a0 + 180, (255 * al, 236 * al, 145 * al), 10, cv2.LINE_AA)
                cv2.ellipse(core, (cx, cy), (int(self.w * 0.32), int(self.h * 0.14)), -8, a0, a0 + 180, (255 * al, 255 * al, 242 * al), 3, cv2.LINE_AA)
        elif self.mode == "impact":
            # Phá Kén colossal bursting cyan-gold butterfly wave!
            cx, cy = int(self.w * 0.50), int(self.h * 0.48)
            for k in range(4):
                cyc = (t * 1.95 + k * 0.25) % 1.0
                al = math.sin(math.pi * cyc) * 0.95
                rx, ry = int(self.w * (0.12 + 0.44 * cyc)), int(self.h * (0.08 + 0.26 * cyc))
                col = (255 * al, 236 * al, 142 * al) if k % 2 == 0 else (200 * al, 255 * al, 224 * al)
                cv2.ellipse(glow, (cx, cy), (rx, ry), 0, 0, 360, col, 12, cv2.LINE_AA)
                cv2.ellipse(core, (cx, cy), (rx, ry), 0, 0, 360, (255 * al, 255 * al, 246 * al), 3, cv2.LINE_AA)
        for i in range(self.n):
            cyc = (t * 1.15 + self.ph[i]) % 1.0
            al = math.sin(math.pi * cyc) * 0.84
            px = int((self.xs[i] + 54.0 * math.sin(t * 1.8 + i)) % self.w)
            py = int((self.ys[i] - 96.0 * cyc) % self.h)
            flap = int(7 + 5 * abs(math.sin(t * 13.0 + i)))
            col = (255 * al, 238 * al, 146 * al) if i % 2 == 0 else (188 * al, 255 * al, 234 * al)
            cv2.line(glow, (px - flap, py - 3), (px, py + 2), col, 4, cv2.LINE_AA)
            cv2.line(glow, (px + flap, py - 3), (px, py + 2), col, 4, cv2.LINE_AA)
            cv2.circle(core, (px, py), 2, (255 * al, 255 * al, 248 * al), -1, cv2.LINE_AA)
        return np.clip(bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 8.5) * 0.68 + cv2.GaussianBlur(core, (0, 0), 1.5) * 0.88, 0, 255).astype(np.uint8)


class TempestHurricaneSummonField:
    """EP42 Zill (s07a) 1080p Ultimate Summon VFX: Towering emerald-jade & platinum Phong Ba cyclone spiral rising to the clouds with crackling wind-lightning arcs and whirling Afata leaves!"""
    def __init__(self, w: int, h: int, count: int = 58, seed: int = 4207):
        self.w, self.h, self.count = w, h, count
        rng = np.random.default_rng(seed)
        self.ang = rng.uniform(0.0, 2.0 * math.pi, count).astype(np.float32)
        self.ph = rng.uniform(0.0, 1.0, count).astype(np.float32)
        self.rad = rng.uniform(0.14, 0.46, count).astype(np.float32)
        self.spd = rng.uniform(2.2, 4.4, count).astype(np.float32)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        cx = int(self.w * 0.50)
        # Rising tornado funnel vortex rings from feet to clouds
        for k in range(5):
            cyc = (t * 1.45 + k * 0.20) % 1.0
            al = math.sin(math.pi * cyc) * 0.92
            cy = int(self.h * (0.86 - 0.72 * cyc))
            rx = int(self.w * (0.14 + 0.34 * (cyc ** 0.85)))
            ry = int(self.h * (0.032 + 0.068 * cyc))
            a0 = int((t * 260.0 + k * 72.0) % 360)
            col = (218 * al, 255 * al, 152 * al) if k % 2 == 0 else (246 * al, 245 * al, 210 * al)
            cv2.ellipse(glow, (cx, cy), (rx, ry), 0, a0, a0 + 235, col, 12, cv2.LINE_AA)
            cv2.ellipse(core, (cx, cy), (rx, ry), 0, a0, a0 + 235, (242 * al, 255 * al, 232 * al), 3, cv2.LINE_AA)
        # Sweeping vertical spiral gale ribbons & jade wind sparks
        for i in range(self.count):
            cyc = (t * 1.15 + self.ph[i]) % 1.0
            y_norm = 0.90 - 0.82 * cyc
            r = self.w * (0.08 + self.rad[i] * (0.35 + 0.75 * cyc))
            a = self.ang[i] + t * self.spd[i]
            px = int(cx + math.cos(a) * r)
            py = int(self.h * y_norm + math.sin(a) * self.h * 0.035)
            al = math.sin(math.pi * cyc) * 0.88
            dx, dy = int(-math.sin(a) * 28), int(-18)
            col = (215 * al, 255 * al, 148 * al) if i % 3 != 0 else (242 * al, 250 * al, 224 * al)
            cv2.line(glow, (px, py), (px + dx, py + dy), col, 5, cv2.LINE_AA)
            cv2.circle(core, (px, py), 2, (245 * al, 255 * al, 240 * al), -1, cv2.LINE_AA)
        return np.clip(bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 9.0) * 0.72 + cv2.GaussianBlur(core, (0, 0), 1.5) * 0.90, 0, 255).astype(np.uint8)


class WindBladeGaleField:
    """EP42 Zill combat & aftermath VFX: aerial Phong Đao boomerang arcs (aerial), Bão Tố + Phong Độn blink streaks (windshift), elemental mist (elemental), Phong Ba multi-slash cyclone (impact), calm valley breeze (aftermath)."""
    def __init__(self, w: int, h: int, mode: str = "aerial", seed: int = 4250):
        self.w, self.h, self.mode = w, h, mode
        rng = np.random.default_rng(seed)
        self.n = 42
        self.xs = rng.uniform(0.05 * w, 0.95 * w, self.n).astype(np.float32)
        self.ys = rng.uniform(0.06 * h, 0.94 * h, self.n).astype(np.float32)
        self.ph = rng.uniform(0.0, 1.0, self.n).astype(np.float32)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        if self.mode == "aerial":
            # Spinning boomerang Song Phong Đao crescent arcs sweeping out & back across canyon sky
            for k in range(3):
                cyc = (t * 1.45 + k * 0.333) % 1.0
                al = math.sin(math.pi * cyc) * 0.90
                cx = int(self.w * (0.28 + 0.44 * math.sin(math.pi * cyc)))
                cy = int(self.h * (0.34 + 0.14 * k - 0.08 * math.cos(math.pi * cyc)))
                ang = int((t * 380.0 + k * 120.0) % 360)
                cv2.ellipse(glow, (cx, cy), (int(self.w * 0.24), int(self.h * 0.055)), -18 + k * 16, ang, ang + 150, (224 * al, 255 * al, 152 * al), 10, cv2.LINE_AA)
                cv2.ellipse(core, (cx, cy), (int(self.w * 0.24), int(self.h * 0.055)), -18 + k * 16, ang, ang + 150, (245 * al, 255 * al, 240 * al), 3, cv2.LINE_AA)
        elif self.mode == "windshift":
            # 3 Bão Tố storm-mark pulses + Phong Độn emerald wind-dash streaks
            for k in range(3):
                cyc = (t * 2.0 + k * 0.33) % 1.0
                al = math.sin(math.pi * cyc) * 0.88
                y0 = int(self.h * (0.30 + 0.18 * k))
                x0 = int(self.w * (0.12 + 0.10 * k))
                x1 = int(x0 + self.w * 0.68 * cyc)
                y1 = int(y0 + self.h * 0.12 * cyc)
                cv2.line(glow, (x0, y0), (x1, y1), (218 * al, 255 * al, 158 * al), 9, cv2.LINE_AA)
                cv2.line(core, (x0, y0), (x1, y1), (242 * al, 255 * al, 244 * al), 2, cv2.LINE_AA)
        elif self.mode == "elemental":
            # Ethereal jade mist ribbons streaming around elemental wind form
            for k in range(4):
                cyc = (t * 1.55 + k * 0.25) % 1.0
                al = math.sin(math.pi * cyc) * 0.84
                cy = int(self.h * (0.28 + 0.16 * k))
                cv2.ellipse(glow, (int(self.w * 0.50), cy), (int(self.w * 0.38), int(self.h * 0.05)), -12, int(cyc * 180), int(cyc * 180 + 160), (225 * al, 255 * al, 168 * al), 8, cv2.LINE_AA)
        elif self.mode == "impact":
            # Furious Phong Ba untargetable cyclone multi-slash streaks across enemies!
            cx, cy = int(self.w * 0.50), int(self.h * 0.52)
            for k in range(4):
                cyc = (t * 2.1 + k * 0.25) % 1.0
                al = math.sin(math.pi * cyc) * 0.96
                rx, ry = int(self.w * (0.12 + 0.42 * cyc)), int(self.h * (0.08 + 0.24 * cyc))
                a0 = int((t * 320.0 + k * 90.0) % 360)
                col = (224 * al, 255 * al, 154 * al) if k % 2 == 0 else (246 * al, 252 * al, 224 * al)
                cv2.ellipse(glow, (cx, cy), (rx, ry), -20 + k * 14, a0, a0 + 210, col, 13, cv2.LINE_AA)
                cv2.ellipse(core, (cx, cy), (rx, ry), -20 + k * 14, a0, a0 + 210, (248 * al, 255 * al, 245 * al), 3, cv2.LINE_AA)
            for k in range(3):
                cyc = (t * 2.6 + k * 0.33) % 1.0
                al = math.sin(math.pi * cyc) * 0.92
                p0 = (int(self.w * (0.10 + 0.14 * k)), int(self.h * (0.72 - 0.18 * k)))
                p1 = (int(self.w * (0.90 - 0.10 * k)), int(self.h * (0.28 + 0.16 * k)))
                cv2.line(glow, p0, p1, (226 * al, 255 * al, 165 * al), 11, cv2.LINE_AA)
                cv2.line(core, p0, p1, (250 * al, 255 * al, 248 * al), 3, cv2.LINE_AA)
        for i in range(self.n):
            cyc = (t * 1.25 + self.ph[i]) % 1.0
            al = math.sin(math.pi * cyc) * 0.80
            px = int((self.xs[i] + 120.0 * cyc) % self.w)
            py = int((self.ys[i] - 72.0 * cyc + 24.0 * math.sin(t * 2.4 + i)) % self.h)
            col = (218 * al, 255 * al, 156 * al) if i % 2 == 0 else (238 * al, 255 * al, 206 * al)
            cv2.line(glow, (px, py), (px + 18, py - 8), col, 4, cv2.LINE_AA)
            cv2.circle(core, (px, py), 2, (248 * al, 255 * al, 246 * al), -1, cv2.LINE_AA)
        return np.clip(bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 8.5) * 0.68 + cv2.GaussianBlur(core, (0, 0), 1.5) * 0.88, 0, 255).astype(np.uint8)



class CocoonBreakSummonField:
    """EP44 Eland'orr (s07a) 1080p Ultimate Summon VFX: Radiant cyan-sapphire & platinum Spirit Butterfly wings expanding behind Eland'orr + spiraling luminous butterfly motes for Phá Kén!"""
    def __init__(self, w: int, h: int, count: int = 58, seed: int = 4407):
        self.w, self.h, self.count = w, h, count
        rng = np.random.default_rng(seed)
        self.ang = rng.uniform(0.0, 2.0 * math.pi, count).astype(np.float32)
        self.ph = rng.uniform(0.0, 1.0, count).astype(np.float32)
        self.rad = rng.uniform(0.14, 0.48, count).astype(np.float32)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        cx, cy = int(self.w * 0.50), int(self.h * 0.44)
        # Expanding symmetrical butterfly wing-aura pulses
        for k in range(3):
            cyc = (t * 1.35 + k * 0.333) % 1.0
            al = math.sin(math.pi * cyc) * 0.92
            wx = int(self.w * (0.14 + 0.30 * cyc))
            wy = int(self.h * (0.08 + 0.16 * cyc))
            col = (255 * al, 232 * al, 138 * al) if k % 2 == 0 else (238 * al, 255 * al, 185 * al)
            cv2.ellipse(glow, (cx - int(wx * 0.58), cy - int(wy * 0.15)), (wx, wy), -24, 0, 360, col, 10, cv2.LINE_AA)
            cv2.ellipse(glow, (cx + int(wx * 0.58), cy - int(wy * 0.15)), (wx, wy), 24, 0, 360, col, 10, cv2.LINE_AA)
            cv2.ellipse(core, (cx - int(wx * 0.58), cy - int(wy * 0.15)), (wx, wy), -24, 0, 360, (255 * al, 252 * al, 235 * al), 2, cv2.LINE_AA)
            cv2.ellipse(core, (cx + int(wx * 0.58), cy - int(wy * 0.15)), (wx, wy), 24, 0, 360, (255 * al, 252 * al, 235 * al), 2, cv2.LINE_AA)
        # Fluttering luminous spirit butterflies spiraling upward
        for i in range(self.count):
            cyc = (t * 1.15 + self.ph[i]) % 1.0
            al = math.sin(math.pi * cyc) * 0.90
            r = self.w * (0.06 + self.rad[i] * (0.4 + 0.7 * cyc))
            a = self.ang[i] + t * 1.9
            px = int(cx + math.cos(a) * r)
            py = int(cy + math.sin(a) * r * 0.80 - cyc * self.h * 0.18)
            flap = int(8 + 6 * abs(math.sin(t * 14.0 + i)))
            col = (255 * al, 238 * al, 148 * al) if i % 3 != 0 else (188 * al, 255 * al, 232 * al)
            cv2.line(glow, (px - flap, py - 4), (px, py + 2), col, 4, cv2.LINE_AA)
            cv2.line(glow, (px + flap, py - 4), (px, py + 2), col, 4, cv2.LINE_AA)
            cv2.circle(core, (px, py), 2, (255 * al, 255 * al, 245 * al), -1, cv2.LINE_AA)
        return np.clip(bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 9.0) * 0.72 + cv2.GaussianBlur(core, (0, 0), 1.5) * 0.90, 0, 255).astype(np.uint8)


class SpiritButterflyField:
    """EP44 Eland'orr combat & aftermath VFX: ranged Tinh Linh Ấn spirit volley (volley), Phi Điệp butterfly dash (butterfly), Điệp Vũ orbiting ring (dance), Phá Kén swarm wave (impact), starry night butterflies (aftermath)."""
    def __init__(self, w: int, h: int, mode: str = "volley", seed: int = 4450):
        self.w, self.h, self.mode = w, h, mode
        rng = np.random.default_rng(seed)
        self.n = 44
        self.xs = rng.uniform(0.05 * w, 0.95 * w, self.n).astype(np.float32)
        self.ys = rng.uniform(0.06 * h, 0.94 * h, self.n).astype(np.float32)
        self.ph = rng.uniform(0.0, 1.0, self.n).astype(np.float32)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        if self.mode == "volley":
            # Tinh Linh Ấn ranged cyan-emerald spirit bolts streaking across camp
            for k in range(3):
                cyc = (t * 1.9 + k * 0.333) % 1.0
                al = math.sin(math.pi * cyc) * 0.90
                x0, y0 = int(self.w * (0.18 + 0.08 * k)), int(self.h * (0.28 + 0.06 * k))
                x1, y1 = int(x0 + self.w * 0.60 * cyc), int(y0 + self.h * 0.34 * cyc)
                cv2.line(glow, (x0, y0), (x1, y1), (255 * al, 238 * al, 142 * al), 9, cv2.LINE_AA)
                cv2.line(core, (x0, y0), (x1, y1), (255 * al, 255 * al, 240 * al), 2, cv2.LINE_AA)
        elif self.mode == "butterfly":
            # Phi Điệp luminous butterfly swap trail arcs
            for k in range(3):
                cyc = (t * 1.75 + k * 0.333) % 1.0
                al = math.sin(math.pi * cyc) * 0.88
                cx = int(self.w * (0.26 + 0.48 * cyc))
                cy = int(self.h * (0.46 + 0.08 * math.sin(math.pi * cyc * 2.0 + k)))
                cv2.ellipse(glow, (cx, cy), (int(self.w * 0.22), int(self.h * 0.05)), -14 + k * 12, 0, 210, (255 * al, 242 * al, 148 * al), 9, cv2.LINE_AA)
                cv2.ellipse(core, (cx, cy), (int(self.w * 0.22), int(self.h * 0.05)), -14 + k * 12, 0, 210, (255 * al, 255 * al, 242 * al), 2, cv2.LINE_AA)
        elif self.mode == "dance":
            # Điệp Vũ radiant circular orbiting butterfly shield ring
            cx, cy = int(self.w * 0.46), int(self.h * 0.42)
            for k in range(3):
                cyc = (t * 1.6 + k * 0.333) % 1.0
                al = math.sin(math.pi * cyc) * 0.90
                a0 = int((t * 240.0 + k * 120.0) % 360)
                cv2.ellipse(glow, (cx, cy), (int(self.w * 0.32), int(self.h * 0.14)), -8, a0, a0 + 180, (255 * al, 236 * al, 145 * al), 10, cv2.LINE_AA)
                cv2.ellipse(core, (cx, cy), (int(self.w * 0.32), int(self.h * 0.14)), -8, a0, a0 + 180, (255 * al, 255 * al, 242 * al), 3, cv2.LINE_AA)
        elif self.mode == "impact":
            # Phá Kén colossal bursting cyan-gold butterfly wave!
            cx, cy = int(self.w * 0.50), int(self.h * 0.48)
            for k in range(4):
                cyc = (t * 1.95 + k * 0.25) % 1.0
                al = math.sin(math.pi * cyc) * 0.95
                rx, ry = int(self.w * (0.12 + 0.44 * cyc)), int(self.h * (0.08 + 0.26 * cyc))
                col = (255 * al, 236 * al, 142 * al) if k % 2 == 0 else (200 * al, 255 * al, 224 * al)
                cv2.ellipse(glow, (cx, cy), (rx, ry), 0, 0, 360, col, 12, cv2.LINE_AA)
                cv2.ellipse(core, (cx, cy), (rx, ry), 0, 0, 360, (255 * al, 255 * al, 246 * al), 3, cv2.LINE_AA)
        for i in range(self.n):
            cyc = (t * 1.15 + self.ph[i]) % 1.0
            al = math.sin(math.pi * cyc) * 0.84
            px = int((self.xs[i] + 54.0 * math.sin(t * 1.8 + i)) % self.w)
            py = int((self.ys[i] - 96.0 * cyc) % self.h)
            flap = int(7 + 5 * abs(math.sin(t * 13.0 + i)))
            col = (255 * al, 238 * al, 146 * al) if i % 2 == 0 else (188 * al, 255 * al, 234 * al)
            cv2.line(glow, (px - flap, py - 3), (px, py + 2), col, 4, cv2.LINE_AA)
            cv2.line(glow, (px + flap, py - 3), (px, py + 2), col, 4, cv2.LINE_AA)
            cv2.circle(core, (px, py), 2, (255 * al, 255 * al, 248 * al), -1, cv2.LINE_AA)
        return np.clip(bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 8.5) * 0.68 + cv2.GaussianBlur(core, (0, 0), 1.5) * 0.88, 0, 255).astype(np.uint8)


class EarthSplitterSummonField:
    """EP43 Lumburr (s07a) 1080p Ultimate Summon VFX: Rising golden-amber tectonic magma ley-lines, levitating granite rock shards, and deep earth tremor rings for Long Trời Lở Đất!"""
    def __init__(self, w: int, h: int, count: int = 56, seed: int = 4307):
        self.w, self.h, self.count = w, h, count
        rng = np.random.default_rng(seed)
        self.xs = rng.uniform(0.08 * w, 0.92 * w, count).astype(np.float32)
        self.ph = rng.uniform(0.0, 1.0, count).astype(np.float32)
        self.rad = rng.uniform(4.0, 11.0, count).astype(np.float32)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        cx, cy = int(self.w * 0.50), int(self.h * 0.72)
        # Expanding golden-amber tectonic ground shockwaves
        for k in range(4):
            cyc = (t * 1.25 + k * 0.25) % 1.0
            al = math.sin(math.pi * cyc) * 0.92
            rx = int(self.w * (0.14 + 0.42 * cyc))
            ry = int(self.h * (0.04 + 0.11 * cyc))
            col = (68 * al, 186 * al, 255 * al) if k % 2 == 0 else (96 * al, 218 * al, 255 * al)
            cv2.ellipse(glow, (cx, cy), (rx, ry), 0, 0, 360, col, 12, cv2.LINE_AA)
            cv2.ellipse(core, (cx, cy), (rx, ry), 0, 0, 360, (195 * al, 240 * al, 255 * al), 3, cv2.LINE_AA)
        # Rising magma ley-line streaks & levitating amber-rimmed rock sparks
        for i in range(self.count):
            cyc = (t * 0.95 + self.ph[i]) % 1.0
            al = math.sin(math.pi * cyc) * 0.88
            px = int((self.xs[i] + 22.0 * math.sin(t * 2.2 + i)) % self.w)
            py = int(self.h * (0.94 - 0.78 * cyc))
            col = (62 * al, 178 * al, 255 * al) if i % 3 != 0 else (118 * al, 232 * al, 255 * al)
            cv2.line(glow, (px, py), (px, py + 24), col, 5, cv2.LINE_AA)
            cv2.circle(core, (px, py), max(2, int(self.rad[i] * 0.32)), (215 * al, 244 * al, 255 * al), -1, cv2.LINE_AA)
        return np.clip(bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 9.5) * 0.72 + cv2.GaussianBlur(core, (0, 0), 1.5) * 0.90, 0, 255).astype(np.uint8)


class TectonicBastionField:
    """EP43 Lumburr combat & aftermath VFX: golden earth-rune bastion shield (protect), ground magma shatter wave (shatter), mountain charge aura (rampage), Earth Splitter fissure blast (impact), sunlit mountain motes (aftermath)."""
    def __init__(self, w: int, h: int, mode: str = "protect", seed: int = 4350):
        self.w, self.h, self.mode = w, h, mode
        rng = np.random.default_rng(seed)
        self.n = 42
        self.xs = rng.uniform(0.05 * w, 0.95 * w, self.n).astype(np.float32)
        self.ys = rng.uniform(0.08 * h, 0.94 * h, self.n).astype(np.float32)
        self.ph = rng.uniform(0.0, 1.0, self.n).astype(np.float32)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        if self.mode == "protect":
            # Ỷ Mạnh Vệ Yếu golden stone-rune protective dome rings shielding wounded elf
            cx, cy = int(self.w * 0.42), int(self.h * 0.56)
            for k in range(3):
                cyc = (t * 1.15 + k * 0.333) % 1.0
                al = math.sin(math.pi * cyc) * 0.88
                rx = int(self.w * (0.20 + 0.24 * cyc))
                ry = int(self.h * (0.14 + 0.16 * cyc))
                a0 = int((t * 140.0 + k * 120.0) % 360)
                cv2.ellipse(glow, (cx, cy), (rx, ry), 0, a0, a0 + 210, (78 * al, 196 * al, 255 * al), 10, cv2.LINE_AA)
                cv2.ellipse(core, (cx, cy), (rx, ry), 0, a0, a0 + 210, (205 * al, 244 * al, 255 * al), 3, cv2.LINE_AA)
        elif self.mode == "shatter":
            # Đất Bằng Dậy Sóng radial magma-stone ground shockwaves
            cx, cy = int(self.w * 0.52), int(self.h * 0.72)
            for k in range(3):
                cyc = (t * 1.85 + k * 0.33) % 1.0
                al = math.sin(math.pi * cyc) * 0.92
                rx = int(self.w * (0.10 + 0.46 * cyc))
                ry = int(self.h * (0.04 + 0.16 * cyc))
                cv2.ellipse(glow, (cx, cy), (rx, ry), 0, 0, 360, (66 * al, 182 * al, 255 * al), 12, cv2.LINE_AA)
                cv2.ellipse(core, (cx, cy), (rx, ry), 0, 0, 360, (205 * al, 242 * al, 255 * al), 3, cv2.LINE_AA)
        elif self.mode == "rampage":
            # Bất Khả Cản Phá forward golden-earth shield barrier arcs
            for k in range(3):
                cyc = (t * 1.9 + k * 0.33) % 1.0
                al = math.sin(math.pi * cyc) * 0.88
                cx = int(self.w * (0.34 + 0.30 * cyc))
                cy = int(self.h * (0.48 + 0.08 * k))
                cv2.ellipse(glow, (cx, cy), (int(self.w * 0.18), int(self.h * 0.16)), 0, -75, 75, (76 * al, 198 * al, 255 * al), 11, cv2.LINE_AA)
                cv2.ellipse(core, (cx, cy), (int(self.w * 0.18), int(self.h * 0.16)), 0, -75, 75, (218 * al, 246 * al, 255 * al), 3, cv2.LINE_AA)
        elif self.mode == "impact":
            # Long Trời Lở Đất blazing central tectonic fissure + massive seismic shockwave rings!
            cx, cy = int(self.w * 0.50), int(self.h * 0.62)
            for k in range(4):
                cyc = (t * 1.95 + k * 0.25) % 1.0
                al = math.sin(math.pi * cyc) * 0.96
                rx, ry = int(self.w * (0.12 + 0.44 * cyc)), int(self.h * (0.05 + 0.22 * cyc))
                col = (58 * al, 172 * al, 255 * al) if k % 2 == 0 else (105 * al, 222 * al, 255 * al)
                cv2.ellipse(glow, (cx, cy), (rx, ry), 0, 0, 360, col, 14, cv2.LINE_AA)
                cv2.ellipse(core, (cx, cy), (rx, ry), 0, 0, 360, (220 * al, 248 * al, 255 * al), 3, cv2.LINE_AA)
            for k in range(3):
                cyc = (t * 2.4 + k * 0.33) % 1.0
                al = math.sin(math.pi * cyc) * 0.90
                x0 = int(self.w * (0.42 + 0.08 * k))
                cv2.line(glow, (x0, int(self.h * 0.92)), (int(self.w * 0.50 + (k - 1) * self.w * 0.18), int(self.h * (0.86 - 0.56 * cyc))), (68 * al, 190 * al, 255 * al), 11, cv2.LINE_AA)
                cv2.line(core, (x0, int(self.h * 0.92)), (int(self.w * 0.50 + (k - 1) * self.w * 0.18), int(self.h * (0.86 - 0.56 * cyc))), (225 * al, 250 * al, 255 * al), 3, cv2.LINE_AA)
        for i in range(self.n):
            cyc = (t * 1.15 + self.ph[i]) % 1.0
            al = math.sin(math.pi * cyc) * 0.80
            px = int((self.xs[i] + 34.0 * math.sin(t * 1.6 + i)) % self.w)
            py = int((self.ys[i] - 88.0 * cyc) % self.h)
            col = (74 * al, 192 * al, 255 * al) if i % 2 == 0 else (126 * al, 232 * al, 205 * al)
            cv2.circle(glow, (px, py), 6, col, -1, cv2.LINE_AA)
            cv2.circle(core, (px, py), 2, (226 * al, 248 * al, 255 * al), -1, cv2.LINE_AA)
        return np.clip(bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 8.5) * 0.68 + cv2.GaussianBlur(core, (0, 0), 1.5) * 0.88, 0, 255).astype(np.uint8)


class CocoonBreakSummonField:
    """EP44 Eland'orr (s07a) 1080p Ultimate Summon VFX: Radiant cyan-sapphire & platinum Spirit Butterfly wings expanding behind Eland'orr + spiraling luminous butterfly motes for Phá Kén!"""
    def __init__(self, w: int, h: int, count: int = 58, seed: int = 4407):
        self.w, self.h, self.count = w, h, count
        rng = np.random.default_rng(seed)
        self.ang = rng.uniform(0.0, 2.0 * math.pi, count).astype(np.float32)
        self.ph = rng.uniform(0.0, 1.0, count).astype(np.float32)
        self.rad = rng.uniform(0.14, 0.48, count).astype(np.float32)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        cx, cy = int(self.w * 0.50), int(self.h * 0.44)
        # Expanding symmetrical butterfly wing-aura pulses
        for k in range(3):
            cyc = (t * 1.35 + k * 0.333) % 1.0
            al = math.sin(math.pi * cyc) * 0.92
            wx = int(self.w * (0.14 + 0.30 * cyc))
            wy = int(self.h * (0.08 + 0.16 * cyc))
            col = (255 * al, 232 * al, 138 * al) if k % 2 == 0 else (238 * al, 255 * al, 185 * al)
            cv2.ellipse(glow, (cx - int(wx * 0.58), cy - int(wy * 0.15)), (wx, wy), -24, 0, 360, col, 10, cv2.LINE_AA)
            cv2.ellipse(glow, (cx + int(wx * 0.58), cy - int(wy * 0.15)), (wx, wy), 24, 0, 360, col, 10, cv2.LINE_AA)
            cv2.ellipse(core, (cx - int(wx * 0.58), cy - int(wy * 0.15)), (wx, wy), -24, 0, 360, (255 * al, 252 * al, 235 * al), 2, cv2.LINE_AA)
            cv2.ellipse(core, (cx + int(wx * 0.58), cy - int(wy * 0.15)), (wx, wy), 24, 0, 360, (255 * al, 252 * al, 235 * al), 2, cv2.LINE_AA)
        # Fluttering luminous spirit butterflies spiraling upward
        for i in range(self.count):
            cyc = (t * 1.15 + self.ph[i]) % 1.0
            al = math.sin(math.pi * cyc) * 0.90
            r = self.w * (0.06 + self.rad[i] * (0.4 + 0.7 * cyc))
            a = self.ang[i] + t * 1.9
            px = int(cx + math.cos(a) * r)
            py = int(cy + math.sin(a) * r * 0.80 - cyc * self.h * 0.18)
            flap = int(8 + 6 * abs(math.sin(t * 14.0 + i)))
            col = (255 * al, 238 * al, 148 * al) if i % 3 != 0 else (188 * al, 255 * al, 232 * al)
            cv2.line(glow, (px - flap, py - 4), (px, py + 2), col, 4, cv2.LINE_AA)
            cv2.line(glow, (px + flap, py - 4), (px, py + 2), col, 4, cv2.LINE_AA)
            cv2.circle(core, (px, py), 2, (255 * al, 255 * al, 245 * al), -1, cv2.LINE_AA)
        return np.clip(bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 9.0) * 0.72 + cv2.GaussianBlur(core, (0, 0), 1.5) * 0.90, 0, 255).astype(np.uint8)


class SpiritButterflyField:
    """EP44 Eland'orr combat & aftermath VFX: ranged Tinh Linh Ấn spirit volley (volley), Phi Điệp butterfly dash (butterfly), Điệp Vũ orbiting ring (dance), Phá Kén swarm wave (impact), starry night butterflies (aftermath)."""
    def __init__(self, w: int, h: int, mode: str = "volley", seed: int = 4450):
        self.w, self.h, self.mode = w, h, mode
        rng = np.random.default_rng(seed)
        self.n = 44
        self.xs = rng.uniform(0.05 * w, 0.95 * w, self.n).astype(np.float32)
        self.ys = rng.uniform(0.06 * h, 0.94 * h, self.n).astype(np.float32)
        self.ph = rng.uniform(0.0, 1.0, self.n).astype(np.float32)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        if self.mode == "volley":
            # Tinh Linh Ấn ranged cyan-emerald spirit bolts streaking across camp
            for k in range(3):
                cyc = (t * 1.9 + k * 0.333) % 1.0
                al = math.sin(math.pi * cyc) * 0.90
                x0, y0 = int(self.w * (0.18 + 0.08 * k)), int(self.h * (0.28 + 0.06 * k))
                x1, y1 = int(x0 + self.w * 0.60 * cyc), int(y0 + self.h * 0.34 * cyc)
                cv2.line(glow, (x0, y0), (x1, y1), (255 * al, 238 * al, 142 * al), 9, cv2.LINE_AA)
                cv2.line(core, (x0, y0), (x1, y1), (255 * al, 255 * al, 240 * al), 2, cv2.LINE_AA)
        elif self.mode == "butterfly":
            # Phi Điệp luminous butterfly swap trail arcs
            for k in range(3):
                cyc = (t * 1.75 + k * 0.333) % 1.0
                al = math.sin(math.pi * cyc) * 0.88
                cx = int(self.w * (0.26 + 0.48 * cyc))
                cy = int(self.h * (0.46 + 0.08 * math.sin(math.pi * cyc * 2.0 + k)))
                cv2.ellipse(glow, (cx, cy), (int(self.w * 0.22), int(self.h * 0.05)), -14 + k * 12, 0, 210, (255 * al, 242 * al, 148 * al), 9, cv2.LINE_AA)
                cv2.ellipse(core, (cx, cy), (int(self.w * 0.22), int(self.h * 0.05)), -14 + k * 12, 0, 210, (255 * al, 255 * al, 242 * al), 2, cv2.LINE_AA)
        elif self.mode == "dance":
            # Điệp Vũ radiant circular orbiting butterfly shield ring
            cx, cy = int(self.w * 0.46), int(self.h * 0.42)
            for k in range(3):
                cyc = (t * 1.6 + k * 0.333) % 1.0
                al = math.sin(math.pi * cyc) * 0.90
                a0 = int((t * 240.0 + k * 120.0) % 360)
                cv2.ellipse(glow, (cx, cy), (int(self.w * 0.32), int(self.h * 0.14)), -8, a0, a0 + 180, (255 * al, 236 * al, 145 * al), 10, cv2.LINE_AA)
                cv2.ellipse(core, (cx, cy), (int(self.w * 0.32), int(self.h * 0.14)), -8, a0, a0 + 180, (255 * al, 255 * al, 242 * al), 3, cv2.LINE_AA)
        elif self.mode == "impact":
            # Phá Kén colossal bursting cyan-gold butterfly wave!
            cx, cy = int(self.w * 0.50), int(self.h * 0.48)
            for k in range(4):
                cyc = (t * 1.95 + k * 0.25) % 1.0
                al = math.sin(math.pi * cyc) * 0.95
                rx, ry = int(self.w * (0.12 + 0.44 * cyc)), int(self.h * (0.08 + 0.26 * cyc))
                col = (255 * al, 236 * al, 142 * al) if k % 2 == 0 else (200 * al, 255 * al, 224 * al)
                cv2.ellipse(glow, (cx, cy), (rx, ry), 0, 0, 360, col, 12, cv2.LINE_AA)
                cv2.ellipse(core, (cx, cy), (rx, ry), 0, 0, 360, (255 * al, 255 * al, 246 * al), 3, cv2.LINE_AA)
        for i in range(self.n):
            cyc = (t * 1.15 + self.ph[i]) % 1.0
            al = math.sin(math.pi * cyc) * 0.84
            px = int((self.xs[i] + 54.0 * math.sin(t * 1.8 + i)) % self.w)
            py = int((self.ys[i] - 96.0 * cyc) % self.h)
            flap = int(7 + 5 * abs(math.sin(t * 13.0 + i)))
            col = (255 * al, 238 * al, 146 * al) if i % 2 == 0 else (188 * al, 255 * al, 234 * al)
            cv2.line(glow, (px - flap, py - 3), (px, py + 2), col, 4, cv2.LINE_AA)
            cv2.line(glow, (px + flap, py - 3), (px, py + 2), col, 4, cv2.LINE_AA)
            cv2.circle(core, (px, py), 2, (255 * al, 255 * al, 248 * al), -1, cv2.LINE_AA)
        return np.clip(bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 8.5) * 0.68 + cv2.GaussianBlur(core, (0, 0), 1.5) * 0.88, 0, 255).astype(np.uint8)


class NaturesRealmSeedField:
    """EP45 Y'bneth (s07a) 1080p Ultimate Summon VFX: Expanding emerald-gold Nature's Realm sanctuary circle + ascending glowing life seeds & forest pollen for Hạt Giống Sinh Mệnh!"""
    def __init__(self, w: int, h: int, count: int = 56, seed: int = 4507):
        self.w, self.h, self.count = w, h, count
        rng = np.random.default_rng(seed)
        self.ang = rng.uniform(0.0, 2.0 * math.pi, count).astype(np.float32)
        self.ph = rng.uniform(0.0, 1.0, count).astype(np.float32)
        self.rad = rng.uniform(0.12, 0.48, count).astype(np.float32)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        cx, cy = int(self.w * 0.50), int(self.h * 0.62)
        for k in range(3):
            cyc = (t * 1.15 + k * 0.333) % 1.0
            al = math.sin(math.pi * cyc) * 0.90
            rx, ry = int(self.w * (0.16 + 0.34 * cyc)), int(self.h * (0.06 + 0.14 * cyc))
            col = (132 * al, 255 * al, 168 * al) if k % 2 == 0 else (118 * al, 238 * al, 255 * al)
            cv2.ellipse(glow, (cx, cy), (rx, ry), 0, 0, 360, col, 10, cv2.LINE_AA)
            cv2.ellipse(core, (cx, cy), (rx, ry), 0, 0, 360, (220 * al, 255 * al, 235 * al), 2, cv2.LINE_AA)
        for i in range(self.count):
            cyc = (t * 1.10 + self.ph[i]) % 1.0
            al = math.sin(math.pi * cyc) * 0.88
            r = self.w * (0.06 + self.rad[i] * (0.45 + 0.65 * cyc))
            a = self.ang[i] + t * 1.3
            px = int(cx + math.cos(a) * r)
            py = int(cy + math.sin(a) * r * 0.55 - cyc * self.h * 0.38)
            col = (136 * al, 255 * al, 174 * al) if i % 3 != 0 else (120 * al, 242 * al, 255 * al)
            cv2.circle(glow, (px, py), 6, col, -1, cv2.LINE_AA)
            cv2.circle(core, (px, py), 2, (235 * al, 255 * al, 245 * al), -1, cv2.LINE_AA)
        return np.clip(bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 9.0) * 0.70 + cv2.GaussianBlur(core, (0, 0), 1.5) * 0.88, 0, 255).astype(np.uint8)


class VernoThornsField:
    """EP45 Y'bneth combat & aftermath VFX: Đất Mẹ heal + Dây Leo thorny slash (thorns), Cây Đổ rush (rush), Thiên Nhiên Vỗ Về clap shockwave (clap), Hạt Giống Sinh Mệnh seed barrage (impact), vernal regrowth pollen (aftermath)."""
    def __init__(self, w: int, h: int, mode: str = "thorns", seed: int = 4550):
        self.w, self.h, self.mode = w, h, mode
        rng = np.random.default_rng(seed)
        self.n = 46
        self.xs = rng.uniform(0.05 * w, 0.95 * w, self.n).astype(np.float32)
        self.ys = rng.uniform(0.06 * h, 0.94 * h, self.n).astype(np.float32)
        self.ph = rng.uniform(0.0, 1.0, self.n).astype(np.float32)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        if self.mode == "thorns":
            for k in range(3):
                cyc = (t * 1.6 + k * 0.333) % 1.0
                al = math.sin(math.pi * cyc) * 0.88
                x0, y0 = int(self.w * (0.16 + 0.08 * k)), int(self.h * (0.58 - 0.06 * k))
                x1, y1 = int(x0 + self.w * 0.64 * cyc), int(y0 + self.h * 0.16 * cyc)
                cv2.line(glow, (x0, y0), (x1, y1), (128 * al, 255 * al, 162 * al), 10, cv2.LINE_AA)
                cv2.line(core, (x0, y0), (x1, y1), (225 * al, 255 * al, 232 * al), 2, cv2.LINE_AA)
        elif self.mode == "rush":
            for k in range(3):
                cyc = (t * 1.85 + k * 0.333) % 1.0
                al = math.sin(math.pi * cyc) * 0.90
                cx = int(self.w * (0.28 + 0.44 * cyc))
                cy = int(self.h * (0.52 + 0.05 * (k - 1)))
                cv2.ellipse(glow, (cx, cy), (int(self.w * 0.24), int(self.h * 0.08)), -10 + k * 8, -70, 70, (124 * al, 255 * al, 178 * al), 11, cv2.LINE_AA)
                cv2.ellipse(core, (cx, cy), (int(self.w * 0.24), int(self.h * 0.08)), -10 + k * 8, -70, 70, (228 * al, 255 * al, 240 * al), 3, cv2.LINE_AA)
        elif self.mode == "clap":
            cx, cy = int(self.w * 0.50), int(self.h * 0.56)
            for k in range(3):
                cyc = (t * 1.7 + k * 0.333) % 1.0
                al = math.sin(math.pi * cyc) * 0.92
                rx, ry = int(self.w * (0.38 - 0.28 * cyc)), int(self.h * (0.16 - 0.08 * cyc))
                cv2.ellipse(glow, (cx, cy), (max(12, rx), max(8, ry)), 0, 0, 360, (124 * al, 255 * al, 182 * al), 11, cv2.LINE_AA)
                cv2.ellipse(core, (cx, cy), (max(12, rx), max(8, ry)), 0, 0, 360, (235 * al, 255 * al, 242 * al), 3, cv2.LINE_AA)
        elif self.mode == "impact":
            # Cascading glowing Hạt Giống Sinh Mệnh meteors raining down from canopy + ground shockwaves!
            for k in range(9):
                cyc = (t * 2.15 + k * 0.111) % 1.0
                al = math.sin(math.pi * cyc) * 0.94
                sx = int(self.w * (0.12 + ((k * 0.29) % 0.78)))
                sy = int(self.h * (0.08 + 0.72 * cyc))
                col = (128 * al, 255 * al, 178 * al) if k % 2 == 0 else (112 * al, 242 * al, 255 * al)
                cv2.line(glow, (sx - 18, sy - 58), (sx, sy), col, 9, cv2.LINE_AA)
                cv2.circle(glow, (sx, sy), 14, col, -1, cv2.LINE_AA)
                cv2.circle(core, (sx, sy), 4, (240 * al, 255 * al, 245 * al), -1, cv2.LINE_AA)
        for i in range(self.n):
            cyc = (t * 1.15 + self.ph[i]) % 1.0
            al = math.sin(math.pi * cyc) * 0.84
            px = int((self.xs[i] + 46.0 * math.sin(t * 1.6 + i)) % self.w)
            py = int((self.ys[i] - 92.0 * cyc) % self.h)
            col = (132 * al, 255 * al, 176 * al) if i % 2 == 0 else (118 * al, 244 * al, 255 * al)
            cv2.circle(glow, (px, py), 4, col, -1, cv2.LINE_AA)
            cv2.circle(core, (px, py), 2, (235 * al, 255 * al, 246 * al), -1, cv2.LINE_AA)
        return np.clip(bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 8.5) * 0.68 + cv2.GaussianBlur(core, (0, 0), 1.5) * 0.88, 0, 255).astype(np.uint8)


class WildPrisonTotemField:
    """EP46 Baldum (s07a) 1080p Ultimate Summon VFX: Blazing cyan-gold Andura Cosmic Totem concentric time-prison seal & rising stone shards for Địa Giam!"""
    def __init__(self, w: int, h: int, count: int = 54, seed: int = 4607):
        self.w, self.h, self.count = w, h, count
        rng = np.random.default_rng(seed)
        self.ang = rng.uniform(0.0, 2.0 * math.pi, count).astype(np.float32)
        self.ph = rng.uniform(0.0, 1.0, count).astype(np.float32)
        self.rad = rng.uniform(0.14, 0.48, count).astype(np.float32)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        cx, cy = int(self.w * 0.50), int(self.h * 0.66)
        for k in range(3):
            cyc = (t * 1.2 + k * 0.333) % 1.0
            al = math.sin(math.pi * cyc) * 0.92
            rx, ry = int(self.w * (0.16 + 0.34 * cyc)), int(self.h * (0.06 + 0.14 * cyc))
            col = (255 * al, 224 * al, 124 * al) if k % 2 == 0 else (142 * al, 218 * al, 255 * al)
            cv2.ellipse(glow, (cx, cy), (rx, ry), 0, 0, 360, col, 10, cv2.LINE_AA)
            cv2.ellipse(core, (cx, cy), (rx, ry), 0, 0, 360, (245 * al, 248 * al, 255 * al), 2, cv2.LINE_AA)
        for i in range(self.count):
            cyc = (t * 1.15 + self.ph[i]) % 1.0
            al = math.sin(math.pi * cyc) * 0.88
            r = self.w * (0.06 + self.rad[i] * (0.4 + 0.65 * cyc))
            a = self.ang[i] + t * 1.4
            px = int(cx + math.cos(a) * r)
            py = int(cy + math.sin(a) * r * 0.50 - cyc * self.h * 0.36)
            col = (255 * al, 226 * al, 134 * al) if i % 2 == 0 else (146 * al, 220 * al, 255 * al)
            cv2.circle(glow, (px, py), 5, col, -1, cv2.LINE_AA)
            cv2.circle(core, (px, py), 2, (248 * al, 250 * al, 255 * al), -1, cv2.LINE_AA)
        return np.clip(bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 9.0) * 0.70 + cv2.GaussianBlur(core, (0, 0), 1.5) * 0.88, 0, 255).astype(np.uint8)


class CentaurQuakeField:
    """EP46 Baldum combat & aftermath VFX: Cường Tráng totem strike (fortitude), Vật Tổ Vỗ Tất upward toss arc (toss), Địa Chấn concentric stomp shockwaves (stomp), Địa Giam prison collapse/shatter (impact), glacial dawn snow/sparks (aftermath)."""
    def __init__(self, w: int, h: int, mode: str = "fortitude", seed: int = 4650):
        self.w, self.h, self.mode = w, h, mode
        rng = np.random.default_rng(seed)
        self.n = 44
        self.xs = rng.uniform(0.05 * w, 0.95 * w, self.n).astype(np.float32)
        self.ys = rng.uniform(0.06 * h, 0.94 * h, self.n).astype(np.float32)
        self.ph = rng.uniform(0.0, 1.0, self.n).astype(np.float32)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        if self.mode == "fortitude":
            for k in range(3):
                cyc = (t * 1.55 + k * 0.333) % 1.0
                al = math.sin(math.pi * cyc) * 0.88
                cx, cy = int(self.w * 0.44), int(self.h * 0.48)
                cv2.ellipse(glow, (cx, cy), (int(self.w * (0.14 + 0.24 * cyc)), int(self.h * (0.08 + 0.14 * cyc))), -16, 0, 360, (255 * al, 224 * al, 128 * al), 9, cv2.LINE_AA)
                cv2.ellipse(core, (cx, cy), (int(self.w * (0.14 + 0.24 * cyc)), int(self.h * (0.08 + 0.14 * cyc))), -16, 0, 360, (250 * al, 248 * al, 236 * al), 2, cv2.LINE_AA)
        elif self.mode == "toss":
            for k in range(3):
                cyc = (t * 1.8 + k * 0.333) % 1.0
                al = math.sin(math.pi * cyc) * 0.90
                cx = int(self.w * (0.58 - 0.18 * cyc))
                cy = int(self.h * (0.58 - 0.22 * cyc))
                cv2.ellipse(glow, (cx, cy), (int(self.w * 0.24), int(self.h * 0.10)), -32, -160, 20, (255 * al, 228 * al, 134 * al), 11, cv2.LINE_AA)
                cv2.ellipse(core, (cx, cy), (int(self.w * 0.24), int(self.h * 0.10)), -32, -160, 20, (252 * al, 250 * al, 242 * al), 3, cv2.LINE_AA)
        elif self.mode == "stomp":
            cx, cy = int(self.w * 0.50), int(self.h * 0.72)
            for k in range(4):
                cyc = (t * 2.1 + k * 0.25) % 1.0
                al = math.sin(math.pi * cyc) * 0.92
                rx, ry = int(self.w * (0.10 + 0.42 * cyc)), int(self.h * (0.04 + 0.16 * cyc))
                col = (140 * al, 214 * al, 255 * al) if k % 2 == 0 else (255 * al, 224 * al, 132 * al)
                cv2.ellipse(glow, (cx, cy), (rx, ry), 0, 0, 360, col, 11, cv2.LINE_AA)
                cv2.ellipse(core, (cx, cy), (rx, ry), 0, 0, 360, (248 * al, 250 * al, 255 * al), 3, cv2.LINE_AA)
        elif self.mode == "impact":
            cx, cy = int(self.w * 0.50), int(self.h * 0.64)
            for k in range(4):
                cyc = (t * 1.9 + k * 0.25) % 1.0
                al = math.sin(math.pi * cyc) * 0.95
                rx, ry = int(self.w * (0.14 + 0.42 * cyc)), int(self.h * (0.06 + 0.22 * cyc))
                col = (255 * al, 226 * al, 128 * al) if k % 2 == 0 else (142 * al, 218 * al, 255 * al)
                cv2.ellipse(glow, (cx, cy), (rx, ry), 0, 0, 360, col, 12, cv2.LINE_AA)
                cv2.ellipse(core, (cx, cy), (rx, ry), 0, 0, 360, (250 * al, 252 * al, 255 * al), 3, cv2.LINE_AA)
        for i in range(self.n):
            cyc = (t * 1.15 + self.ph[i]) % 1.0
            al = math.sin(math.pi * cyc) * 0.84
            px = int((self.xs[i] + 42.0 * math.sin(t * 1.6 + i)) % self.w)
            py = int((self.ys[i] - 88.0 * cyc) % self.h)
            col = (255 * al, 232 * al, 146 * al) if i % 2 == 0 else (152 * al, 224 * al, 255 * al)
            cv2.circle(glow, (px, py), 4, col, -1, cv2.LINE_AA)
            cv2.circle(core, (px, py), 2, (248 * al, 250 * al, 255 * al), -1, cv2.LINE_AA)
        return np.clip(bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 8.5) * 0.68 + cv2.GaussianBlur(core, (0, 0), 1.5) * 0.88, 0, 255).astype(np.uint8)


class CamoSmokeRealmField:
    """EP47 Krizzix (s07a) 1080p Ultimate Summon VFX: Expanding iridescent emerald-cyan Ngụy Trang Đồng Bộ camouflage cloak rings + floating amber vision eye motes!"""
    def __init__(self, w: int, h: int, count: int = 54, seed: int = 4707):
        self.w, self.h, self.count = w, h, count
        rng = np.random.default_rng(seed)
        self.ang = rng.uniform(0.0, 2.0 * math.pi, count).astype(np.float32)
        self.ph = rng.uniform(0.0, 1.0, count).astype(np.float32)
        self.rad = rng.uniform(0.14, 0.48, count).astype(np.float32)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        cx, cy = int(self.w * 0.50), int(self.h * 0.56)
        for k in range(3):
            cyc = (t * 1.25 + k * 0.333) % 1.0
            al = math.sin(math.pi * cyc) * 0.90
            rx, ry = int(self.w * (0.16 + 0.34 * cyc)), int(self.h * (0.08 + 0.16 * cyc))
            col = (232 * al, 255 * al, 148 * al) if k % 2 == 0 else (142 * al, 246 * al, 255 * al)
            cv2.ellipse(glow, (cx, cy), (rx, ry), 0, 0, 360, col, 10, cv2.LINE_AA)
            cv2.ellipse(core, (cx, cy), (rx, ry), 0, 0, 360, (242 * al, 255 * al, 245 * al), 2, cv2.LINE_AA)
        for i in range(self.count):
            cyc = (t * 1.15 + self.ph[i]) % 1.0
            al = math.sin(math.pi * cyc) * 0.86
            r = self.w * (0.06 + self.rad[i] * (0.42 + 0.62 * cyc))
            a = self.ang[i] + t * 1.5
            px = int(cx + math.cos(a) * r)
            py = int(cy + math.sin(a) * r * 0.58 - cyc * self.h * 0.30)
            col = (235 * al, 255 * al, 156 * al) if i % 2 == 0 else (138 * al, 242 * al, 255 * al)
            cv2.circle(glow, (px, py), 5, col, -1, cv2.LINE_AA)
            cv2.circle(core, (px, py), 2, (248 * al, 255 * al, 248 * al), -1, cv2.LINE_AA)
        return np.clip(bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 9.0) * 0.70 + cv2.GaussianBlur(core, (0, 0), 1.5) * 0.88, 0, 255).astype(np.uint8)


class ChameleonStealthField:
    """EP47 Krizzix combat & aftermath VFX: Ẩn Đột bush bolt (ambush), Ngụy Trang Đơn Lẻ swift phase (stealth), Vạn Vật Hấp Dẫn gravity collapse (pull), Màn Khói Ẩn Thân phantom burst (impact), vernal mist pollen (aftermath)."""
    def __init__(self, w: int, h: int, mode: str = "ambush", seed: int = 4750):
        self.w, self.h, self.mode = w, h, mode
        rng = np.random.default_rng(seed)
        self.n = 44
        self.xs = rng.uniform(0.05 * w, 0.95 * w, self.n).astype(np.float32)
        self.ys = rng.uniform(0.06 * h, 0.94 * h, self.n).astype(np.float32)
        self.ph = rng.uniform(0.0, 1.0, self.n).astype(np.float32)

    def draw(self, bgr: np.ndarray, t: float) -> np.ndarray:
        glow = np.zeros((self.h, self.w, 3), dtype=np.float32)
        core = np.zeros((self.h, self.w, 3), dtype=np.float32)
        if self.mode == "ambush":
            for k in range(3):
                cyc = (t * 1.7 + k * 0.333) % 1.0
                al = math.sin(math.pi * cyc) * 0.88
                x0, y0 = int(self.w * (0.20 + 0.08 * k)), int(self.h * (0.42 + 0.05 * k))
                x1, y1 = int(x0 + self.w * 0.56 * cyc), int(y0 + self.h * 0.24 * cyc)
                cv2.line(glow, (x0, y0), (x1, y1), (225 * al, 255 * al, 148 * al), 9, cv2.LINE_AA)
                cv2.line(core, (x0, y0), (x1, y1), (248 * al, 255 * al, 240 * al), 2, cv2.LINE_AA)
        elif self.mode == "stealth":
            for k in range(3):
                cyc = (t * 1.9 + k * 0.333) % 1.0
                al = math.sin(math.pi * cyc) * 0.88
                cx = int(self.w * (0.24 + 0.52 * cyc))
                cy = int(self.h * (0.50 + 0.06 * math.sin(math.pi * cyc * 2.0 + k)))
                cv2.ellipse(glow, (cx, cy), (int(self.w * 0.24), int(self.h * 0.06)), -12 + k * 10, 0, 220, (238 * al, 255 * al, 152 * al), 9, cv2.LINE_AA)
                cv2.ellipse(core, (cx, cy), (int(self.w * 0.24), int(self.h * 0.06)), -12 + k * 10, 0, 220, (248 * al, 255 * al, 246 * al), 2, cv2.LINE_AA)
        elif self.mode == "pull":
            cx, cy = int(self.w * 0.50), int(self.h * 0.56)
            for k in range(3):
                cyc = (t * 1.8 + k * 0.333) % 1.0
                al = math.sin(math.pi * cyc) * 0.92
                rx, ry = int(self.w * (0.40 - 0.30 * cyc)), int(self.h * (0.18 - 0.10 * cyc))
                cv2.ellipse(glow, (cx, cy), (max(12, rx), max(8, ry)), 0, 0, 360, (228 * al, 255 * al, 146 * al), 11, cv2.LINE_AA)
                cv2.ellipse(core, (cx, cy), (max(12, rx), max(8, ry)), 0, 0, 360, (248 * al, 255 * al, 242 * al), 3, cv2.LINE_AA)
        elif self.mode == "impact":
            cx, cy = int(self.w * 0.50), int(self.h * 0.54)
            for k in range(4):
                cyc = (t * 1.85 + k * 0.25) % 1.0
                al = math.sin(math.pi * cyc) * 0.92
                rx, ry = int(self.w * (0.14 + 0.42 * cyc)), int(self.h * (0.08 + 0.24 * cyc))
                col = (232 * al, 255 * al, 152 * al) if k % 2 == 0 else (142 * al, 244 * al, 255 * al)
                cv2.ellipse(glow, (cx, cy), (rx, ry), 0, 0, 360, col, 11, cv2.LINE_AA)
                cv2.ellipse(core, (cx, cy), (rx, ry), 0, 0, 360, (248 * al, 255 * al, 248 * al), 3, cv2.LINE_AA)
        for i in range(self.n):
            cyc = (t * 1.15 + self.ph[i]) % 1.0
            al = math.sin(math.pi * cyc) * 0.84
            px = int((self.xs[i] + 48.0 * math.sin(t * 1.7 + i)) % self.w)
            py = int((self.ys[i] - 88.0 * cyc) % self.h)
            col = (234 * al, 255 * al, 156 * al) if i % 2 == 0 else (148 * al, 244 * al, 255 * al)
            cv2.circle(glow, (px, py), 4, col, -1, cv2.LINE_AA)
            cv2.circle(core, (px, py), 2, (248 * al, 255 * al, 248 * al), -1, cv2.LINE_AA)
        return np.clip(bgr.astype(np.float32) + cv2.GaussianBlur(glow, (0, 0), 8.5) * 0.68 + cv2.GaussianBlur(core, (0, 0), 1.5) * 0.88, 0, 255).astype(np.uint8)


def _wrap(draw: ImageDraw.ImageDraw, text: str, font, max_w: int, stroke: int = 4) -> list[str]:
    lines, cur = [], []
    for word in text.split():
        trial = " ".join(cur + [word])
        bb = draw.textbbox((0, 0), trial, font=font, stroke_width=stroke)
        if bb[2] - bb[0] <= max_w or not cur:
            cur.append(word)
        else:
            lines.append(" ".join(cur))
            cur = [word]
    if cur:
        lines.append(" ".join(cur))
    return lines


def _blend_trans(prev_fr: np.ndarray, curr_fr: np.ndarray, ttype: str, p: float, w: int, h: int) -> np.ndarray:
    sp = _smoothstep(p)
    if ttype == "dissolve":
        return cv2.addWeighted(prev_fr, 1.0 - sp, curr_fr, sp, 0)
    if ttype in ("whip_pan_right", "whip_pan_left"):
        sh = int(w * sp)
        out = np.zeros_like(curr_fr)
        if ttype == "whip_pan_right":
            if sh < w:
                out[:, : w - sh] = prev_fr[:, sh:]
            if sh > 0:
                out[:, w - sh :] = curr_fr[:, :sh]
        else:
            if sh > 0:
                out[:, :sh] = curr_fr[:, w - sh :]
            if sh < w:
                out[:, sh:] = prev_fr[:, : w - sh]
        return cv2.blur(out, (29, 1)) if 0.15 < sp < 0.85 else out
    if ttype == "luma_wipe":
        luma = cv2.cvtColor(prev_fr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        m = np.clip((sp * 1.35 - luma) * 4.0, 0.0, 1.0)[:, :, None]
        return np.clip(prev_fr * (1.0 - m) + curr_fr * m, 0, 255).astype(np.uint8)
    if ttype == "zoom_punch":
        sc = 1.0 + 0.16 * (1.0 - sp)
        nw, nh = int(w * sc), int(h * sc)
        zm = cv2.resize(curr_fr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        x0, y0 = (nw - w) // 2, (nh - h) // 2
        return zm[y0 : y0 + h, x0 : x0 + w]
    if ttype == "fade_white_soft":
        wf = np.full_like(curr_fr, (225, 255, 238))
        if sp < 0.35:
            return cv2.addWeighted(prev_fr, 1.0 - sp / 0.35, wf, sp / 0.35, 0)
        q = (sp - 0.35) / 0.65
        return cv2.addWeighted(wf, 1.0 - q, curr_fr, q, 0)
    return curr_fr


class _SceneLoader:
    def __init__(self, ep: Episode, sc: dict[str, Any], w: int, h: int):
        self.ep, self.sc, self.w, self.h = ep, sc, w, h
        self.id = sc["id"]
        self.start, self.end = float(sc["start"]), float(sc["end"])
        self.dur = self.end - self.start
        self.preset = sc.get("motion_preset", "static_hold")
        self.reframe_x = sc.get("reframe_x")  # Optional [x0, x1] in [0..1] for 16:9->9:16 dynamic focal tracking!
        self.reframe_delay = float(sc.get("reframe_delay", 0.0))  # Hold x0 until fraction p=delay, then glide to x1
        self.frames = self.img_big = self.img_blur = self.particles = self.meteors = None

    def _focal_x(self, p: float, default_x: float) -> float:
        if not self.reframe_x:
            return default_x
        x0, x1 = float(self.reframe_x[0]), float(self.reframe_x[1])
        if self.reframe_delay > 0.0:
            if p <= self.reframe_delay:
                return x0
            q = (p - self.reframe_delay) / max(1e-5, 1.0 - self.reframe_delay)
            return x0 + (x1 - x0) * _smoothstep(q)
        return x0 + (x1 - x0) * _smoothstep(p)

    def load(self):
        if self.sc.get("motion_level") == "D" and self.sc.get("video"):
            vp = self.ep.resolve_path(self.sc["video"])
            if vp.exists():
                cap = cv2.VideoCapture(str(vp))
                raw, max_f = [], self.sc.get("max_frame")
                while True:
                    ok, fr = cap.read()
                    if not ok or (max_f is not None and len(raw) >= int(max_f)):
                        break
                    # Keep full horizontal width when upscaling to vertical height so smart reframe_x can pan across entire 16:9 scene!
                    raw.append(_unsharp(_fit_height_or_cover(fr, self.w, self.h, 1.0), 0.30))
                cap.release()
                self.frames = raw
                return
        bgr = cv2.imread(str(self.ep.resolve_path(self.sc["image"])))
        extra = 1.44 if "zoomout" in self.preset else 1.12
        self.img_big = _fit_height_or_cover(bgr, self.w, self.h, extra)
        if self.preset == "rack_focus_drift":
            self.img_blur = cv2.GaussianBlur(self.img_big, (0, 0), 9.0)
            self.particles = ParticleField(self.w, self.h, 42, 10, "ember")
        elif self.preset == "pan_right_flashback":
            self.particles = ParticleField(self.w, self.h, 36, 20, "firefly")
        elif self.preset == "pan_down_flashback":
            self.particles = ParticleField(self.w, self.h, 32, 22, "ember")
        elif self.preset == "static_hold_light_sweep":
            self.particles = ParticleField(self.w, self.h, 16, 30, "violet_smoke")
        elif self.preset == "slow_pull_out_firelight":
            self.particles = ParticleField(self.w, self.h, 32, 50, "ember")
        elif self.preset == "slow_pull_out_ash":
            self.particles = ParticleField(self.w, self.h, 40, 100, "ash")
        elif self.preset == "starfall_summon_1080p":
            self.particles = ParticleField(self.w, self.h, 45, 90, "firefly")
            self.meteors = MeteorShowerField(self.w, self.h, 16, 91, 122.0)
        elif self.preset == "blade_storm_1080p":
            self.particles = ParticleField(self.w, self.h, 48, 207, "ember")
            self.meteors = BladeStormField(self.w, self.h, 14, 208)
        elif self.preset == "bullet_storm_1080p":
            self.particles = ParticleField(self.w, self.h, 46, 307, "ember")
            self.meteors = BulletStormField(self.w, self.h, 18, 308)
        elif self.preset == "holy_judgment_1080p":
            self.particles = ParticleField(self.w, self.h, 52, 407, "ember")
            self.meteors = HolyJudgmentField(self.w, self.h, 16, 408)
        elif self.preset == "sanctuary_bloom_1080p":
            self.particles = ParticleField(self.w, self.h, 54, 507, "firefly")
            self.meteors = SanctuaryBloomField(self.w, self.h, 26, 508)
        elif self.preset == "excalibur_summon_1080p":
            self.particles = ParticleField(self.w, self.h, 52, 607, "ember")
            self.meteors = ExcaliburGloryField(self.w, self.h, 18, 608)
        elif self.preset == "frost_axe_1080p":
            self.particles = ParticleField(self.w, self.h, 52, 707, "war_ash")
            self.meteors = FrostFireWrathField(self.w, self.h, 22, 708)
        elif self.preset == "floral_blade_1080p":
            self.particles = ParticleField(self.w, self.h, 48, 807, "ember")
            self.meteors = FloralBladeDanceField(self.w, self.h, 28, 808)
        elif self.preset == "embertrail_sweep_1080p":
            self.particles = ParticleField(self.w, self.h, 54, 907, "ember")
            self.meteors = EmbertrailSweepField(self.w, self.h, 26, 908)
        elif self.preset == "scatter_bolt_1080p":
            self.particles = ParticleField(self.w, self.h, 50, 1007, "ember")
            self.meteors = ScatterBoltStormField(self.w, self.h, 22, 1008)
        elif self.preset == "dual_rose_excalibur_1080p":
            self.particles = ParticleField(self.w, self.h, 56, 2027, "rose_petals")
            self.meteors = DualRoseExcaliburField(self.w, self.h, 34, 2028)
        elif self.preset == "snowstorm_pullout":
            self.particles = ParticleField(self.w, self.h, 75, 770, "snow")
        elif self.preset in ("cinematic_pan_left", "cinematic_pan_right", "slow_dolly_in", "slow_dolly_out"):
            pkind = self.sc.get("particles", "")
            if pkind:
                self.particles = ParticleField(self.w, self.h, 48, 300 + int(self.sc.get("index", 0)), pkind)
        elif self.preset == "dual_balance_1080p":
            self.particles = ParticleField(self.w, self.h, 54, 1107, "ember")
            self.meteors = DualBalanceSlashField(self.w, self.h, 24, 1108)
        elif self.preset == "mythic_schism_climax_1080p":
            self.particles = ParticleField(self.w, self.h, 58, 2029, "ember")
            self.meteors = MythicSchismClimaxField(self.w, self.h, 38, 2030)
        elif self.preset == "thunder_solar_chrono_1080p":
            self.particles = ParticleField(self.w, self.h, 46, 3320, "firefly")
            self.meteors = ThunderSolarChronoField(self.w, self.h, 38, 3321)
        elif self.preset == "holy_war_sanctuary_climax_1080p":
            self.particles = ParticleField(self.w, self.h, 56, 3322, "firefly")
            self.meteors = HolyWarSanctuaryClimaxField(self.w, self.h, 48, 3323)
        elif self.preset == "ai_i2v_holywar_impact":
            self.meteors = WhiteFlameCombatField(self.w, self.h, "purify", 3324)
        elif self.preset == "northern_frontline_clash_1080p":
            self.particles = ParticleField(self.w, self.h, 48, 3618, "ember")
            self.meteors = NorthernPassClashField(self.w, self.h, 40, 3619)
        elif self.preset == "abyssal_border_trap_1080p":
            self.particles = ParticleField(self.w, self.h, 44, 3620, "war_ash")
            self.meteors = AbyssalBorderTrapField(self.w, self.h, 38, 3620)
        elif self.preset == "border_breakout_climax_1080p":
            self.particles = ParticleField(self.w, self.h, 58, 3621, "ember")
            self.meteors = BorderBreakoutClimaxField(self.w, self.h, 48, 3622)
        elif self.preset == "marja_kriknak_crypt_1080p":
            self.particles = ParticleField(self.w, self.h, 46, 4115, "violet_smoke")
            self.meteors = MarjaKriknakCryptField(self.w, self.h, 44, 4116)
        elif self.preset == "mina_zip_chaos_1080p":
            self.particles = ParticleField(self.w, self.h, 48, 4117, "ember")
            self.meteors = MinaZipChaosField(self.w, self.h, 46, 4118)
        elif self.preset == "abyss_devourer_climax_1080p":
            self.particles = ParticleField(self.w, self.h, 54, 4119, "violet_smoke")
            self.meteors = AbyssDevourerClimaxField(self.w, self.h, 56, 4120)
        elif self.preset == "s2d_aftermath_zoomout":
            self.particles = ParticleField(self.w, self.h, 46, 4121, "war_ash")
            self.meteors = GluttonChainField(self.w, self.h, "aftermath", 4122)
        elif self.preset == "holy_spear_convergence_1080p":
            self.particles = ParticleField(self.w, self.h, 52, 1207, "ember")
            self.meteors = HolySpearConvergenceField(self.w, self.h, 24, 1208)
        elif self.preset == "immortal_steed_1080p":
            self.particles = ParticleField(self.w, self.h, 54, 1307, "ember")
            self.meteors = ImmortalDarkLordField(self.w, self.h, 24, 1308)
        elif self.preset == "shadow_swarm_1080p":
            self.particles = ParticleField(self.w, self.h, 24, 1407, "violet_smoke")
            self.meteors = ShadowSwarmWraithField(self.w, self.h, 28, 1408)
        elif self.preset == "soul_legion_1080p":
            self.particles = ParticleField(self.w, self.h, 30, 1507, "firefly")
            self.meteors = SoulLegionField(self.w, self.h, 30, 1508)
        elif self.preset == "cataclysm_array_1080p":
            self.particles = ParticleField(self.w, self.h, 48, 1607, "ember")
            self.meteors = DivineCataclysmField(self.w, self.h, 26, 1608)
        elif self.preset == "inferno_bats_1080p":
            self.particles = ParticleField(self.w, self.h, 26, 1707, "violet_smoke")
            self.meteors = InfernoBatsField(self.w, self.h, 24, 1708)
        elif self.preset == "purgatory_leap_1080p":
            self.particles = ParticleField(self.w, self.h, 54, 1807, "ember")
            self.meteors = PurgatoryLeapField(self.w, self.h, 28, 1808)
        elif self.preset == "magic_prison_1080p":
            self.particles = ParticleField(self.w, self.h, 28, 1907, "violet_smoke")
            self.meteors = MagicPrisonField(self.w, self.h, 24, 1908)
        elif self.preset == "thunderbird_summon_1080p":
            self.particles = ParticleField(self.w, self.h, 36, 2007, "firefly")
            self.meteors = ThunderbirdField(self.w, self.h, 42, 2008)
        elif self.preset == "thunder_aftermath_zoomout":
            self.particles = ParticleField(self.w, self.h, 38, 2011, "war_ash")
            self.meteors = ThunderCombatField(self.w, self.h, "aftermath", 2012)
        elif self.preset == "ai_i2v_thunder_cone":
            self.meteors = ThunderCombatField(self.w, self.h, "cone", 2051)
        elif self.preset == "ai_i2v_thunder_blink":
            self.meteors = ThunderCombatField(self.w, self.h, "blink", 2061)
        elif self.preset == "ai_i2v_thunderbird_impact":
            self.meteors = ThunderCombatField(self.w, self.h, "impact", 2071)
        elif self.preset == "solar_arrow_1080p":
            self.particles = ParticleField(self.w, self.h, 42, 2107, "firefly")
            self.meteors = SolarArrowField(self.w, self.h, 44, 2108)
        elif self.preset == "solar_aftermath_zoomout":
            self.particles = ParticleField(self.w, self.h, 36, 2111, "firefly")
            self.meteors = SolarCombatField(self.w, self.h, "aftermath", 2112)
        elif self.preset == "ai_i2v_solar_burst":
            self.meteors = SolarCombatField(self.w, self.h, "burst", 2151)
        elif self.preset == "ai_i2v_solar_rain":
            self.meteors = SolarCombatField(self.w, self.h, "rain", 2161)
        elif self.preset == "ai_i2v_solar_impact":
            self.meteors = SolarCombatField(self.w, self.h, "impact", 2171)
        elif self.preset == "chrono_vortex_1080p":
            self.particles = ParticleField(self.w, self.h, 42, 2207, "firefly")
            self.meteors = ChronoVortexField(self.w, self.h, 44, 2208)
        elif self.preset == "chrono_mortar_1080p":
            self.particles = ParticleField(self.w, self.h, 36, 2215, "firefly")
            self.meteors = ChronoCombatField(self.w, self.h, "mortar", 2216)
        elif self.preset == "chrono_slow_crush_1080p":
            self.particles = ParticleField(self.w, self.h, 34, 2217, "firefly")
            self.meteors = ChronoCombatField(self.w, self.h, "slow_crush", 2218)
        elif self.preset == "chrono_duo_dread_1080p":
            self.particles = ParticleField(self.w, self.h, 42, 2219, "firefly")
            self.meteors = ChronoCombatField(self.w, self.h, "duo_dread", 2220)
        elif self.preset == "chrono_aftermath_zoomout":
            self.particles = ParticleField(self.w, self.h, 36, 2211, "firefly")
            self.meteors = ChronoCombatField(self.w, self.h, "aftermath", 2212)
        elif self.preset == "ai_i2v_chrono_burst":
            self.meteors = ChronoCombatField(self.w, self.h, "burst", 2251)
        elif self.preset == "ai_i2v_chrono_glide":
            self.meteors = ChronoCombatField(self.w, self.h, "glide", 2255)
        elif self.preset == "ai_i2v_chrono_shield":
            self.meteors = ChronoCombatField(self.w, self.h, "shield", 2261)
        elif self.preset == "ai_i2v_chrono_impact":
            self.meteors = ChronoCombatField(self.w, self.h, "impact", 2271)
        elif self.preset == "archangel_judgment_1080p":
            self.particles = ParticleField(self.w, self.h, 44, 2307, "firefly")
            self.meteors = ArchangelJudgmentField(self.w, self.h, 44, 2308)
        elif self.preset == "archangel_aftermath_zoomout":
            self.particles = ParticleField(self.w, self.h, 38, 2311, "firefly")
            self.meteors = ArchangelCombatField(self.w, self.h, "aftermath", 2312)
        elif self.preset == "ai_i2v_archangel_path":
            self.meteors = ArchangelCombatField(self.w, self.h, "path", 2351)
        elif self.preset == "ai_i2v_archangel_wings":
            self.meteors = ArchangelCombatField(self.w, self.h, "wings", 2361)
        elif self.preset == "ai_i2v_archangel_impact":
            self.meteors = ArchangelCombatField(self.w, self.h, "impact", 2371)
        elif self.preset == "xeniel_splendor_1080p":
            self.particles = ParticleField(self.w, self.h, 44, 2407, "firefly")
            self.meteors = AngelicSplendorField(self.w, self.h, 44, 2408)
        elif self.preset == "xeniel_aftermath_zoomout":
            self.particles = ParticleField(self.w, self.h, 38, 2411, "firefly")
            self.meteors = DivineShieldCombatField(self.w, self.h, "aftermath", 2412)
        elif self.preset == "ai_i2v_xeniel_shield":
            self.meteors = DivineShieldCombatField(self.w, self.h, "shield", 2451)
        elif self.preset == "ai_i2v_xeniel_hammer":
            self.meteors = DivineShieldCombatField(self.w, self.h, "hammer", 2461)
        elif self.preset == "ai_i2v_xeniel_descent":
            self.meteors = DivineShieldCombatField(self.w, self.h, "descent", 2471)
        elif self.preset == "jinna_sanctum_1080p":
            self.particles = ParticleField(self.w, self.h, 44, 2507, "firefly")
            self.meteors = RelicSanctumField(self.w, self.h, 44, 2508)
        elif self.preset == "jinna_aftermath_zoomout":
            self.particles = ParticleField(self.w, self.h, 38, 2511, "firefly")
            self.meteors = ZenOrbCombatField(self.w, self.h, "aftermath", 2512)
        elif self.preset == "ai_i2v_jinna_beads":
            self.meteors = ZenOrbCombatField(self.w, self.h, "beads", 2551)
        elif self.preset == "ai_i2v_jinna_banish":
            self.meteors = ZenOrbCombatField(self.w, self.h, "banish", 2561)
        elif self.preset == "ai_i2v_jinna_vortex":
            self.meteors = ZenOrbCombatField(self.w, self.h, "vortex", 2571)
        elif self.preset == "ignis_holyflame_1080p":
            self.particles = ParticleField(self.w, self.h, 44, 2607, "firefly")
            self.meteors = HolyFlameArrayField(self.w, self.h, 46, 2608)
        elif self.preset == "ignis_aftermath_zoomout":
            self.particles = ParticleField(self.w, self.h, 38, 2611, "firefly")
            self.meteors = WhiteFlameCombatField(self.w, self.h, "aftermath", 2612)
        elif self.preset == "ai_i2v_ignis_fireball":
            self.meteors = WhiteFlameCombatField(self.w, self.h, "fireball", 2651)
        elif self.preset == "ai_i2v_ignis_rain":
            self.meteors = WhiteFlameCombatField(self.w, self.h, "rain", 2661)
        elif self.preset == "ai_i2v_ignis_purify":
            self.meteors = WhiteFlameCombatField(self.w, self.h, "purify", 2671)
        elif self.preset == "gildur_kingdom_1080p":
            self.particles = ParticleField(self.w, self.h, 44, 2707, "firefly")
            self.meteors = GoldenKingdomField(self.w, self.h, 48, 2708)
        elif self.preset == "gildur_aftermath_zoomout":
            self.particles = ParticleField(self.w, self.h, 42, 2711, "firefly")
            self.meteors = GoldenCombatField(self.w, self.h, "aftermath", 2712)
        elif self.preset == "ai_i2v_gildur_blast":
            self.meteors = GoldenCombatField(self.w, self.h, "blast", 2751)
        elif self.preset == "ai_i2v_gildur_punch":
            self.meteors = GoldenCombatField(self.w, self.h, "punch", 2761)
        elif self.preset == "ai_i2v_gildur_kingdom":
            self.meteors = GoldenCombatField(self.w, self.h, "kingdom", 2771)
        elif self.preset == "taara_steelbody_1080p":
            self.particles = ParticleField(self.w, self.h, 48, 2807, "ember")
            self.meteors = SteelBodyMoltenField(self.w, self.h, 52, 2808)
        elif self.preset == "taara_aftermath_zoomout":
            self.particles = ParticleField(self.w, self.h, 44, 2811, "ember")
            self.meteors = SteelBodyCombatField(self.w, self.h, "aftermath", 2812)
        elif self.preset == "ai_i2v_taara_leap":
            self.meteors = SteelBodyCombatField(self.w, self.h, "leap", 2851)
        elif self.preset == "ai_i2v_taara_whirlwind":
            self.meteors = SteelBodyCombatField(self.w, self.h, "whirlwind", 2861)
        elif self.preset == "ai_i2v_taara_rampage":
            self.meteors = SteelBodyCombatField(self.w, self.h, "rampage", 2871)
        elif self.preset == "ormarr_frenzy_1080p":
            self.particles = ParticleField(self.w, self.h, 46, 2907, "firefly")
            self.meteors = FrenzyWhirlwindField(self.w, self.h, 48, 2908)
        elif self.preset == "ormarr_aftermath_zoomout":
            self.particles = ParticleField(self.w, self.h, 42, 2911, "firefly")
            self.meteors = FrenzyCombatField(self.w, self.h, "aftermath", 2912)
        elif self.preset == "ai_i2v_ormarr_charge":
            self.meteors = FrenzyCombatField(self.w, self.h, "charge", 2951)
        elif self.preset == "ai_i2v_ormarr_slam":
            self.meteors = FrenzyCombatField(self.w, self.h, "slam", 2961)
        elif self.preset == "ai_i2v_ormarr_frenzy":
            self.meteors = FrenzyCombatField(self.w, self.h, "frenzy", 2971)
        elif self.preset == "preyta_plague_1080p":
            self.particles = ParticleField(self.w, self.h, 46, 3007, "firefly")
            self.meteors = PlagueSuperbugField(self.w, self.h, 52, 3008)
        elif self.preset == "preyta_aftermath_zoomout":
            self.particles = ParticleField(self.w, self.h, 42, 3011, "firefly")
            self.meteors = PlagueCombatField(self.w, self.h, "aftermath", 3012)
        elif self.preset == "ai_i2v_preyta_breath":
            self.meteors = PlagueCombatField(self.w, self.h, "breath", 3051)
        elif self.preset == "ai_i2v_preyta_bomb":
            self.meteors = PlagueCombatField(self.w, self.h, "bomb", 3061)
        elif self.preset == "ai_i2v_preyta_plague":
            self.meteors = PlagueCombatField(self.w, self.h, "plague", 3071)
        elif self.preset == "natalya_beam_1080p":
            self.particles = ParticleField(self.w, self.h, 48, 3107, "firefly")
            self.meteors = NetherLaserChargeField(self.w, self.h, 54, 3108)
        elif self.preset == "natalya_aftermath_zoomout":
            self.particles = ParticleField(self.w, self.h, 44, 3111, "firefly")
            self.meteors = NetherCombatField(self.w, self.h, "aftermath", 3112)
        elif self.preset == "ai_i2v_natalya_spirits":
            self.meteors = NetherCombatField(self.w, self.h, "spirits", 3151)
        elif self.preset == "ai_i2v_natalya_nova":
            self.meteors = NetherCombatField(self.w, self.h, "nova", 3161)
        elif self.preset == "ai_i2v_natalya_beam":
            self.meteors = NetherCombatField(self.w, self.h, "beam", 3171)
        elif self.preset == "omen_arena_1080p":
            self.particles = ParticleField(self.w, self.h, 48, 3207, "ember")
            self.meteors = DeathEmbraceField(self.w, self.h, 54, 3208)
        elif self.preset == "omen_aftermath_zoomout":
            self.particles = ParticleField(self.w, self.h, 44, 3211, "ember")
            self.meteors = AbyssalDuelField(self.w, self.h, "aftermath", 3212)
        elif self.preset == "ai_i2v_omen_beckon":
            self.meteors = AbyssalDuelField(self.w, self.h, "beckon", 3251)
        elif self.preset == "ai_i2v_omen_parry":
            self.meteors = AbyssalDuelField(self.w, self.h, "parry", 3261)
        elif self.preset == "ai_i2v_omen_execute":
            self.meteors = AbyssalDuelField(self.w, self.h, "execute", 3271)
        elif self.preset == "zephys_skystrike_1080p":
            self.particles = ParticleField(self.w, self.h, 48, 3307, "spark")
            self.meteors = DoomspearSkyField(self.w, self.h, 54, 3308)
        elif self.preset == "zephys_aftermath_zoomout":
            self.particles = ParticleField(self.w, self.h, 44, 3311, "spark")
            self.meteors = DoomspearCombatField(self.w, self.h, "aftermath", 3312)
        elif self.preset == "ai_i2v_zephys_dash":
            self.meteors = DoomspearCombatField(self.w, self.h, "dash", 3351)
        elif self.preset == "ai_i2v_zephys_flurry":
            self.meteors = DoomspearCombatField(self.w, self.h, "flurry", 3361)
        elif self.preset == "ai_i2v_zephys_skystrike":
            self.meteors = DoomspearCombatField(self.w, self.h, "skystrike", 3371)
        elif self.preset == "enzo_execution_1080p":
            self.particles = ParticleField(self.w, self.h, 48, 3407, "ember")
            self.meteors = ExecutionChainField(self.w, self.h, 54, 3408)
        elif self.preset == "enzo_aftermath_zoomout":
            self.particles = ParticleField(self.w, self.h, 44, 3411, "ember")
            self.meteors = JudgmentReapCombatField(self.w, self.h, "aftermath", 3412)
        elif self.preset == "ai_i2v_enzo_hook":
            self.meteors = JudgmentReapCombatField(self.w, self.h, "hook", 3451)
        elif self.preset == "ai_i2v_enzo_pursuit":
            self.meteors = JudgmentReapCombatField(self.w, self.h, "pursuit", 3461)
        elif self.preset == "ai_i2v_enzo_execute":
            self.meteors = JudgmentReapCombatField(self.w, self.h, "execute", 3471)
        elif self.preset == "raz_flurry_1080p":
            self.particles = ParticleField(self.w, self.h, 52, 3507, "ember")
            self.meteors = InfernoFistChargeField(self.w, self.h, 56, 3508)
        elif self.preset == "raz_aftermath_zoomout":
            self.particles = ParticleField(self.w, self.h, 46, 3511, "ember")
            self.meteors = BlazingFistCombatField(self.w, self.h, "aftermath", 3512)
        elif self.preset == "ai_i2v_raz_vacuum":
            self.meteors = BlazingFistCombatField(self.w, self.h, "vacuum", 3551)
        elif self.preset == "ai_i2v_raz_uppercut":
            self.meteors = BlazingFistCombatField(self.w, self.h, "uppercut", 3561)
        elif self.preset == "ai_i2v_raz_flurry":
            self.meteors = BlazingFistCombatField(self.w, self.h, "flurry", 3571)
        elif self.preset == "kriknak_drone_drop_1080p":
            self.particles = ParticleField(self.w, self.h, 46, 3607, "violet_smoke")
            self.meteors = DroneDropField(self.w, self.h, 52, 3608)
        elif self.preset == "kriknak_aftermath_zoomout":
            self.particles = ParticleField(self.w, self.h, 42, 3611, "violet_smoke")
            self.meteors = BeetleCombatField(self.w, self.h, "aftermath", 3612)
        elif self.preset == "ai_i2v_kriknak_larva":
            self.meteors = BeetleCombatField(self.w, self.h, "larva", 3651)
        elif self.preset == "ai_i2v_kriknak_charge":
            self.meteors = BeetleCombatField(self.w, self.h, "charge", 3661)
        elif self.preset == "ai_i2v_kriknak_dive":
            self.meteors = BeetleCombatField(self.w, self.h, "dive", 3671)
        elif self.preset == "mganga_detonation_1080p":
            self.particles = ParticleField(self.w, self.h, 46, 3707, "violet_smoke")
            self.meteors = DetonationVortexField(self.w, self.h, 52, 3708)
        elif self.preset == "mganga_aftermath_zoomout":
            self.particles = ParticleField(self.w, self.h, 42, 3711, "violet_smoke")
            self.meteors = VoodooCombatField(self.w, self.h, "aftermath", 3712)
        elif self.preset == "ai_i2v_mganga_toxic":
            self.meteors = VoodooCombatField(self.w, self.h, "toxic", 3751)
        elif self.preset == "ai_i2v_mganga_wave":
            self.meteors = VoodooCombatField(self.w, self.h, "wave", 3761)
        elif self.preset == "ai_i2v_mganga_burst":
            self.meteors = VoodooCombatField(self.w, self.h, "burst", 3771)
        elif self.preset == "mina_dominion_1080p":
            self.particles = ParticleField(self.w, self.h, 46, 3807, "violet_smoke")
            self.meteors = DarkDominionField(self.w, self.h, 52, 3808)
        elif self.preset == "mina_aftermath_zoomout":
            self.particles = ParticleField(self.w, self.h, 42, 3811, "war_ash")
            self.meteors = ReaperScytheField(self.w, self.h, "aftermath", 3812)
        elif self.preset == "ai_i2v_mina_whirl":
            self.meteors = ReaperScytheField(self.w, self.h, "whirl", 3851)
        elif self.preset == "ai_i2v_mina_hook":
            self.meteors = ReaperScytheField(self.w, self.h, "hook", 3861)
        elif self.preset == "ai_i2v_mina_reap":
            self.meteors = ReaperScytheField(self.w, self.h, "reap", 3871)
        elif self.preset == "zip_bloat_1080p":
            self.particles = ParticleField(self.w, self.h, 46, 3907, "firefly")
            self.meteors = ZipBloatVortexField(self.w, self.h, 52, 3908)
        elif self.preset == "zip_aftermath_zoomout":
            self.particles = ParticleField(self.w, self.h, 42, 3911, "violet_smoke")
            self.meteors = ZipChaosField(self.w, self.h, "aftermath", 3912)
        elif self.preset == "ai_i2v_zip_hex":
            self.meteors = ZipChaosField(self.w, self.h, "hex", 3951)
        elif self.preset == "ai_i2v_zip_gobble":
            self.meteors = ZipChaosField(self.w, self.h, "gobble", 3961)
        elif self.preset == "ai_i2v_zip_roll":
            self.meteors = ZipChaosField(self.w, self.h, "roll", 3971)
        elif self.preset == "grakk_devour_1080p":
            self.particles = ParticleField(self.w, self.h, 48, 4007, "violet_smoke")
            self.meteors = SoulDevourerField(self.w, self.h, 54, 4008)
        elif self.preset == "grakk_aftermath_zoomout":
            self.particles = ParticleField(self.w, self.h, 44, 4011, "war_ash")
            self.meteors = GluttonChainField(self.w, self.h, "aftermath", 4012)
        elif self.preset == "ai_i2v_grakk_quake":
            self.meteors = GluttonChainField(self.w, self.h, "quake", 4051)
        elif self.preset == "ai_i2v_grakk_hook":
            self.meteors = GluttonChainField(self.w, self.h, "hook", 4061)
        elif self.preset == "ai_i2v_grakk_devour":
            self.meteors = GluttonChainField(self.w, self.h, "devour", 4071)
        elif self.preset == "chaos_arrow_summon_1080p":
            self.particles = ParticleField(self.w, self.h, 48, 4107, "firefly")
            self.meteors = ChaosArrowSummonField(self.w, self.h, 52, 4108)
        elif self.preset == "telannas_aftermath_zoomout":
            self.particles = ParticleField(self.w, self.h, 46, 4111, "firefly")
            self.meteors = MorningStarArrowField(self.w, self.h, "aftermath", 4112)
        elif self.preset == "ai_i2v_telannas_eagle":
            self.meteors = MorningStarArrowField(self.w, self.h, "eagle", 4151)
        elif self.preset == "ai_i2v_telannas_penetrate":
            self.meteors = MorningStarArrowField(self.w, self.h, "penetrate", 4161)
        elif self.preset == "ai_i2v_chaos_arrow_impact":
            self.meteors = MorningStarArrowField(self.w, self.h, "impact", 4171)
        elif self.preset == "wind_blade_aerial_1080p":
            self.particles = ParticleField(self.w, self.h, 46, 4204, "firefly")
            self.meteors = WindBladeGaleField(self.w, self.h, "aerial", 4205)
        elif self.preset == "tempest_hurricane_summon_1080p":
            self.particles = ParticleField(self.w, self.h, 52, 4207, "firefly")
            self.meteors = TempestHurricaneSummonField(self.w, self.h, 58, 4208)
        elif self.preset == "zill_aftermath_zoomout":
            self.particles = ParticleField(self.w, self.h, 44, 4211, "firefly")
            self.meteors = WindBladeGaleField(self.w, self.h, "aftermath", 4212)
        elif self.preset == "ai_i2v_zill_windshift":
            self.meteors = WindBladeGaleField(self.w, self.h, "windshift", 4251)
        elif self.preset == "ai_i2v_zill_elemental":
            self.meteors = WindBladeGaleField(self.w, self.h, "elemental", 4261)
        elif self.preset == "ai_i2v_zill_tornado_impact":
            self.meteors = WindBladeGaleField(self.w, self.h, "impact", 4271)
        elif self.preset == "earth_bastion_protect_1080p":
            self.particles = ParticleField(self.w, self.h, 44, 4304, "ember")
            self.meteors = TectonicBastionField(self.w, self.h, "protect", 4305)
        elif self.preset == "earth_splitter_summon_1080p":
            self.particles = ParticleField(self.w, self.h, 54, 4307, "ember")
            self.meteors = EarthSplitterSummonField(self.w, self.h, 56, 4308)
        elif self.preset == "lumburr_aftermath_zoomout":
            self.particles = ParticleField(self.w, self.h, 42, 4311, "firefly")
            self.meteors = TectonicBastionField(self.w, self.h, "aftermath", 4312)
        elif self.preset == "ai_i2v_lumburr_shatter":
            self.meteors = TectonicBastionField(self.w, self.h, "shatter", 4351)
        elif self.preset == "ai_i2v_lumburr_rampage":
            self.meteors = TectonicBastionField(self.w, self.h, "rampage", 4361)
        elif self.preset == "ai_i2v_lumburr_quake_impact":
            self.meteors = TectonicBastionField(self.w, self.h, "impact", 4371)
        elif self.preset == "spirit_mark_volley_1080p":
            self.particles = ParticleField(self.w, self.h, 44, 4404, "firefly")
            self.meteors = SpiritButterflyField(self.w, self.h, "volley", 4405)
        elif self.preset == "cocoon_break_summon_1080p":
            self.particles = ParticleField(self.w, self.h, 52, 4407, "firefly")
            self.meteors = CocoonBreakSummonField(self.w, self.h, 58, 4408)
        elif self.preset == "elandorr_aftermath_zoomout":
            self.particles = ParticleField(self.w, self.h, 46, 4411, "firefly")
            self.meteors = SpiritButterflyField(self.w, self.h, "aftermath", 4412)
        elif self.preset == "ai_i2v_elandorr_butterfly":
            self.meteors = SpiritButterflyField(self.w, self.h, "butterfly", 4451)
        elif self.preset == "ai_i2v_elandorr_dance":
            self.meteors = SpiritButterflyField(self.w, self.h, "dance", 4461)
        elif self.preset == "ai_i2v_elandorr_cocoon_impact":
            self.meteors = SpiritButterflyField(self.w, self.h, "impact", 4471)
        elif self.preset == "verno_thorns_surge_1080p":
            self.particles = ParticleField(self.w, self.h, 44, 4504, "firefly")
            self.meteors = VernoThornsField(self.w, self.h, "thorns", 4505)
        elif self.preset == "natures_realm_summon_1080p":
            self.particles = ParticleField(self.w, self.h, 54, 4507, "firefly")
            self.meteors = NaturesRealmSeedField(self.w, self.h, 56, 4508)
        elif self.preset == "verno_aftermath_zoomout":
            self.particles = ParticleField(self.w, self.h, 48, 4511, "firefly")
            self.meteors = VernoThornsField(self.w, self.h, "aftermath", 4512)
        elif self.preset == "ai_i2v_ybneth_rush":
            self.meteors = VernoThornsField(self.w, self.h, "rush", 4551)
        elif self.preset == "ai_i2v_ybneth_clap":
            self.meteors = VernoThornsField(self.w, self.h, "clap", 4561)
        elif self.preset == "ai_i2v_ybneth_seeds_impact":
            self.meteors = VernoThornsField(self.w, self.h, "impact", 4571)
        elif self.preset == "baldum_fortitude_charge_1080p":
            self.particles = ParticleField(self.w, self.h, 44, 4604, "ember")
            self.meteors = CentaurQuakeField(self.w, self.h, "fortitude", 4605)
        elif self.preset == "wild_prison_summon_1080p":
            self.particles = ParticleField(self.w, self.h, 52, 4607, "firefly")
            self.meteors = WildPrisonTotemField(self.w, self.h, 54, 4608)
        elif self.preset == "baldum_aftermath_zoomout":
            self.particles = ParticleField(self.w, self.h, 46, 4611, "firefly")
            self.meteors = CentaurQuakeField(self.w, self.h, "aftermath", 4612)
        elif self.preset == "ai_i2v_baldum_toss":
            self.meteors = CentaurQuakeField(self.w, self.h, "toss", 4651)
        elif self.preset == "ai_i2v_baldum_stomp":
            self.meteors = CentaurQuakeField(self.w, self.h, "stomp", 4661)
        elif self.preset == "ai_i2v_baldum_prison_impact":
            self.meteors = CentaurQuakeField(self.w, self.h, "impact", 4671)
        elif self.preset == "krizzix_ambush_bolt_1080p":
            self.particles = ParticleField(self.w, self.h, 44, 4704, "firefly")
            self.meteors = ChameleonStealthField(self.w, self.h, "ambush", 4705)
        elif self.preset == "camo_smoke_summon_1080p":
            self.particles = ParticleField(self.w, self.h, 52, 4707, "firefly")
            self.meteors = CamoSmokeRealmField(self.w, self.h, 54, 4708)
        elif self.preset == "krizzix_aftermath_zoomout":
            self.particles = ParticleField(self.w, self.h, 46, 4711, "firefly")
            self.meteors = ChameleonStealthField(self.w, self.h, "aftermath", 4712)
        elif self.preset == "ai_i2v_krizzix_stealth":
            self.meteors = ChameleonStealthField(self.w, self.h, "stealth", 4751)
        elif self.preset == "ai_i2v_krizzix_pull":
            self.meteors = ChameleonStealthField(self.w, self.h, "pull", 4761)
        elif self.preset == "ai_i2v_krizzix_vanish_impact":
            self.meteors = ChameleonStealthField(self.w, self.h, "impact", 4771)
        elif self.preset == "lokheim_veera_reveal_1080p":
            self.particles = ParticleField(self.w, self.h, 36, 209, "ember")
            self.meteors = ParticleField(self.w, self.h, 18, 210, "violet_smoke")
        elif self.preset == "battlefield_epic_zoomout":
            self.particles = ParticleField(self.w, self.h, 52, 95, "ember")
            self.meteors = MeteorShowerField(self.w, self.h, 22, 96, 118.0)
        elif self.preset == "battlefield_breakout_zoomout":
            self.particles = ParticleField(self.w, self.h, 64, 211, "ember")
            self.meteors = ParticleField(self.w, self.h, 36, 212, "war_ash")
        elif self.sc.get("beat_type") == "ending":
            base = _fit_height_or_cover(bgr, self.w, self.h, 1.0)
            self.img_big = (cv2.GaussianBlur(_crop_cam(base, self.w, self.h, 1.0, 0.5, 0.5), (0, 0), 18.0).astype(np.float32) * 0.36).astype(np.uint8)

    def unload(self):
        self.frames = self.img_big = self.img_blur = self.particles = self.meteors = None

    def render(self, t_rel: float) -> np.ndarray:
        p = max(0.0, min(1.0, t_rel / max(self.dur, 1e-6)))
        sp = _smoothstep(p)
        if self.frames is not None:
            fpos = p * (len(self.frames) - 1)
            i0, i1 = int(math.floor(fpos)), min(len(self.frames) - 1, int(math.floor(fpos)) + 1)
            a = fpos - i0
            raw_fr = self.frames[i0] if (a < 1e-3 or i0 == i1) else cv2.addWeighted(self.frames[i0], 1.0 - a, self.frames[i1], a, 0)
            px = self._focal_x(p, 0.5)
            fr = _crop_cam(raw_fr, self.w, self.h, 1.0, px, 0.5)
            if self.preset == "ai_i2v_impact" and 0.85 <= t_rel <= 1.45:
                fr = _chromatic_shake(fr, self.w, self.h, math.sin(math.pi * (t_rel - 0.85) / 0.60), t_rel)
            elif self.preset == "ai_i2v_thunder_cone":
                if self.meteors is not None:
                    fr = self.meteors.draw(fr, t_rel)
                if 0.35 <= t_rel <= 1.05:
                    fr = _chromatic_shake(fr, self.w, self.h, math.sin(math.pi * (t_rel - 0.35) / 0.70) * 1.15, t_rel)
                if 0.38 <= t_rel <= 0.62:
                    fl = math.sin(math.pi * (t_rel - 0.38) / 0.24) * 0.28
                    fr = cv2.addWeighted(fr, 1.0 - fl, np.full_like(fr, (255, 228, 130)), fl, 0)
            elif self.preset == "ai_i2v_thunder_blink":
                if self.meteors is not None:
                    fr = self.meteors.draw(fr, t_rel)
                if 0.25 <= t_rel <= 0.95:
                    fr = _chromatic_shake(fr, self.w, self.h, math.sin(math.pi * (t_rel - 0.25) / 0.70) * 1.25, t_rel)
                if 0.28 <= t_rel <= 0.56:
                    fl = math.sin(math.pi * (t_rel - 0.28) / 0.28) * 0.30
                    fr = cv2.addWeighted(fr, 1.0 - fl, np.full_like(fr, (255, 232, 145)), fl, 0)
            elif self.preset in ("ai_i2v_solar_burst", "ai_i2v_solar_rain", "ai_i2v_chrono_burst", "ai_i2v_chrono_glide", "ai_i2v_chrono_shield", "ai_i2v_archangel_path", "ai_i2v_archangel_wings", "ai_i2v_xeniel_shield", "ai_i2v_xeniel_hammer", "ai_i2v_jinna_beads", "ai_i2v_jinna_banish", "ai_i2v_ignis_fireball", "ai_i2v_ignis_rain", "ai_i2v_gildur_blast", "ai_i2v_gildur_punch", "ai_i2v_taara_leap", "ai_i2v_taara_whirlwind", "ai_i2v_ormarr_charge", "ai_i2v_ormarr_slam", "ai_i2v_preyta_breath", "ai_i2v_preyta_bomb", "ai_i2v_natalya_spirits", "ai_i2v_natalya_nova", "ai_i2v_omen_beckon", "ai_i2v_omen_parry", "ai_i2v_zephys_dash", "ai_i2v_zephys_flurry", "ai_i2v_enzo_hook", "ai_i2v_enzo_pursuit", "ai_i2v_raz_vacuum", "ai_i2v_raz_uppercut", "ai_i2v_kriknak_larva", "ai_i2v_kriknak_charge", "ai_i2v_mganga_toxic", "ai_i2v_mganga_wave", "ai_i2v_mina_whirl", "ai_i2v_mina_hook", "ai_i2v_zip_hex", "ai_i2v_zip_gobble", "ai_i2v_grakk_quake", "ai_i2v_grakk_hook", "ai_i2v_telannas_eagle", "ai_i2v_telannas_penetrate", "ai_i2v_zill_windshift", "ai_i2v_zill_elemental", "ai_i2v_lumburr_shatter", "ai_i2v_lumburr_rampage", "ai_i2v_elandorr_butterfly", "ai_i2v_elandorr_dance", "ai_i2v_ybneth_rush", "ai_i2v_ybneth_clap", "ai_i2v_baldum_toss", "ai_i2v_baldum_stomp", "ai_i2v_krizzix_stealth", "ai_i2v_krizzix_pull"):
                if self.meteors is not None:
                    fr = self.meteors.draw(fr, t_rel)
                if 0.30 <= t_rel <= 1.00:
                    fr = _chromatic_shake(fr, self.w, self.h, math.sin(math.pi * (t_rel - 0.30) / 0.70) * 1.25, t_rel)
                if 0.32 <= t_rel <= 0.58:
                    fl = math.sin(math.pi * (t_rel - 0.32) / 0.26) * 0.26
                    fb = (224, 255, 152) if "krizzix" in self.preset else ((146, 224, 255) if "baldum" in self.preset else ((142, 255, 184) if "ybneth" in self.preset else ((255, 240, 152) if "elandorr" in self.preset else ((96, 206, 255) if "lumburr" in self.preset else ((224, 255, 168) if "zill" in self.preset else ((148, 238, 255) if "telannas" in self.preset else ((138, 255, 134) if "grakk" in self.preset else ((255, 224, 96) if "zip" in self.preset else ((108, 92, 255) if "mina" in self.preset else ((118, 255, 108) if ("kriknak" in self.preset or "mganga" in self.preset) else ((68, 152, 255) if "raz" in self.preset else ((118, 198, 255) if "enzo" in self.preset else ((255, 168, 132) if "zephys" in self.preset else ((78, 86, 255) if "omen" in self.preset else ((95, 255, 122) if ("preyta" in self.preset or "natalya" in self.preset) else ((78, 198, 255) if "ormarr" in self.preset else ((52, 132, 255) if "taara" in self.preset else ((95, 218, 255) if "gildur" in self.preset else ((242, 248, 255) if "ignis" in self.preset else ((235, 240, 155) if "chrono" in self.preset else ((220, 245, 255) if "archangel" in self.preset else ((170, 232, 255) if "xeniel" in self.preset else ((145, 224, 255) if "jinna" in self.preset else (135, 224, 255))))))))))))))))))))))))
                    fr = cv2.addWeighted(fr, 1.0 - fl, np.full_like(fr, fb), fl, 0)
            elif self.preset in ("ai_i2v_meteor_impact", "ai_i2v_blade_impact", "ai_i2v_silver_impact", "ai_i2v_holy_impact", "ai_i2v_sanctuary_impact", "ai_i2v_excalibur_impact", "ai_i2v_frost_impact", "ai_i2v_floral_impact", "ai_i2v_embertrail_impact", "ai_i2v_scatter_impact", "ai_i2v_dual_rose_impact", "ai_i2v_schism_impact", "ai_i2v_holywar_impact", "ai_i2v_dual_impact", "ai_i2v_spear_impact", "ai_i2v_abyss_impact", "ai_i2v_wraith_impact", "ai_i2v_soul_impact", "ai_i2v_cataclysm_impact", "ai_i2v_inferno_impact", "ai_i2v_purgatory_impact", "ai_i2v_prison_impact", "ai_i2v_thunderbird_impact", "ai_i2v_solar_impact", "ai_i2v_chrono_impact", "ai_i2v_archangel_impact", "ai_i2v_xeniel_descent", "ai_i2v_jinna_vortex", "ai_i2v_ignis_purify", "ai_i2v_gildur_kingdom", "ai_i2v_taara_rampage", "ai_i2v_ormarr_frenzy", "ai_i2v_preyta_plague", "ai_i2v_natalya_beam", "ai_i2v_omen_execute", "ai_i2v_zephys_skystrike", "ai_i2v_enzo_execute", "ai_i2v_raz_flurry", "ai_i2v_kriknak_dive", "ai_i2v_mganga_burst", "ai_i2v_mina_reap", "ai_i2v_zip_roll", "ai_i2v_grakk_devour", "ai_i2v_chaos_arrow_impact", "ai_i2v_zill_tornado_impact", "ai_i2v_lumburr_quake_impact", "ai_i2v_elandorr_cocoon_impact", "ai_i2v_ybneth_seeds_impact", "ai_i2v_baldum_prison_impact", "ai_i2v_krizzix_vanish_impact"):
                if self.preset in ("ai_i2v_thunderbird_impact", "ai_i2v_solar_impact", "ai_i2v_chrono_impact", "ai_i2v_archangel_impact", "ai_i2v_xeniel_descent", "ai_i2v_jinna_vortex", "ai_i2v_ignis_purify", "ai_i2v_gildur_kingdom", "ai_i2v_taara_rampage", "ai_i2v_ormarr_frenzy", "ai_i2v_preyta_plague", "ai_i2v_natalya_beam", "ai_i2v_omen_execute", "ai_i2v_zephys_skystrike", "ai_i2v_enzo_execute", "ai_i2v_raz_flurry", "ai_i2v_kriknak_dive", "ai_i2v_mganga_burst", "ai_i2v_mina_reap", "ai_i2v_zip_roll", "ai_i2v_grakk_devour", "ai_i2v_chaos_arrow_impact", "ai_i2v_zill_tornado_impact", "ai_i2v_lumburr_quake_impact", "ai_i2v_elandorr_cocoon_impact", "ai_i2v_ybneth_seeds_impact", "ai_i2v_baldum_prison_impact", "ai_i2v_krizzix_vanish_impact", "ai_i2v_holywar_impact") and self.meteors is not None:
                    fr = self.meteors.draw(fr, t_rel)
                if 0.20 <= t_rel <= 1.15:
                    sh_mul = 1.48 if self.preset in ("ai_i2v_thunderbird_impact", "ai_i2v_solar_impact", "ai_i2v_chrono_impact", "ai_i2v_archangel_impact", "ai_i2v_xeniel_descent", "ai_i2v_jinna_vortex", "ai_i2v_ignis_purify", "ai_i2v_gildur_kingdom", "ai_i2v_taara_rampage", "ai_i2v_ormarr_frenzy", "ai_i2v_preyta_plague", "ai_i2v_natalya_beam", "ai_i2v_omen_execute", "ai_i2v_zephys_skystrike", "ai_i2v_enzo_execute", "ai_i2v_raz_flurry", "ai_i2v_kriknak_dive", "ai_i2v_mganga_burst", "ai_i2v_mina_reap", "ai_i2v_zip_roll", "ai_i2v_grakk_devour", "ai_i2v_chaos_arrow_impact", "ai_i2v_zill_tornado_impact", "ai_i2v_lumburr_quake_impact", "ai_i2v_elandorr_cocoon_impact", "ai_i2v_ybneth_seeds_impact", "ai_i2v_baldum_prison_impact", "ai_i2v_krizzix_vanish_impact", "ai_i2v_holywar_impact") else 1.25
                    fr = _chromatic_shake(fr, self.w, self.h, math.sin(math.pi * (t_rel - 0.20) / 0.95) * sh_mul, t_rel)
                if self.preset in ("ai_i2v_thunderbird_impact", "ai_i2v_solar_impact", "ai_i2v_chrono_impact", "ai_i2v_archangel_impact", "ai_i2v_xeniel_descent", "ai_i2v_jinna_vortex", "ai_i2v_ignis_purify", "ai_i2v_gildur_kingdom", "ai_i2v_taara_rampage", "ai_i2v_ormarr_frenzy", "ai_i2v_preyta_plague", "ai_i2v_natalya_beam", "ai_i2v_omen_execute", "ai_i2v_zephys_skystrike", "ai_i2v_enzo_execute", "ai_i2v_raz_flurry", "ai_i2v_kriknak_dive", "ai_i2v_mganga_burst", "ai_i2v_mina_reap", "ai_i2v_zip_roll", "ai_i2v_grakk_devour", "ai_i2v_chaos_arrow_impact", "ai_i2v_zill_tornado_impact", "ai_i2v_lumburr_quake_impact", "ai_i2v_elandorr_cocoon_impact", "ai_i2v_ybneth_seeds_impact", "ai_i2v_baldum_prison_impact", "ai_i2v_krizzix_vanish_impact", "ai_i2v_holywar_impact") and 1.75 <= t_rel <= 2.35:
                    fr = _chromatic_shake(fr, self.w, self.h, math.sin(math.pi * (t_rel - 1.75) / 0.60) * 0.95, t_rel)
                if 0.28 <= t_rel <= 0.58:
                    fl = math.sin(math.pi * (t_rel - 0.28) / 0.30) * 0.44
                    if self.preset == "ai_i2v_blade_impact":
                        flash_bgr = (225, 195, 255)
                    elif self.preset == "ai_i2v_silver_impact":
                        flash_bgr = (255, 240, 205)
                    elif self.preset == "ai_i2v_holy_impact":
                        flash_bgr = (175, 238, 255)
                    elif self.preset == "ai_i2v_sanctuary_impact":
                        flash_bgr = (195, 255, 220)
                    elif self.preset == "ai_i2v_excalibur_impact":
                        flash_bgr = (255, 226, 155)
                    elif self.preset == "ai_i2v_frost_impact":
                        flash_bgr = (255, 205, 190)
                    elif self.preset == "ai_i2v_floral_impact":
                        flash_bgr = (170, 195, 255)
                    elif self.preset == "ai_i2v_embertrail_impact":
                        flash_bgr = (115, 165, 255)
                    elif self.preset == "ai_i2v_scatter_impact":
                        flash_bgr = (135, 220, 255)
                    elif self.preset == "ai_i2v_dual_rose_impact":
                        flash_bgr = (165, 210, 255)
                    elif self.preset == "ai_i2v_schism_impact":
                        flash_bgr = (228, 195, 255)
                    elif self.preset == "ai_i2v_holywar_impact":
                        flash_bgr = (246, 250, 255)
                    elif self.preset == "ai_i2v_dual_impact":
                        flash_bgr = (225, 210, 255)
                    elif self.preset == "ai_i2v_spear_impact":
                        flash_bgr = (165, 232, 255)
                    elif self.preset == "ai_i2v_abyss_impact":
                        flash_bgr = (185, 110, 255)
                    elif self.preset == "ai_i2v_wraith_impact":
                        flash_bgr = (215, 155, 245)
                    elif self.preset == "ai_i2v_soul_impact":
                        flash_bgr = (245, 232, 165)
                    elif self.preset == "ai_i2v_cataclysm_impact":
                        flash_bgr = (165, 236, 255)
                    elif self.preset == "ai_i2v_inferno_impact":
                        flash_bgr = (225, 125, 255)
                    elif self.preset == "ai_i2v_purgatory_impact":
                        flash_bgr = (70, 145, 255)
                    elif self.preset == "ai_i2v_prison_impact":
                        flash_bgr = (245, 185, 255)
                    elif self.preset == "ai_i2v_thunderbird_impact":
                        flash_bgr = (255, 230, 145)
                    elif self.preset == "ai_i2v_solar_impact":
                        flash_bgr = (145, 228, 255)
                    elif self.preset == "ai_i2v_chrono_impact":
                        flash_bgr = (235, 242, 165)
                    elif self.preset == "ai_i2v_archangel_impact":
                        flash_bgr = (210, 242, 255)
                    elif self.preset == "ai_i2v_xeniel_descent":
                        flash_bgr = (165, 234, 255)
                    elif self.preset == "ai_i2v_jinna_vortex":
                        flash_bgr = (145, 224, 255)
                    elif self.preset == "ai_i2v_ignis_purify":
                        flash_bgr = (242, 248, 255)
                    elif self.preset == "ai_i2v_gildur_kingdom":
                        flash_bgr = (92, 218, 255)
                    elif self.preset == "ai_i2v_taara_rampage":
                        flash_bgr = (54, 132, 255)
                    elif self.preset == "ai_i2v_ormarr_frenzy":
                        flash_bgr = (80, 198, 255)
                    elif self.preset == "ai_i2v_preyta_plague":
                        flash_bgr = (92, 255, 116)
                    elif self.preset == "ai_i2v_natalya_beam":
                        flash_bgr = (104, 255, 134)
                    elif self.preset == "ai_i2v_omen_execute":
                        flash_bgr = (74, 82, 255)
                    elif self.preset == "ai_i2v_zephys_skystrike":
                        flash_bgr = (255, 168, 134)
                    elif self.preset == "ai_i2v_enzo_execute":
                        flash_bgr = (124, 204, 255)
                    elif self.preset == "ai_i2v_raz_flurry":
                        flash_bgr = (68, 152, 255)
                    elif self.preset == "ai_i2v_kriknak_dive":
                        flash_bgr = (128, 255, 118)
                    elif self.preset == "ai_i2v_mganga_burst":
                        flash_bgr = (165, 255, 134)
                    elif self.preset == "ai_i2v_mina_reap":
                        flash_bgr = (132, 118, 255)
                    elif self.preset == "ai_i2v_zip_roll":
                        flash_bgr = (255, 228, 118)
                    elif self.preset == "ai_i2v_grakk_devour":
                        flash_bgr = (146, 255, 142)
                    elif self.preset == "ai_i2v_chaos_arrow_impact":
                        flash_bgr = (148, 238, 255)
                    elif self.preset == "ai_i2v_zill_tornado_impact":
                        flash_bgr = (224, 255, 175)
                    elif self.preset == "ai_i2v_lumburr_quake_impact":
                        flash_bgr = (92, 198, 255)
                    elif self.preset == "ai_i2v_elandorr_cocoon_impact":
                        flash_bgr = (255, 240, 165)
                    elif self.preset == "ai_i2v_ybneth_seeds_impact":
                        flash_bgr = (145, 255, 192)
                    elif self.preset == "ai_i2v_baldum_prison_impact":
                        flash_bgr = (158, 228, 255)
                    elif self.preset == "ai_i2v_krizzix_vanish_impact":
                        flash_bgr = (224, 255, 165)
                    else:
                        flash_bgr = (215, 255, 232)
                    fr = cv2.addWeighted(fr, 1.0 - fl, np.full_like(fr, flash_bgr), fl, 0)
            return _vignette(fr, self.w, self.h, 0.22)

        if self.sc.get("beat_type") == "ending":
            if t_rel < 0.30:
                return np.zeros((self.h, self.w, 3), dtype=np.uint8)
            return np.clip(self.img_big.astype(np.float32) * _smoothstep((t_rel - 0.30) / 0.65), 0, 255).astype(np.uint8)

        px = self._focal_x(p, 0.5)
        if self.preset == "rack_focus_drift":
            sh = _crop_cam(self.img_big, self.w, self.h, 1.08 - 0.06 * sp, px, 0.64 - 0.18 * sp)
            bl = _crop_cam(self.img_blur, self.w, self.h, 1.08 - 0.06 * sp, px, 0.64 - 0.18 * sp)
            yg = np.linspace(1.0, 0.0, self.h, dtype=np.float32)[:, None, None]
            ba = (1.0 - _smoothstep((p - 0.22) / 0.45)) * 0.85 * yg
            return _vignette(self.particles.draw(np.clip(sh * (1.0 - ba) + bl * ba, 0, 255).astype(np.uint8), t_rel), self.w, self.h, 0.30)
        if self.preset == "pan_right_flashback":
            fx = self._focal_x(p, 0.16 + 0.68 * sp)
            return _vignette(self.particles.draw(_mood(_crop_cam(self.img_big, self.w, self.h, 1.06, fx, 0.48), "flashback"), t_rel), self.w, self.h, 0.28)
        if self.preset == "pan_down_flashback":
            return _vignette(self.particles.draw(_mood(_crop_cam(self.img_big, self.w, self.h, 1.08, px, 0.36 + 0.22 * sp), "flashback"), t_rel), self.w, self.h, 0.28)
        if self.preset == "static_hold_light_sweep":
            fr = _mood(_crop_cam(self.img_big, self.w, self.h, 1.00 + 0.025 * sp, px, 0.5), "cold_suspicion")
            sx = int(self.w * (0.25 + 0.55 * sp))
            glow = np.exp(-0.5 * ((np.arange(self.w, dtype=np.float32) - sx) / (self.w * 0.20)) ** 2)[None, :, None] * 26.0 * (0.7 + 0.3 * math.sin(t_rel * 7.5))
            fr = np.clip(fr.astype(np.float32) + glow * np.array([4.0, 14.0, 26.0], dtype=np.float32) / 26.0, 0, 255).astype(np.uint8)
            return _vignette(self.particles.draw(fr, t_rel), self.w, self.h, 0.34)
        if self.preset == "slow_pull_out_firelight":
            fr = _crop_cam(self.img_big, self.w, self.h, 1.09 - 0.08 * sp, px, 0.50)
            fl = 0.5 + 0.5 * math.sin(t_rel * 11.0) * math.cos(t_rel * 5.3)
            fr = np.clip(fr.astype(np.float32) + np.linspace(1.0, 0.0, self.w, dtype=np.float32)[None, :, None] * (14.0 * fl) * np.array([0.1, 0.45, 1.0], dtype=np.float32), 0, 255).astype(np.uint8)
            return _vignette(self.particles.draw(fr, t_rel), self.w, self.h, 0.28)
        if self.preset == "starfall_summon_1080p":
            fr = _crop_cam(self.img_big, self.w, self.h, 1.02 + 0.075 * sp, px, 0.50 + 0.014 * math.sin(t_rel * 1.45))
            pu = 0.5 + 0.5 * math.sin(t_rel * 2.8)
            ys = np.linspace(1.0, 0.0, self.h, dtype=np.float32)[:, None, None] ** 1.8
            fr = np.clip(fr.astype(np.float32) + ys * (14.0 * pu) * np.array([0.4, 1.0, 0.65], dtype=np.float32), 0, 255).astype(np.uint8)
            return _vignette(self.particles.draw(self.meteors.draw(fr, t_rel), t_rel), self.w, self.h, 0.22)
        if self.preset == "blade_storm_1080p":
            fr = _crop_cam(self.img_big, self.w, self.h, 1.02 + 0.085 * sp, px, 0.50 + 0.012 * math.sin(t_rel * 2.2))
            pu = 0.5 + 0.5 * math.sin(t_rel * 3.8)
            ys = np.linspace(0.0, 1.0, self.h, dtype=np.float32)[:, None, None] ** 1.6
            fr = np.clip(fr.astype(np.float32) + ys * (16.0 * pu) * np.array([0.65, 0.20, 1.0], dtype=np.float32), 0, 255).astype(np.uint8)
            return _vignette(self.particles.draw(self.meteors.draw(fr, t_rel), t_rel), self.w, self.h, 0.24)
        if self.preset == "bullet_storm_1080p":
            fr = _crop_cam(self.img_big, self.w, self.h, 1.02 + 0.08 * sp, px, 0.50 + 0.010 * math.sin(t_rel * 2.6))
            pu = 0.5 + 0.5 * math.sin(t_rel * 4.2)
            ys = np.linspace(0.0, 1.0, self.h, dtype=np.float32)[:, None, None] ** 1.5
            fr = np.clip(fr.astype(np.float32) + ys * (15.0 * pu) * np.array([1.0, 0.85, 0.48], dtype=np.float32), 0, 255).astype(np.uint8)
            return _vignette(self.particles.draw(self.meteors.draw(fr, t_rel), t_rel), self.w, self.h, 0.22)
        if self.preset == "holy_judgment_1080p":
            fr = _crop_cam(self.img_big, self.w, self.h, 1.02 + 0.085 * sp, px, 0.52 - 0.025 * sp)
            pu = 0.5 + 0.5 * math.sin(t_rel * 4.0)
            ys = np.linspace(1.0, 0.0, self.h, dtype=np.float32)[:, None, None] ** 1.4
            fr = np.clip(fr.astype(np.float32) + ys * (18.0 * pu) * np.array([0.35, 0.84, 1.0], dtype=np.float32), 0, 255).astype(np.uint8)
            return _vignette(self.particles.draw(self.meteors.draw(fr, t_rel), t_rel), self.w, self.h, 0.20)
        if self.preset == "sanctuary_bloom_1080p":
            fr = _crop_cam(self.img_big, self.w, self.h, 1.02 + 0.075 * sp, px, 0.52 - 0.020 * sp)
            pu = 0.5 + 0.5 * math.sin(t_rel * 3.4)
            ys = np.linspace(0.0, 1.0, self.h, dtype=np.float32)[:, None, None] ** 1.6
            fr = np.clip(fr.astype(np.float32) + ys * (17.0 * pu) * np.array([0.45, 1.0, 0.72], dtype=np.float32), 0, 255).astype(np.uint8)
            return _vignette(self.particles.draw(self.meteors.draw(fr, t_rel), t_rel), self.w, self.h, 0.20)
        if self.preset == "excalibur_summon_1080p":
            fr = _crop_cam(self.img_big, self.w, self.h, 1.02 + 0.085 * sp, px, 0.52 - 0.025 * sp)
            pu = 0.5 + 0.5 * math.sin(t_rel * 4.2)
            ys = np.linspace(1.0, 0.0, self.h, dtype=np.float32)[:, None, None] ** 1.4
            fr = np.clip(fr.astype(np.float32) + ys * (18.0 * pu) * np.array([1.0, 0.78, 0.38], dtype=np.float32), 0, 255).astype(np.uint8)
            return _vignette(self.particles.draw(self.meteors.draw(fr, t_rel), t_rel), self.w, self.h, 0.20)
        if self.preset == "frost_axe_1080p":
            fr = _crop_cam(self.img_big, self.w, self.h, 1.02 + 0.085 * sp, px, 0.50 + 0.015 * math.sin(t_rel * 2.4))
            pu = 0.5 + 0.5 * math.sin(t_rel * 4.0)
            ys = np.linspace(0.0, 1.0, self.h, dtype=np.float32)[:, None, None] ** 1.5
            fr = np.clip(fr.astype(np.float32) + ys * (18.0 * pu) * np.array([1.0, 0.65, 0.72], dtype=np.float32), 0, 255).astype(np.uint8)
            return _vignette(self.particles.draw(self.meteors.draw(fr, t_rel), t_rel), self.w, self.h, 0.22)
        if self.preset == "floral_blade_1080p":
            fr = _crop_cam(self.img_big, self.w, self.h, 1.02 + 0.085 * sp, px, 0.50 + 0.012 * math.sin(t_rel * 2.6))
            pu = 0.5 + 0.5 * math.sin(t_rel * 4.2)
            ys = np.linspace(0.0, 1.0, self.h, dtype=np.float32)[:, None, None] ** 1.5
            fr = np.clip(fr.astype(np.float32) + ys * (16.0 * pu) * np.array([0.45, 0.68, 1.0], dtype=np.float32), 0, 255).astype(np.uint8)
            return _vignette(self.particles.draw(self.meteors.draw(fr, t_rel), t_rel), self.w, self.h, 0.20)
        if self.preset == "embertrail_sweep_1080p":
            fr = _crop_cam(self.img_big, self.w, self.h, 1.02 + 0.085 * sp, px, 0.52 - 0.020 * sp)
            pu = 0.5 + 0.5 * math.sin(t_rel * 4.4)
            ys = np.linspace(0.0, 1.0, self.h, dtype=np.float32)[:, None, None] ** 1.4
            fr = np.clip(fr.astype(np.float32) + ys * (18.0 * pu) * np.array([0.28, 0.56, 1.0], dtype=np.float32), 0, 255).astype(np.uint8)
            return _vignette(self.particles.draw(self.meteors.draw(fr, t_rel), t_rel), self.w, self.h, 0.20)
        if self.preset == "scatter_bolt_1080p":
            fr = _crop_cam(self.img_big, self.w, self.h, 1.02 + 0.080 * sp, px, 0.50 + 0.012 * math.sin(t_rel * 3.0))
            pu = 0.5 + 0.5 * math.sin(t_rel * 4.5)
            ys = np.linspace(0.0, 1.0, self.h, dtype=np.float32)[:, None, None] ** 1.5
            fr = np.clip(fr.astype(np.float32) + ys * (16.0 * pu) * np.array([0.35, 0.78, 1.0], dtype=np.float32), 0, 255).astype(np.uint8)
            return _vignette(self.particles.draw(self.meteors.draw(fr, t_rel), t_rel), self.w, self.h, 0.20)
        if self.preset == "dual_rose_excalibur_1080p":
            fr = _crop_cam(self.img_big, self.w, self.h, 1.02 + 0.085 * sp, px, 0.52 - 0.025 * sp)
            pu = 0.5 + 0.5 * math.sin(t_rel * 4.6)
            xg = np.linspace(1.0, 0.0, self.w, dtype=np.float32)[None, :, None] ** 1.35
            dual_tint = xg * np.array([1.0, 0.80, 0.35], dtype=np.float32) + (1.0 - xg) * np.array([0.28, 0.55, 1.0], dtype=np.float32)
            fr = np.clip(fr.astype(np.float32) + dual_tint * (18.0 * pu), 0, 255).astype(np.uint8)
            return _vignette(self.particles.draw(self.meteors.draw(fr, t_rel), t_rel), self.w, self.h, 0.20)
        if self.preset == "snowstorm_pullout":
            fr = _mood(_crop_cam(self.img_big, self.w, self.h, 1.10 - 0.08 * sp, px, 0.50 - 0.02 * sp), self.sc.get("mood", "icy_arctica"))
            return _vignette(self.particles.draw(fr, t_rel), self.w, self.h, 0.32)
        if self.preset in ("cinematic_pan_left", "cinematic_pan_right", "slow_dolly_in", "slow_dolly_out"):
            if self.preset == "cinematic_pan_left":
                fr = _crop_cam(self.img_big, self.w, self.h, 1.06, 0.68 - 0.36 * sp, 0.50)
            elif self.preset == "cinematic_pan_right":
                fr = _crop_cam(self.img_big, self.w, self.h, 1.06, 0.32 + 0.36 * sp, 0.50)
            elif self.preset == "slow_dolly_in":
                fr = _crop_cam(self.img_big, self.w, self.h, 1.01 + 0.08 * sp, px, 0.50 - 0.02 * sp)
            else:
                fr = _crop_cam(self.img_big, self.w, self.h, 1.09 - 0.08 * sp, px, 0.50)
            if self.sc.get("mood"):
                fr = _mood(fr, self.sc["mood"])
            if self.particles is not None:
                fr = self.particles.draw(fr, t_rel)
            return _vignette(fr, self.w, self.h, 0.28)
        if self.preset == "dual_balance_1080p":
            fr = _crop_cam(self.img_big, self.w, self.h, 1.02 + 0.085 * sp, px, 0.52 - 0.025 * sp)
            pu = 0.5 + 0.5 * math.sin(t_rel * 4.4)
            # Split atmospheric glow: golden top-left light + violet-crimson lower-right abyss
            xg = np.linspace(1.0, 0.0, self.w, dtype=np.float32)[None, :, None] ** 1.4
            rg = (1.0 - xg)
            dual_tint = xg * np.array([0.35, 0.85, 1.0], dtype=np.float32) + rg * np.array([0.95, 0.28, 0.78], dtype=np.float32)
            fr = np.clip(fr.astype(np.float32) + dual_tint * (18.0 * pu), 0, 255).astype(np.uint8)
            return _vignette(self.particles.draw(self.meteors.draw(fr, t_rel), t_rel), self.w, self.h, 0.20)
        if self.preset == "mythic_schism_climax_1080p":
            fr = _crop_cam(self.img_big, self.w, self.h, 1.02 + 0.085 * sp, px, 0.52 - 0.025 * sp)
            pu = 0.5 + 0.5 * math.sin(t_rel * 4.8)
            xg = np.linspace(1.0, 0.0, self.w, dtype=np.float32)[None, :, None] ** 1.35
            dual_tint = xg * np.array([0.36, 0.86, 1.0], dtype=np.float32) + (1.0 - xg) * np.array([0.94, 0.26, 0.80], dtype=np.float32)
            fr = np.clip(fr.astype(np.float32) + dual_tint * (20.0 * pu), 0, 255).astype(np.uint8)
            return _vignette(self.particles.draw(self.meteors.draw(fr, t_rel), t_rel), self.w, self.h, 0.19)
        if self.preset == "thunder_solar_chrono_1080p":
            fr = _crop_cam(self.img_big, self.w, self.h, 1.02 + 0.075 * sp, 0.48 + 0.04 * sp, 0.50)
            pu = 0.5 + 0.5 * math.sin(t_rel * 4.8)
            xg = np.linspace(1.0, 0.0, self.w, dtype=np.float32)[None, :, None] ** 1.35
            tri_tint = xg * np.array([0.95, 0.86, 0.42], dtype=np.float32) + (1.0 - xg) * np.array([0.35, 0.84, 1.0], dtype=np.float32)
            fr = np.clip(fr.astype(np.float32) + tri_tint * (18.0 * pu), 0, 255).astype(np.uint8)
            return _vignette(self.particles.draw(self.meteors.draw(fr, t_rel), t_rel), self.w, self.h, 0.19)
        if self.preset == "holy_war_sanctuary_climax_1080p":
            fr = _crop_cam(self.img_big, self.w, self.h, 1.02 + 0.085 * sp, px, 0.52 - 0.025 * sp)
            pu = 0.5 + 0.5 * math.sin(t_rel * 5.0)
            ys = np.linspace(1.0, 0.0, self.h, dtype=np.float32)[:, None, None] ** 1.30
            fr = np.clip(fr.astype(np.float32) + ys * (24.0 * pu) * np.array([0.90, 0.96, 1.0], dtype=np.float32), 0, 255).astype(np.uint8)
            return _vignette(self.particles.draw(self.meteors.draw(fr, t_rel), t_rel), self.w, self.h, 0.17)
        if self.preset == "northern_frontline_clash_1080p":
            fr = _crop_cam(self.img_big, self.w, self.h, 1.02 + 0.075 * sp, 0.48 + 0.04 * sp, 0.50)
            pu = 0.5 + 0.5 * math.sin(t_rel * 4.8)
            xg = np.linspace(1.0, 0.0, self.w, dtype=np.float32)[None, :, None] ** 1.35
            clash_tint = xg * np.array([0.28, 0.68, 1.0], dtype=np.float32) + (1.0 - xg) * np.array([0.42, 0.28, 0.95], dtype=np.float32)
            fr = np.clip(fr.astype(np.float32) + clash_tint * (18.0 * pu), 0, 255).astype(np.uint8)
            return _vignette(self.particles.draw(self.meteors.draw(fr, t_rel), t_rel), self.w, self.h, 0.20)
        if self.preset == "abyssal_border_trap_1080p":
            fr = _crop_cam(self.img_big, self.w, self.h, 1.02 + 0.078 * sp, 0.52 - 0.04 * sp, 0.50)
            pu = 0.5 + 0.5 * math.sin(t_rel * 4.9)
            xg = np.linspace(1.0, 0.0, self.w, dtype=np.float32)[None, :, None] ** 1.35
            trap_tint = xg * np.array([0.32, 0.96, 0.45], dtype=np.float32) + (1.0 - xg) * np.array([0.45, 0.78, 1.0], dtype=np.float32)
            fr = np.clip(fr.astype(np.float32) + trap_tint * (18.0 * pu), 0, 255).astype(np.uint8)
            return _vignette(self.particles.draw(self.meteors.draw(fr, t_rel), t_rel), self.w, self.h, 0.20)
        if self.preset == "border_breakout_climax_1080p":
            fr = _crop_cam(self.img_big, self.w, self.h, 1.02 + 0.088 * sp, px, 0.52 - 0.025 * sp)
            pu = 0.5 + 0.5 * math.sin(t_rel * 5.2)
            ys = np.linspace(0.0, 1.0, self.h, dtype=np.float32)[:, None, None] ** 1.28
            fr = np.clip(fr.astype(np.float32) + ys * (24.0 * pu) * np.array([0.24, 0.62, 1.0], dtype=np.float32), 0, 255).astype(np.uint8)
            return _vignette(self.particles.draw(self.meteors.draw(fr, t_rel), t_rel), self.w, self.h, 0.18)
        if self.preset == "marja_kriknak_crypt_1080p":
            fr = _crop_cam(self.img_big, self.w, self.h, 1.02 + 0.075 * sp, 0.48 + 0.04 * sp, 0.50)
            pu = 0.5 + 0.5 * math.sin(t_rel * 4.8)
            xg = np.linspace(1.0, 0.0, self.w, dtype=np.float32)[None, :, None] ** 1.35
            ct = xg * np.array([0.85, 0.34, 0.92], dtype=np.float32) + (1.0 - xg) * np.array([0.42, 0.98, 0.48], dtype=np.float32)
            fr = np.clip(fr.astype(np.float32) + ct * (18.0 * pu), 0, 255).astype(np.uint8)
            return _vignette(self.particles.draw(self.meteors.draw(fr, t_rel), t_rel), self.w, self.h, 0.20)
        if self.preset == "mina_zip_chaos_1080p":
            fr = _crop_cam(self.img_big, self.w, self.h, 1.02 + 0.078 * sp, 0.52 - 0.04 * sp, 0.50)
            pu = 0.5 + 0.5 * math.sin(t_rel * 5.0)
            xg = np.linspace(1.0, 0.0, self.w, dtype=np.float32)[None, :, None] ** 1.35
            ct = xg * np.array([0.44, 0.30, 1.0], dtype=np.float32) + (1.0 - xg) * np.array([0.96, 0.86, 0.36], dtype=np.float32)
            fr = np.clip(fr.astype(np.float32) + ct * (18.0 * pu), 0, 255).astype(np.uint8)
            return _vignette(self.particles.draw(self.meteors.draw(fr, t_rel), t_rel), self.w, self.h, 0.20)
        if self.preset == "abyss_devourer_climax_1080p":
            fr = _crop_cam(self.img_big, self.w, self.h, 1.02 + 0.088 * sp, px, 0.52 - 0.025 * sp)
            pu = 0.5 + 0.5 * math.sin(t_rel * 5.4)
            ys = np.linspace(0.0, 1.0, self.h, dtype=np.float32)[:, None, None] ** 1.28
            fr = np.clip(fr.astype(np.float32) + ys * (24.0 * pu) * np.array([0.48, 1.0, 0.48], dtype=np.float32), 0, 255).astype(np.uint8)
            return _vignette(self.particles.draw(self.meteors.draw(fr, t_rel), t_rel), self.w, self.h, 0.18)
        if self.preset == "holy_spear_convergence_1080p":
            fr = _crop_cam(self.img_big, self.w, self.h, 1.02 + 0.085 * sp, px, 0.52 - 0.025 * sp)
            pu = 0.5 + 0.5 * math.sin(t_rel * 4.6)
            ys = np.linspace(1.0, 0.0, self.h, dtype=np.float32)[:, None, None] ** 1.45
            fr = np.clip(fr.astype(np.float32) + ys * (18.0 * pu) * np.array([0.32, 0.80, 1.0], dtype=np.float32), 0, 255).astype(np.uint8)
            return _vignette(self.particles.draw(self.meteors.draw(fr, t_rel), t_rel), self.w, self.h, 0.20)
        if self.preset == "immortal_steed_1080p":
            fr = _crop_cam(self.img_big, self.w, self.h, 1.02 + 0.085 * sp, px, 0.52 - 0.025 * sp)
            pu = 0.5 + 0.5 * math.sin(t_rel * 4.8)
            ys = np.linspace(0.0, 1.0, self.h, dtype=np.float32)[:, None, None] ** 1.45
            fr = np.clip(fr.astype(np.float32) + ys * (18.0 * pu) * np.array([0.85, 0.22, 1.0], dtype=np.float32), 0, 255).astype(np.uint8)
            return _vignette(self.particles.draw(self.meteors.draw(fr, t_rel), t_rel), self.w, self.h, 0.22)
        if self.preset == "shadow_swarm_1080p":
            fr = _crop_cam(self.img_big, self.w, self.h, 1.02 + 0.085 * sp, px, 0.52 - 0.025 * sp)
            pu = 0.5 + 0.5 * math.sin(t_rel * 4.5)
            ys = np.linspace(0.0, 1.0, self.h, dtype=np.float32)[:, None, None] ** 1.45
            fr = np.clip(fr.astype(np.float32) + ys * (18.0 * pu) * np.array([0.88, 0.42, 0.78], dtype=np.float32), 0, 255).astype(np.uint8)
            return _vignette(self.particles.draw(self.meteors.draw(fr, t_rel), t_rel), self.w, self.h, 0.24)
        if self.preset == "soul_legion_1080p":
            fr = _crop_cam(self.img_big, self.w, self.h, 1.02 + 0.085 * sp, px, 0.52 - 0.025 * sp)
            pu = 0.5 + 0.5 * math.sin(t_rel * 4.4)
            ys = np.linspace(0.0, 1.0, self.h, dtype=np.float32)[:, None, None] ** 1.45
            fr = np.clip(fr.astype(np.float32) + ys * (18.0 * pu) * np.array([0.95, 0.78, 0.55], dtype=np.float32), 0, 255).astype(np.uint8)
            return _vignette(self.particles.draw(self.meteors.draw(fr, t_rel), t_rel), self.w, self.h, 0.22)
        if self.preset == "cataclysm_array_1080p":
            fr = _crop_cam(self.img_big, self.w, self.h, 1.02 + 0.085 * sp, px, 0.52 - 0.028 * sp)
            pu = 0.5 + 0.5 * math.sin(t_rel * 4.2)
            ys = np.linspace(1.0, 0.0, self.h, dtype=np.float32)[:, None, None] ** 1.35
            fr = np.clip(fr.astype(np.float32) + ys * (20.0 * pu) * np.array([0.42, 0.86, 1.0], dtype=np.float32), 0, 255).astype(np.uint8)
            return _vignette(self.particles.draw(self.meteors.draw(fr, t_rel), t_rel), self.w, self.h, 0.18)
        if self.preset == "inferno_bats_1080p":
            fr = _crop_cam(self.img_big, self.w, self.h, 1.02 + 0.085 * sp, px, 0.52 - 0.025 * sp)
            pu = 0.5 + 0.5 * math.sin(t_rel * 4.6)
            ys = np.linspace(0.0, 1.0, self.h, dtype=np.float32)[:, None, None] ** 1.45
            fr = np.clip(fr.astype(np.float32) + ys * (18.0 * pu) * np.array([0.92, 0.24, 1.0], dtype=np.float32), 0, 255).astype(np.uint8)
            return _vignette(self.particles.draw(self.meteors.draw(fr, t_rel), t_rel), self.w, self.h, 0.22)
        if self.preset == "purgatory_leap_1080p":
            fr = _crop_cam(self.img_big, self.w, self.h, 1.02 + 0.085 * sp, px, 0.52 - 0.028 * sp)
            pu = 0.5 + 0.5 * math.sin(t_rel * 4.8)
            ys = np.linspace(0.0, 1.0, self.h, dtype=np.float32)[:, None, None] ** 1.35
            fr = np.clip(fr.astype(np.float32) + ys * (20.0 * pu) * np.array([0.16, 0.44, 1.0], dtype=np.float32), 0, 255).astype(np.uint8)
            return _vignette(self.particles.draw(self.meteors.draw(fr, t_rel), t_rel), self.w, self.h, 0.22)
        if self.preset == "magic_prison_1080p":
            fr = _crop_cam(self.img_big, self.w, self.h, 1.02 + 0.082 * sp, px, 0.52 - 0.024 * sp)
            pu = 0.5 + 0.5 * math.sin(t_rel * 4.6)
            ys = np.linspace(1.0, 0.0, self.h, dtype=np.float32)[:, None, None] ** 1.4
            fr = np.clip(fr.astype(np.float32) + ys * (18.0 * pu) * np.array([0.85, 0.42, 0.95], dtype=np.float32), 0, 255).astype(np.uint8)
            return _vignette(self.particles.draw(self.meteors.draw(fr, t_rel), t_rel), self.w, self.h, 0.20)
        if self.preset == "thunderbird_summon_1080p":
            fr = _crop_cam(self.img_big, self.w, self.h, 1.02 + 0.084 * sp, px, 0.52 - 0.026 * sp)
            pu = 0.5 + 0.5 * math.sin(t_rel * 5.2)
            ys = np.linspace(1.0, 0.0, self.h, dtype=np.float32)[:, None, None] ** 1.35
            fr = np.clip(fr.astype(np.float32) + ys * (20.0 * pu) * np.array([1.0, 0.84, 0.36], dtype=np.float32), 0, 255).astype(np.uint8)
            return _vignette(self.particles.draw(self.meteors.draw(fr, t_rel), t_rel), self.w, self.h, 0.19)
        if self.preset == "solar_arrow_1080p":
            fr = _crop_cam(self.img_big, self.w, self.h, 1.02 + 0.085 * sp, px, 0.52 - 0.025 * sp)
            pu = 0.5 + 0.5 * math.sin(t_rel * 4.6)
            ys = np.linspace(1.0, 0.0, self.h, dtype=np.float32)[:, None, None] ** 1.35
            fr = np.clip(fr.astype(np.float32) + ys * (22.0 * pu) * np.array([0.45, 0.88, 1.0], dtype=np.float32), 0, 255).astype(np.uint8)
            return _vignette(self.particles.draw(self.meteors.draw(fr, t_rel), t_rel), self.w, self.h, 0.19)
        if self.preset == "chrono_vortex_1080p":
            fr = _crop_cam(self.img_big, self.w, self.h, 1.02 + 0.082 * sp, px, 0.52 - 0.024 * sp)
            pu = 0.5 + 0.5 * math.sin(t_rel * 4.2)
            ys = np.linspace(0.0, 1.0, self.h, dtype=np.float32)[:, None, None] ** 1.35
            fr = np.clip(fr.astype(np.float32) + ys * (20.0 * pu) * np.array([0.92, 0.88, 0.45], dtype=np.float32), 0, 255).astype(np.uint8)
            return _vignette(self.particles.draw(self.meteors.draw(fr, t_rel), t_rel), self.w, self.h, 0.20)
        if self.preset == "chrono_mortar_1080p":
            fr = _crop_cam(self.img_big, self.w, self.h, 1.03 + 0.06 * sp, 0.46 + 0.08 * sp, 0.48 + 0.04 * sp)
            return _vignette(self.particles.draw(self.meteors.draw(fr, t_rel), t_rel), self.w, self.h, 0.22)
        if self.preset == "chrono_slow_crush_1080p":
            fr = _crop_cam(self.img_big, self.w, self.h, 1.01 + 0.075 * sp, px, 0.52)
            pu = 0.5 + 0.5 * math.sin(t_rel * 2.6)
            ys = np.linspace(0.0, 1.0, self.h, dtype=np.float32)[:, None, None] ** 1.4
            fr = np.clip(fr.astype(np.float32) + ys * (18.0 * pu) * np.array([0.92, 0.88, 0.45], dtype=np.float32), 0, 255).astype(np.uint8)
            return _vignette(self.particles.draw(self.meteors.draw(fr, t_rel), t_rel), self.w, self.h, 0.24)
        if self.preset == "chrono_duo_dread_1080p":
            fr = _crop_cam(self.img_big, self.w, self.h, 1.08 - 0.07 * sp, px, 0.48 - 0.02 * sp)
            pu = 0.55 + 0.45 * math.sin(t_rel * 4.2)
            ys = np.linspace(1.0, 0.0, self.h, dtype=np.float32)[:, None, None] ** 1.35
            fr = np.clip(fr.astype(np.float32) + ys * (22.0 * pu) * np.array([0.55, 0.90, 1.0], dtype=np.float32), 0, 255).astype(np.uint8)
            return _vignette(self.particles.draw(self.meteors.draw(fr, t_rel), t_rel), self.w, self.h, 0.20)
        if self.preset == "archangel_judgment_1080p":
            fr = _crop_cam(self.img_big, self.w, self.h, 1.02 + 0.085 * sp, px, 0.52 - 0.025 * sp)
            pu = 0.5 + 0.5 * math.sin(t_rel * 4.5)
            ys = np.linspace(1.0, 0.0, self.h, dtype=np.float32)[:, None, None] ** 1.35
            fr = np.clip(fr.astype(np.float32) + ys * (22.0 * pu) * np.array([0.75, 0.94, 1.0], dtype=np.float32), 0, 255).astype(np.uint8)
            return _vignette(self.particles.draw(self.meteors.draw(fr, t_rel), t_rel), self.w, self.h, 0.18)
        if self.preset == "xeniel_splendor_1080p":
            fr = _crop_cam(self.img_big, self.w, self.h, 1.02 + 0.080 * sp, px, 0.52 - 0.030 * sp)
            pu = 0.5 + 0.5 * math.sin(t_rel * 4.2)
            ys = np.linspace(1.0, 0.0, self.h, dtype=np.float32)[:, None, None] ** 1.35
            fr = np.clip(fr.astype(np.float32) + ys * (24.0 * pu) * np.array([0.62, 0.88, 1.0], dtype=np.float32), 0, 255).astype(np.uint8)
            return _vignette(self.particles.draw(self.meteors.draw(fr, t_rel), t_rel), self.w, self.h, 0.18)
        if self.preset == "jinna_sanctum_1080p":
            fr = _crop_cam(self.img_big, self.w, self.h, 1.02 + 0.082 * sp, px, 0.52 - 0.025 * sp)
            pu = 0.5 + 0.5 * math.sin(t_rel * 4.5)
            ys = np.linspace(0.0, 1.0, self.h, dtype=np.float32)[:, None, None] ** 1.35
            fr = np.clip(fr.astype(np.float32) + ys * (22.0 * pu) * np.array([0.52, 0.86, 1.0], dtype=np.float32), 0, 255).astype(np.uint8)
            return _vignette(self.particles.draw(self.meteors.draw(fr, t_rel), t_rel), self.w, self.h, 0.18)
        if self.preset == "ignis_holyflame_1080p":
            fr = _crop_cam(self.img_big, self.w, self.h, 1.02 + 0.082 * sp, px, 0.52 - 0.025 * sp)
            pu = 0.5 + 0.5 * math.sin(t_rel * 4.6)
            ys = np.linspace(1.0, 0.0, self.h, dtype=np.float32)[:, None, None] ** 1.35
            fr = np.clip(fr.astype(np.float32) + ys * (22.0 * pu) * np.array([0.92, 0.96, 1.0], dtype=np.float32), 0, 255).astype(np.uint8)
            return _vignette(self.particles.draw(self.meteors.draw(fr, t_rel), t_rel), self.w, self.h, 0.18)
        if self.preset == "gildur_kingdom_1080p":
            fr = _crop_cam(self.img_big, self.w, self.h, 1.02 + 0.082 * sp, px, 0.52 - 0.024 * sp)
            pu = 0.5 + 0.5 * math.sin(t_rel * 4.8)
            ys = np.linspace(0.0, 1.0, self.h, dtype=np.float32)[:, None, None] ** 1.35
            fr = np.clip(fr.astype(np.float32) + ys * (24.0 * pu) * np.array([0.36, 0.84, 1.0], dtype=np.float32), 0, 255).astype(np.uint8)
            return _vignette(self.particles.draw(self.meteors.draw(fr, t_rel), t_rel), self.w, self.h, 0.18)
        if self.preset == "taara_steelbody_1080p":
            fr = _crop_cam(self.img_big, self.w, self.h, 1.02 + 0.085 * sp, px, 0.50 - 0.026 * sp)
            pu = 0.5 + 0.5 * math.sin(t_rel * 5.2)
            ys = np.linspace(0.0, 1.0, self.h, dtype=np.float32)[:, None, None] ** 1.35
            fr = np.clip(fr.astype(np.float32) + ys * (26.0 * pu) * np.array([0.16, 0.44, 1.0], dtype=np.float32), 0, 255).astype(np.uint8)
            return _vignette(self.particles.draw(self.meteors.draw(fr, t_rel), t_rel), self.w, self.h, 0.18)
        if self.preset == "ormarr_frenzy_1080p":
            fr = _crop_cam(self.img_big, self.w, self.h, 1.02 + 0.085 * sp, px, 0.50 - 0.026 * sp)
            pu = 0.5 + 0.5 * math.sin(t_rel * 5.0)
            ys = np.linspace(0.0, 1.0, self.h, dtype=np.float32)[:, None, None] ** 1.35
            fr = np.clip(fr.astype(np.float32) + ys * (24.0 * pu) * np.array([0.28, 0.72, 1.0], dtype=np.float32), 0, 255).astype(np.uint8)
            return _vignette(self.particles.draw(self.meteors.draw(fr, t_rel), t_rel), self.w, self.h, 0.18)
        if self.preset == "preyta_plague_1080p":
            fr = _crop_cam(self.img_big, self.w, self.h, 1.02 + 0.085 * sp, px, 0.50 - 0.024 * sp)
            pu = 0.5 + 0.5 * math.sin(t_rel * 4.6)
            ys = np.linspace(0.0, 1.0, self.h, dtype=np.float32)[:, None, None] ** 1.35
            fr = np.clip(fr.astype(np.float32) + ys * (22.0 * pu) * np.array([0.30, 1.0, 0.38], dtype=np.float32), 0, 255).astype(np.uint8)
            return _vignette(self.particles.draw(self.meteors.draw(fr, t_rel), t_rel), self.w, self.h, 0.18)
        if self.preset == "natalya_beam_1080p":
            fr = _crop_cam(self.img_big, self.w, self.h, 1.02 + 0.085 * sp, px, 0.50 - 0.022 * sp)
            pu = 0.5 + 0.5 * math.sin(t_rel * 5.2)
            ys = np.linspace(0.0, 1.0, self.h, dtype=np.float32)[:, None, None] ** 1.35
            fr = np.clip(fr.astype(np.float32) + ys * (24.0 * pu) * np.array([0.34, 1.0, 0.44], dtype=np.float32), 0, 255).astype(np.uint8)
            return _vignette(self.particles.draw(self.meteors.draw(fr, t_rel), t_rel), self.w, self.h, 0.18)
        if self.preset == "omen_arena_1080p":
            fr = _crop_cam(self.img_big, self.w, self.h, 1.02 + 0.085 * sp, px, 0.50 - 0.022 * sp)
            pu = 0.5 + 0.5 * math.sin(t_rel * 5.4)
            ys = np.linspace(0.0, 1.0, self.h, dtype=np.float32)[:, None, None] ** 1.35
            fr = np.clip(fr.astype(np.float32) + ys * (24.0 * pu) * np.array([0.22, 0.26, 1.0], dtype=np.float32), 0, 255).astype(np.uint8)
            return _vignette(self.particles.draw(self.meteors.draw(fr, t_rel), t_rel), self.w, self.h, 0.20)
        if self.preset == "zephys_skystrike_1080p":
            fr = _crop_cam(self.img_big, self.w, self.h, 1.02 + 0.085 * sp, px, 0.50 - 0.024 * sp)
            pu = 0.5 + 0.5 * math.sin(t_rel * 5.2)
            ys = np.linspace(1.0, 0.0, self.h, dtype=np.float32)[:, None, None] ** 1.35
            fr = np.clip(fr.astype(np.float32) + ys * (22.0 * pu) * np.array([1.0, 0.62, 0.48], dtype=np.float32), 0, 255).astype(np.uint8)
            return _vignette(self.particles.draw(self.meteors.draw(fr, t_rel), t_rel), self.w, self.h, 0.20)
        if self.preset == "enzo_execution_1080p":
            fr = _crop_cam(self.img_big, self.w, self.h, 1.02 + 0.085 * sp, px, 0.50 - 0.024 * sp)
            pu = 0.5 + 0.5 * math.sin(t_rel * 5.0)
            ys = np.linspace(1.0, 0.0, self.h, dtype=np.float32)[:, None, None] ** 1.35
            fr = np.clip(fr.astype(np.float32) + ys * (22.0 * pu) * np.array([0.46, 0.80, 1.0], dtype=np.float32), 0, 255).astype(np.uint8)
            return _vignette(self.particles.draw(self.meteors.draw(fr, t_rel), t_rel), self.w, self.h, 0.19)
        if self.preset == "raz_flurry_1080p":
            fr = _crop_cam(self.img_big, self.w, self.h, 1.02 + 0.085 * sp, px, 0.50 - 0.024 * sp)
            pu = 0.5 + 0.5 * math.sin(t_rel * 5.4)
            ys = np.linspace(0.0, 1.0, self.h, dtype=np.float32)[:, None, None] ** 1.35
            fr = np.clip(fr.astype(np.float32) + ys * (24.0 * pu) * np.array([0.24, 0.56, 1.0], dtype=np.float32), 0, 255).astype(np.uint8)
            return _vignette(self.particles.draw(self.meteors.draw(fr, t_rel), t_rel), self.w, self.h, 0.19)
        if self.preset == "kriknak_drone_drop_1080p":
            fr = _crop_cam(self.img_big, self.w, self.h, 1.02 + 0.085 * sp, px, 0.50 - 0.024 * sp)
            pu = 0.5 + 0.5 * math.sin(t_rel * 5.6)
            ys = np.linspace(0.0, 1.0, self.h, dtype=np.float32)[:, None, None] ** 1.35
            fr = np.clip(fr.astype(np.float32) + ys * (22.0 * pu) * np.array([0.58, 1.0, 0.48], dtype=np.float32), 0, 255).astype(np.uint8)
            return _vignette(self.particles.draw(self.meteors.draw(fr, t_rel), t_rel), self.w, self.h, 0.20)
        if self.preset == "mganga_detonation_1080p":
            fr = _crop_cam(self.img_big, self.w, self.h, 1.02 + 0.085 * sp, px, 0.50 - 0.024 * sp)
            pu = 0.5 + 0.5 * math.sin(t_rel * 5.8)
            ys = np.linspace(0.0, 1.0, self.h, dtype=np.float32)[:, None, None] ** 1.35
            fr = np.clip(fr.astype(np.float32) + ys * (22.0 * pu) * np.array([0.62, 1.0, 0.52], dtype=np.float32), 0, 255).astype(np.uint8)
            return _vignette(self.particles.draw(self.meteors.draw(fr, t_rel), t_rel), self.w, self.h, 0.20)
        if self.preset == "mina_dominion_1080p":
            fr = _crop_cam(self.img_big, self.w, self.h, 1.02 + 0.085 * sp, px, 0.50 - 0.024 * sp)
            pu = 0.5 + 0.5 * math.sin(t_rel * 5.6)
            ys = np.linspace(0.0, 1.0, self.h, dtype=np.float32)[:, None, None] ** 1.35
            fr = np.clip(fr.astype(np.float32) + ys * (22.0 * pu) * np.array([0.46, 0.34, 1.0], dtype=np.float32), 0, 255).astype(np.uint8)
            return _vignette(self.particles.draw(self.meteors.draw(fr, t_rel), t_rel), self.w, self.h, 0.20)
        if self.preset == "zip_bloat_1080p":
            fr = _crop_cam(self.img_big, self.w, self.h, 1.02 + 0.085 * sp, px, 0.50 - 0.024 * sp)
            pu = 0.5 + 0.5 * math.sin(t_rel * 6.0)
            ys = np.linspace(0.0, 1.0, self.h, dtype=np.float32)[:, None, None] ** 1.35
            fr = np.clip(fr.astype(np.float32) + ys * (22.0 * pu) * np.array([1.0, 0.88, 0.42], dtype=np.float32), 0, 255).astype(np.uint8)
            return _vignette(self.particles.draw(self.meteors.draw(fr, t_rel), t_rel), self.w, self.h, 0.20)
        if self.preset == "grakk_devour_1080p":
            fr = _crop_cam(self.img_big, self.w, self.h, 1.02 + 0.085 * sp, px, 0.50 - 0.024 * sp)
            pu = 0.5 + 0.5 * math.sin(t_rel * 5.6)
            ys = np.linspace(0.0, 1.0, self.h, dtype=np.float32)[:, None, None] ** 1.35
            fr = np.clip(fr.astype(np.float32) + ys * (22.0 * pu) * np.array([0.52, 1.0, 0.50], dtype=np.float32), 0, 255).astype(np.uint8)
            return _vignette(self.particles.draw(self.meteors.draw(fr, t_rel), t_rel), self.w, self.h, 0.20)
        if self.preset == "chaos_arrow_summon_1080p":
            fr = _crop_cam(self.img_big, self.w, self.h, 1.02 + 0.085 * sp, px, 0.50 - 0.024 * sp)
            pu = 0.5 + 0.5 * math.sin(t_rel * 5.8)
            ys = np.linspace(0.0, 1.0, self.h, dtype=np.float32)[:, None, None] ** 1.35
            fr = np.clip(fr.astype(np.float32) + ys * (22.0 * pu) * np.array([0.52, 0.90, 1.0], dtype=np.float32), 0, 255).astype(np.uint8)
            return _vignette(self.particles.draw(self.meteors.draw(fr, t_rel), t_rel), self.w, self.h, 0.20)
        if self.preset == "wind_blade_aerial_1080p":
            fr = _crop_cam(self.img_big, self.w, self.h, 1.06 - 0.04 * sp, 0.46 + 0.08 * sp, 0.52 - 0.04 * sp)
            pu = 0.5 + 0.5 * math.sin(t_rel * 5.4)
            ys = np.linspace(1.0, 0.0, self.h, dtype=np.float32)[:, None, None] ** 1.4
            fr = np.clip(fr.astype(np.float32) + ys * (18.0 * pu) * np.array([0.82, 1.0, 0.58], dtype=np.float32), 0, 255).astype(np.uint8)
            return _vignette(self.particles.draw(self.meteors.draw(fr, t_rel), t_rel), self.w, self.h, 0.22)
        if self.preset == "tempest_hurricane_summon_1080p":
            fr = _crop_cam(self.img_big, self.w, self.h, 1.02 + 0.085 * sp, px, 0.50 - 0.024 * sp)
            pu = 0.5 + 0.5 * math.sin(t_rel * 6.2)
            ys = np.linspace(0.0, 1.0, self.h, dtype=np.float32)[:, None, None] ** 1.35
            fr = np.clip(fr.astype(np.float32) + ys * (24.0 * pu) * np.array([0.86, 1.0, 0.58], dtype=np.float32), 0, 255).astype(np.uint8)
            return _vignette(self.particles.draw(self.meteors.draw(fr, t_rel), t_rel), self.w, self.h, 0.20)
        if self.preset == "earth_bastion_protect_1080p":
            fr = _crop_cam(self.img_big, self.w, self.h, 1.06 - 0.04 * sp, 0.48 + 0.04 * sp, 0.52 - 0.03 * sp)
            pu = 0.5 + 0.5 * math.sin(t_rel * 4.8)
            ys = np.linspace(0.0, 1.0, self.h, dtype=np.float32)[:, None, None] ** 1.4
            fr = np.clip(fr.astype(np.float32) + ys * (18.0 * pu) * np.array([0.36, 0.78, 1.0], dtype=np.float32), 0, 255).astype(np.uint8)
            return _vignette(self.particles.draw(self.meteors.draw(fr, t_rel), t_rel), self.w, self.h, 0.22)
        if self.preset == "earth_splitter_summon_1080p":
            fr = _crop_cam(self.img_big, self.w, self.h, 1.02 + 0.085 * sp, px, 0.52 - 0.03 * sp)
            pu = 0.5 + 0.5 * math.sin(t_rel * 5.6)
            ys = np.linspace(0.0, 1.0, self.h, dtype=np.float32)[:, None, None] ** 1.3
            fr = np.clip(fr.astype(np.float32) + ys * (24.0 * pu) * np.array([0.32, 0.76, 1.0], dtype=np.float32), 0, 255).astype(np.uint8)
            return _vignette(self.particles.draw(self.meteors.draw(fr, t_rel), t_rel), self.w, self.h, 0.20)
        if self.preset == "spirit_mark_volley_1080p":
            fr = _crop_cam(self.img_big, self.w, self.h, 1.06 - 0.04 * sp, 0.46 + 0.06 * sp, 0.50 - 0.02 * sp)
            pu = 0.5 + 0.5 * math.sin(t_rel * 5.2)
            ys = np.linspace(1.0, 0.0, self.h, dtype=np.float32)[:, None, None] ** 1.4
            fr = np.clip(fr.astype(np.float32) + ys * (18.0 * pu) * np.array([1.0, 0.92, 0.54], dtype=np.float32), 0, 255).astype(np.uint8)
            return _vignette(self.particles.draw(self.meteors.draw(fr, t_rel), t_rel), self.w, self.h, 0.22)
        if self.preset == "cocoon_break_summon_1080p":
            fr = _crop_cam(self.img_big, self.w, self.h, 1.02 + 0.085 * sp, px, 0.50 - 0.024 * sp)
            pu = 0.5 + 0.5 * math.sin(t_rel * 6.0)
            ys = np.linspace(0.0, 1.0, self.h, dtype=np.float32)[:, None, None] ** 1.35
            fr = np.clip(fr.astype(np.float32) + ys * (22.0 * pu) * np.array([1.0, 0.92, 0.58], dtype=np.float32), 0, 255).astype(np.uint8)
            return _vignette(self.particles.draw(self.meteors.draw(fr, t_rel), t_rel), self.w, self.h, 0.20)
        if self.preset == "verno_thorns_surge_1080p":
            fr = _crop_cam(self.img_big, self.w, self.h, 1.06 - 0.04 * sp, 0.46 + 0.06 * sp, 0.50 - 0.02 * sp)
            pu = 0.5 + 0.5 * math.sin(t_rel * 5.0)
            ys = np.linspace(0.0, 1.0, self.h, dtype=np.float32)[:, None, None] ** 1.4
            fr = np.clip(fr.astype(np.float32) + ys * (18.0 * pu) * np.array([0.48, 1.0, 0.64], dtype=np.float32), 0, 255).astype(np.uint8)
            return _vignette(self.particles.draw(self.meteors.draw(fr, t_rel), t_rel), self.w, self.h, 0.22)
        if self.preset == "natures_realm_summon_1080p":
            fr = _crop_cam(self.img_big, self.w, self.h, 1.02 + 0.085 * sp, px, 0.52 - 0.03 * sp)
            pu = 0.5 + 0.5 * math.sin(t_rel * 5.8)
            ys = np.linspace(0.0, 1.0, self.h, dtype=np.float32)[:, None, None] ** 1.3
            fr = np.clip(fr.astype(np.float32) + ys * (22.0 * pu) * np.array([0.52, 1.0, 0.68], dtype=np.float32), 0, 255).astype(np.uint8)
            return _vignette(self.particles.draw(self.meteors.draw(fr, t_rel), t_rel), self.w, self.h, 0.20)
        if self.preset == "baldum_fortitude_charge_1080p":
            fr = _crop_cam(self.img_big, self.w, self.h, 1.06 - 0.04 * sp, 0.46 + 0.06 * sp, 0.50 - 0.02 * sp)
            pu = 0.5 + 0.5 * math.sin(t_rel * 5.0)
            ys = np.linspace(0.0, 1.0, self.h, dtype=np.float32)[:, None, None] ** 1.4
            fr = np.clip(fr.astype(np.float32) + ys * (18.0 * pu) * np.array([0.58, 0.88, 1.0], dtype=np.float32), 0, 255).astype(np.uint8)
            return _vignette(self.particles.draw(self.meteors.draw(fr, t_rel), t_rel), self.w, self.h, 0.22)
        if self.preset == "wild_prison_summon_1080p":
            fr = _crop_cam(self.img_big, self.w, self.h, 1.02 + 0.085 * sp, px, 0.52 - 0.03 * sp)
            pu = 0.5 + 0.5 * math.sin(t_rel * 5.8)
            ys = np.linspace(0.0, 1.0, self.h, dtype=np.float32)[:, None, None] ** 1.3
            fr = np.clip(fr.astype(np.float32) + ys * (22.0 * pu) * np.array([0.60, 0.88, 1.0], dtype=np.float32), 0, 255).astype(np.uint8)
            return _vignette(self.particles.draw(self.meteors.draw(fr, t_rel), t_rel), self.w, self.h, 0.20)
        if self.preset == "krizzix_ambush_bolt_1080p":
            fr = _crop_cam(self.img_big, self.w, self.h, 1.06 - 0.04 * sp, 0.46 + 0.06 * sp, 0.50 - 0.02 * sp)
            pu = 0.5 + 0.5 * math.sin(t_rel * 5.2)
            ys = np.linspace(0.0, 1.0, self.h, dtype=np.float32)[:, None, None] ** 1.4
            fr = np.clip(fr.astype(np.float32) + ys * (18.0 * pu) * np.array([0.85, 1.0, 0.58], dtype=np.float32), 0, 255).astype(np.uint8)
            return _vignette(self.particles.draw(self.meteors.draw(fr, t_rel), t_rel), self.w, self.h, 0.22)
        if self.preset == "camo_smoke_summon_1080p":
            fr = _crop_cam(self.img_big, self.w, self.h, 1.02 + 0.085 * sp, px, 0.52 - 0.03 * sp)
            pu = 0.5 + 0.5 * math.sin(t_rel * 5.8)
            ys = np.linspace(0.0, 1.0, self.h, dtype=np.float32)[:, None, None] ** 1.3
            fr = np.clip(fr.astype(np.float32) + ys * (22.0 * pu) * np.array([0.88, 1.0, 0.62], dtype=np.float32), 0, 255).astype(np.uint8)
            return _vignette(self.particles.draw(self.meteors.draw(fr, t_rel), t_rel), self.w, self.h, 0.20)
        if self.preset == "lokheim_veera_reveal_1080p":
            fr = _crop_cam(self.img_big, self.w, self.h, 1.00 + 0.10 * sp, 0.50 + 0.07 * sp, 0.50 - 0.07 * sp)
            pu = 0.55 + 0.45 * math.sin(t_rel * 3.2)
            yy, xx = np.ogrid[:self.h, :self.w]
            gx, gy = self.w * (0.79 - 0.03 * sp), self.h * (0.23 + 0.02 * sp)
            orb = np.exp(-((xx - gx) ** 2 + (yy - gy) ** 2) / (2.0 * (self.w * 0.16) ** 2)).astype(np.float32)[:, :, None]
            fr = np.clip(fr.astype(np.float32) + orb * (32.0 * pu) * np.array([1.0, 0.25, 0.85], dtype=np.float32), 0, 255).astype(np.uint8)
            return _vignette(self.particles.draw(self.meteors.draw(fr, t_rel), t_rel), self.w, self.h, 0.30)
        elif self.preset in ("battlefield_epic_zoomout", "battlefield_breakout_zoomout", "thunder_aftermath_zoomout", "solar_aftermath_zoomout", "chrono_aftermath_zoomout", "archangel_aftermath_zoomout", "xeniel_aftermath_zoomout", "jinna_aftermath_zoomout", "ignis_aftermath_zoomout", "gildur_aftermath_zoomout", "taara_aftermath_zoomout", "ormarr_aftermath_zoomout", "preyta_aftermath_zoomout", "natalya_aftermath_zoomout", "omen_aftermath_zoomout", "zephys_aftermath_zoomout", "enzo_aftermath_zoomout", "raz_aftermath_zoomout", "kriknak_aftermath_zoomout", "mganga_aftermath_zoomout", "mina_aftermath_zoomout", "zip_aftermath_zoomout", "grakk_aftermath_zoomout", "s2d_aftermath_zoomout", "telannas_aftermath_zoomout", "zill_aftermath_zoomout", "lumburr_aftermath_zoomout", "elandorr_aftermath_zoomout", "verno_aftermath_zoomout", "baldum_aftermath_zoomout", "krizzix_aftermath_zoomout"):
            eo = 1.0 - (1.0 - p) ** 2.1
            fr = self.particles.draw(self.meteors.draw(_crop_cam(self.img_big, self.w, self.h, 1.40 - 0.40 * eo, px, 0.60 - 0.10 * eo), t_rel), t_rel)
            if t_rel >= self.dur - 0.75:
                bl = _smoothstep((t_rel - (self.dur - 0.75)) / 0.75) * 0.42
                fade_col = (196, 255, 214) if self.preset == "krizzix_aftermath_zoomout" else ((196, 232, 252) if self.preset == "baldum_aftermath_zoomout" else ((186, 255, 198) if self.preset == "verno_aftermath_zoomout" else ((242, 245, 198) if self.preset == "elandorr_aftermath_zoomout" else ((145, 224, 252) if self.preset == "lumburr_aftermath_zoomout" else ((218, 255, 224) if self.preset == "zill_aftermath_zoomout" else ((165, 242, 252) if self.preset == "telannas_aftermath_zoomout" else ((146, 232, 168) if self.preset in ("grakk_aftermath_zoomout", "s2d_aftermath_zoomout") else ((242, 224, 148) if self.preset == "zip_aftermath_zoomout" else ((182, 148, 224) if self.preset == "mina_aftermath_zoomout" else ((165, 245, 172) if self.preset == "mganga_aftermath_zoomout" else ((196, 232, 182) if self.preset == "kriknak_aftermath_zoomout" else ((242, 212, 168) if self.preset == "raz_aftermath_zoomout" else ((156, 214, 255) if self.preset == "enzo_aftermath_zoomout" else ((232, 186, 165) if self.preset == "zephys_aftermath_zoomout" else ((118, 128, 224) if self.preset == "omen_aftermath_zoomout" else ((132, 236, 162) if self.preset == "natalya_aftermath_zoomout" else ((145, 228, 165) if self.preset == "preyta_aftermath_zoomout" else ((165, 212, 248) if self.preset == "ormarr_aftermath_zoomout" else ((115, 148, 228) if self.preset == "taara_aftermath_zoomout" else ((145, 224, 255) if self.preset == "gildur_aftermath_zoomout" else ((238, 248, 255) if self.preset == "ignis_aftermath_zoomout" else ((182, 232, 255) if self.preset == "jinna_aftermath_zoomout" else ((195, 238, 255) if self.preset == "xeniel_aftermath_zoomout" else ((232, 246, 252) if self.preset == "archangel_aftermath_zoomout" else ((232, 246, 215) if self.preset == "chrono_aftermath_zoomout" else ((195, 232, 252) if self.preset == "solar_aftermath_zoomout" else ((240, 232, 205) if self.preset == "thunder_aftermath_zoomout" else ((210, 218, 228) if self.preset == "battlefield_breakout_zoomout" else (220, 255, 236)))))))))))))))))))))))))))))
                fr = cv2.addWeighted(fr, 1.0 - bl, np.full_like(fr, fade_col), bl, 0)
            return _vignette(fr, self.w, self.h, 0.26)
        if self.preset == "slow_pull_out_ash":
            return _vignette(self.particles.draw(_mood(_crop_cam(self.img_big, self.w, self.h, 1.08 - 0.07 * sp, px, 0.52 - 0.03 * sp), "cool_aftermath"), t_rel), self.w, self.h, 0.32)
        return _crop_cam(self.img_big, self.w, self.h, 1.0, px, 0.5)


def _build_branding_plate(w: int, h: int, ch: dict[str, Any], font_path: str) -> Image.Image:
    """Render VCH red badge + series_name (top-left), [Fan-Made] tag (top-right),
    and subtle VẠN CHUYỆN watermark (lower-right safe zone), matching socialScamStories."""
    plate = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    dr = ImageDraw.Draw(plate)
    is_landscape = w >= h
    base = min(w, h)

    # 1. Top-left VCH red badge + series name ("AOV - BÌNH NGUYÊN KÝ")
    badge_h = max(24, round(base * (0.034 if is_landscape else 0.032)))
    lf = ImageFont.truetype(font_path, max(14, round(badge_h * 0.62)))
    lt = str(ch.get("logo_text", "VCH"))
    lb = dr.textbbox((0, 0), lt, font=lf)
    tw, th = lb[2] - lb[0], lb[3] - lb[1]
    pad = round(badge_h * 0.45)
    bw = tw + pad * 2
    mx = 48 if is_landscape else round(base * 0.028)
    my = 34 if is_landscape else mx
    logo_rgb = tuple(ch.get("logo_color_rgb", [214, 30, 38]))
    logo_alpha = round(255 * float(ch.get("logo_opacity", 0.88)))
    dr.rounded_rectangle(
        (mx, my, mx + bw, my + badge_h),
        radius=max(4, round(badge_h * 0.22)),
        fill=(*logo_rgb, logo_alpha),
    )
    dr.text(
        (mx + (bw - tw) / 2 - lb[0], my + (badge_h - th) / 2 - lb[1]),
        lt,
        font=lf,
        fill=(255, 255, 255, 255),
    )
    sf = ImageFont.truetype(font_path, max(12, round(badge_h * 0.50)))
    series_name = str(ch.get("series_name", "AOV - BÌNH NGUYÊN KÝ"))
    dr.text(
        (mx + bw + 12, my + badge_h / 2),
        series_name,
        font=sf,
        anchor="lm",
        fill=(255, 255, 255, 215),
        stroke_width=2,
        stroke_fill=(0, 0, 0, 165),
    )

    # 2. Top-right subtle [Fan-Made] anti-impersonation label (aligned cleanly with VCH row)
    tag = str(ch.get("tag", "[Fan-Made]"))
    if tag:
        tf = ImageFont.truetype(font_path, max(12, round(badge_h * 0.46)))
        dr.text(
            (w - mx, my + badge_h / 2),
            tag,
            font=tf,
            anchor="rm",
            fill=(240, 248, 245, 190),
            stroke_width=2,
            stroke_fill=(0, 0, 0, 155),
        )

    # 3. Lower-right subtle VẠN CHUYỆN watermark (inside platform Safe Zone)
    wt = str(ch.get("watermark_text", "VẠN CHUYỆN"))
    wf = ImageFont.truetype(font_path, max(16, round(base * 0.024)))
    wb = dr.textbbox((0, 0), wt, font=wf)
    wx = w - (wb[2] - wb[0]) - (54 if is_landscape else int(base * 0.06))
    wy = (h - 138) if is_landscape else int(h * 0.742)
    wa = float(ch.get("watermark_opacity", 0.24))
    dr.text((wx + 2, wy + 2), wt, font=wf, fill=(0, 0, 0, round(255 * wa * 0.65)))
    dr.text((wx, wy), wt, font=wf, fill=(255, 255, 255, round(255 * wa)))
    return plate


def run_gate4(ep: Episode) -> Path:
    t0 = time.time()
    W, H, FPS = int(ep.channel["canvas"]["width"]), int(ep.channel["canvas"]["height"]), int(ep.channel["canvas"]["fps"])
    sz = ep.channel["safe_zone"]
    ep.staging_dir.mkdir(parents=True, exist_ok=True)
    out_mp4 = ep.staging_mp4
    scenes = ep.data["scenes"]
    total_dur = float(ep.data["duration_sec"])
    total_frames = int(round(total_dur * FPS))

    font_path = find_font(True)
    is_vert = H > W
    fonts = {
        "hook": ImageFont.truetype(font_path, 28 if is_vert else 28),
        "sub": ImageFont.truetype(font_path, 42 if is_vert else 42),
        "wm": ImageFont.truetype(font_path, 22),
        "chap_eye": ImageFont.truetype(font_path, 22 if is_vert else 24),
        "chap_t": ImageFont.truetype(font_path, 46 if is_vert else 56),
        "chap_sub": ImageFont.truetype(font_path, 24 if is_vert else 26),
        "loc": ImageFont.truetype(font_path, 20 if is_vert else 22),
        "outro_t": ImageFont.truetype(font_path, 46 if is_vert else 54),
        "outro_q": ImageFont.truetype(font_path, 34 if is_vert else 34),
        "outro_c": ImageFont.truetype(font_path, 28 if is_vert else 28),
        "outro_l": ImageFont.truetype(font_path, 21 if is_vert else 20),
    }

    cast_raw = load_json(CAST_PATH)["speakers"]
    cast_colors = {}
    for k, v in cast_raw.items():
        rgb = tuple(v.get("subtitle_rgb", [255, 255, 255]))
        cast_colors[k.upper()] = rgb
        cast_colors[str(v.get("label_short", k)).upper()] = rgb
    subs = [(float(ln["start"]), float(ln["start"]) + float(ln["duration"]) + 0.15, ln["text"], ln.get("speaker", ""), ln.get("cast_key", "")) for sc in scenes for ln in sc.get("lines", [])]
    acc_rgb = tuple(ep.data.get("theme_accent_rgb", [76, 235, 160]))
    acc_dark = (max(8, acc_rgb[0] // 10), max(10, acc_rgb[1] // 10), max(12, acc_rgb[2] // 10))

    proc = subprocess.Popen([
        FFMPEG, "-y", "-v", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-i", str(ep.master_audio),
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-movflags", "+faststart", "-shortest",
        str(out_mp4),
    ], stdin=subprocess.PIPE)

    loaders = [_SceneLoader(ep, sc, W, H) for sc in scenes]
    cur_idx = -1
    prev_last = np.zeros((H, W, 3), dtype=np.uint8)
    qa_samples: dict[str, np.ndarray] = {}
    tdurs = {"fade_black": 0.40, "dissolve": 0.40, "whip_pan_right": 0.24, "whip_pan_left": 0.22, "luma_wipe": 0.35, "zoom_punch": 0.24, "fade_white_soft": 0.55}
    outro_cfg = ep.data.get("outro_card", {})
    ch_cfg = {**ep.channel["channel"], **(ep.data.get("branding") or {})}
    branding_plate = _build_branding_plate(W, H, ch_cfg, font_path)

    print(f"[Gate 4] Compositing {total_frames} frames ({total_dur:.2f}s @ {FPS}fps, {W}x{H}) -> {out_mp4}", flush=True)
    for fi in range(total_frames):
        tg = fi / FPS
        si = next((i for i, sc in enumerate(scenes) if sc["start"] <= tg < sc["end"]), len(scenes) - 1)
        if si != cur_idx:
            if cur_idx >= 0:
                prev_last = loaders[cur_idx].render(loaders[cur_idx].dur)
                loaders[cur_idx].unload()
            loaders[si].load()
            cur_idx = si

        ld, sc = loaders[si], scenes[si]
        tr = tg - ld.start
        fr = ld.render(tr)
        tt = sc.get("transition_in", "cut")
        td = tdurs.get(tt, 0.0)
        if tt == "fade_black" and tr < td:
            fr = np.clip(fr.astype(np.float32) * _smoothstep(tr / td), 0, 255).astype(np.uint8)
        elif td > 0 and tr < td and si > 0:
            fr = _blend_trans(prev_last, fr, tt, tr / td, W, H)
        if tg > total_dur - 0.50:
            fr = np.clip(fr.astype(np.float32) * _smoothstep((total_dur - tg) / 0.50), 0, 255).astype(np.uint8)

        img = Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)).convert("RGBA")
        lay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        dr = ImageDraw.Draw(lay)

        # 1. Hook Banner (Safe Zone top)
        if sc.get("hook_banner") and 0.45 <= tg <= 3.85:
            ha = _smoothstep((tg - 0.45) / 0.40) if tg < 0.85 else (_smoothstep((3.85 - tg) / 0.50) if tg > 3.35 else 1.0)
            htxt = sc["hook_banner"]
            bb = dr.textbbox((0, 0), htxt, font=fonts["hook"])
            bw_h, bh_h = bb[2] - bb[0], bb[3] - bb[1]
            x0 = (W - (bw_h + 52)) // 2 if is_vert else int(sz["left_x"])
            y0 = int(sz["top_hook_y"])
            dr.rounded_rectangle([x0, y0, x0 + bw_h + 52, y0 + bh_h + 24], radius=10, fill=(*acc_dark, int(195 * ha)), outline=(*acc_rgb, int(210 * ha)), width=2)
            dr.rectangle([x0, y0, x0 + 7, y0 + bh_h + 24], fill=(*acc_rgb, int(255 * ha)))
            dr.text((x0 + 26, y0 + 10), htxt, font=fonts["hook"], fill=(248, 252, 255, int(255 * ha)))

        # 1b. Theatrical Chapter Card (for Long-Form Featurettes/Movies, upper-center non-overlapping with subtitles)
        cc = sc.get("chapter_card")
        if cc and 0.25 <= tr <= 3.75:
            ca = _smoothstep((tr - 0.25) / 0.45) if tr < 0.70 else (_smoothstep((3.75 - tr) / 0.65) if tr > 3.10 else 1.0)
            eye = str(cc.get("eyebrow", ""))
            ctitle = str(cc.get("title", ""))
            csub = str(cc.get("subtitle", ""))
            cy_base = int(H * 0.26)
            box_w = int(W * 0.54)
            box_h = 158 if csub else 122
            bx0 = (W - box_w) // 2
            dr.rounded_rectangle([bx0, cy_base - 18, bx0 + box_w, cy_base + box_h], radius=14, fill=(8, 10, 16, int(165 * ca)), outline=(*acc_rgb, int(150 * ca)), width=2)
            # Thin golden theatrical rules
            rw = int(box_w * 0.72 * (0.4 + 0.6 * ca))
            rx0 = (W - rw) // 2
            dr.line([(rx0, cy_base - 4), (rx0 + rw, cy_base - 4)], fill=(*acc_rgb, int(215 * ca)), width=2)
            dr.line([(rx0, cy_base + box_h - 14), (rx0 + rw, cy_base + box_h - 14)], fill=(*acc_rgb, int(215 * ca)), width=2)
            if eye:
                eb = dr.textbbox((0, 0), eye, font=fonts["chap_eye"])
                dr.text(((W - (eb[2] - eb[0])) // 2, cy_base + 8), eye, font=fonts["chap_eye"], fill=(*acc_rgb, int(245 * ca)))
            if ctitle:
                tb = dr.textbbox((0, 0), ctitle, font=fonts["chap_t"])
                tx = (W - (tb[2] - tb[0])) // 2
                dr.text((tx + 3, cy_base + 42), ctitle, font=fonts["chap_t"], fill=(0, 0, 0, int(190 * ca)))
                dr.text((tx, cy_base + 39), ctitle, font=fonts["chap_t"], fill=(255, 250, 238, int(255 * ca)))
            if csub:
                sb = dr.textbbox((0, 0), csub, font=fonts["chap_sub"])
                dr.text(((W - (sb[2] - sb[0])) // 2, cy_base + 108), csub, font=fonts["chap_sub"], fill=(215, 224, 232, int(235 * ca)))

        # 1c. Subtle Location / Front Stamp (top-left below VCH bar, 0.35s..3.55s)
        ltag = sc.get("location_tag")
        if ltag and not sc.get("hook_banner") and 0.35 <= tr <= 3.55:
            la = _smoothstep((tr - 0.35) / 0.35) if tr < 0.70 else (_smoothstep((3.55 - tr) / 0.50) if tr > 3.05 else 1.0)
            lb = dr.textbbox((0, 0), ltag, font=fonts["loc"])
            lw_t, lh_t = lb[2] - lb[0], lb[3] - lb[1]
            lx0 = 48 if not is_vert else int(sz["left_x"])
            ly0 = 92 if not is_vert else int(sz["top_hook_y"]) + 10
            dr.rounded_rectangle([lx0, ly0, lx0 + lw_t + 36, ly0 + lh_t + 16], radius=8, fill=(10, 13, 18, int(175 * la)), outline=(*acc_rgb, int(175 * la)), width=1)
            dr.rectangle([lx0, ly0 + 2, lx0 + 5, ly0 + lh_t + 14], fill=(*acc_rgb, int(245 * la)))
            dr.text((lx0 + 18, ly0 + 6), ltag, font=fonts["loc"], fill=(242, 246, 252, int(245 * la)))

        # 2. Boxless Subtitles (Strictly inside platform Safe Zone!)
        for st_s, en_s, txt, spk, ckey in subs:
            if st_s <= tg <= en_s:
                rgb = cast_colors.get(ckey.upper(), cast_colors.get(spk.upper(), (255, 255, 255)))
                max_sw = 820 if is_vert else int((sz["right_x"] - sz["left_x"]) * 0.85)
                lines = _wrap(dr, txt, fonts["sub"], max_sw)
                lh = 56 if is_vert else 54
                yb = int(sz["subtitle_bottom_y"]) - len(lines) * lh
                # Slightly left-shifted center on 9:16 to stay completely clear of TikTok/Shorts right-side icon rail!
                center_x = int(W * 0.46) if is_vert else W // 2
                for li, line in enumerate(lines):
                    lw = dr.textbbox((0, 0), line, font=fonts["sub"], stroke_width=4)[2]
                    lx, ly = max(54, center_x - lw // 2), yb + li * lh
                    dr.text((lx + 3, ly + 4), line, font=fonts["sub"], fill=(0, 0, 0, 195))
                    dr.text((lx, ly), line, font=fonts["sub"], fill=(*rgb, 255), stroke_width=4, stroke_fill=(8, 12, 14, 245))
                break

        # 3. Outro Translucent Fan-Made Teaser & Disclaimer Card (Auto-fitted height for balanced framing!)
        if sc.get("beat_type") == "ending" and tr >= 0.35:
            oa = _smoothstep(min(1.0, (tr - 0.35) / 0.55)) * (_smoothstep((total_dur - tg) / 0.50) if tg > total_dur - 0.50 else 1.0)
            cx0, cx1 = (68, W - 68) if is_vert else (int(W * 0.135), int(W * 0.865))
            inner_w = (cx1 - cx0) - 84
            title_rgb = (min(255, acc_rgb[0] + 65), min(255, acc_rgb[1] + 55), min(255, acc_rgb[2] + 55))
            blocks = [
                (outro_cfg.get("title", ep.data.get("hero", "AOV LORE")), fonts["outro_t"], (*title_rgb, int(255 * oa)), 62, 40),
                (outro_cfg.get("question", "Bình luận vị tướng bạn muốn xem tiếp theo!"), fonts["outro_q"], (255, 255, 255, int(255 * oa)), 46, 32),
                (outro_cfg.get("cta", "Bình luận tên vị tướng bạn muốn xem ở Tập tiếp theo!"), fonts["outro_c"], (255, 224, 150, int(242 * oa)), 40, 56),
                ("[AOV Fan-Made · Dựa trên & Phóng tác] Tác phẩm AI phi thương mại dựa trên cốt truyện gốc và có phóng tác, xâu chuỗi tình tiết từ vũ trụ Liên Quân Mobile (Arena of Valor). Bản quyền gốc thuộc Tencent Games, TiMi Studio Group và Garena.", fonts["outro_l"], (195, 212, 206, int(215 * oa)), 32, 0),
            ]
            wrapped_blocks = [(_wrap(dr, txt, fnt, inner_w, stroke=0), fnt, col, step_y, gap_after) for txt, fnt, col, step_y, gap_after in blocks]
            content_h = sum(len(lns) * step_y + gap_after for lns, _, _, step_y, gap_after in wrapped_blocks)
            pad_top, pad_bot = (74, 62) if is_vert else (64, 54)
            box_h = pad_top + content_h + pad_bot
            center_y = int(H * 0.455) if is_vert else H // 2
            cy0 = max(140, center_y - box_h // 2)
            cy1 = cy0 + box_h
            dr.rounded_rectangle([cx0, cy0, cx1, cy1], radius=24, fill=(*acc_dark, int(215 * oa)), outline=(*acc_rgb, int(205 * oa)), width=3)
            cur_y = cy0 + pad_top
            for lns, fnt, col, step_y, gap_after in wrapped_blocks:
                for line in lns:
                    lw = dr.textbbox((0, 0), line, font=fnt)[2]
                    dr.text(((W - lw) // 2, cur_y), line, font=fnt, fill=col)
                    cur_y += step_y
                cur_y += gap_after

        # 4. Channel Branding Plate (VCH + AOV - BÌNH NGUYÊN KÝ + [Fan-Made] + VẠN CHUYỆN watermark)
        lay = Image.alpha_composite(lay, branding_plate)

        out_bgr = cv2.cvtColor(np.array(Image.alpha_composite(img, lay).convert("RGB")), cv2.COLOR_RGB2BGR)
        if sc["id"] not in qa_samples and tr >= ld.dur * 0.58:
            qa_samples[sc["id"]] = out_bgr.copy()
        proc.stdin.write(out_bgr.tobytes())

    if cur_idx >= 0:
        loaders[cur_idx].unload()
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError("FFmpeg muxing failed in Gate 4")

    # Export multi-panel QA scene sheet
    story = [sc for sc in scenes if sc.get("beat_type") != "ending"]
    cols = 5 if not is_vert else 7
    rows = math.ceil(len(story) / cols)
    tw, th = (384, 216) if not is_vert else (270, 480)
    grid = np.zeros((th * rows, tw * cols, 3), dtype=np.uint8)
    for idx, sc in enumerate(story):
        if sc["id"] in qa_samples:
            tile = cv2.resize(qa_samples[sc["id"]], (tw, th), interpolation=cv2.INTER_AREA)
            cv2.putText(tile, f"{sc['id']} ({sc['motion_level']})", (10, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 0, 0), 4)
            cv2.putText(tile, f"{sc['id']} ({sc['motion_level']})", (10, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (140, 255, 200), 2)
            r_i, c_i = divmod(idx, cols)
            grid[r_i * th : (r_i + 1) * th, c_i * tw : (c_i + 1) * tw] = tile
    cv2.imwrite(str(ep.staging_dir / "qa_scene_sheet.png"), grid)
    for sc in scenes:
        if sc.get("beat_type") == "ending" and sc["id"] in qa_samples:
            cv2.imwrite(str(ep.staging_dir / "qa_outro.png"), qa_samples[sc["id"]])

    print(f"[Gate 4 OK] {out_mp4} ({out_mp4.stat().st_size / (1024*1024):.2f} MB) in {time.time()-t0:.1f}s")
    return out_mp4
