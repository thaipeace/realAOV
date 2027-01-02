"""Gate 3 — Multi-Act Procedural Cinema Score + Royalty-Free SFX + Voice Auto-Ducking (`03_ENGINE/gate3_audio.py`)."""
from __future__ import annotations

import subprocess
from pathlib import Path
import numpy as np
import soundfile as sf

from core import FFMPEG, Episode

SR = 48000


def _env(n: int, attack_s: float, release_s: float) -> np.ndarray:
    e = np.ones(n, dtype=np.float32)
    a, r = min(int(attack_s * SR), n // 2), min(int(release_s * SR), n // 2)
    if a > 0:
        e[:a] = np.linspace(0.0, 1.0, a, dtype=np.float32)
    if r > 0:
        e[-r:] = np.linspace(1.0, 0.0, r, dtype=np.float32)
    return e


def _add(buf: np.ndarray, clip: np.ndarray, start_s: float, gain: float = 1.0, pan: float = 0.0):
    i0 = int(start_s * SR)
    if i0 < 0 or i0 >= len(buf):
        return
    if clip.ndim == 1:
        seg = np.stack([clip * gain * np.sqrt(0.5 * (1.0 - pan)), clip * gain * np.sqrt(0.5 * (1.0 + pan))], axis=1)
    else:
        seg = clip * gain
    end = min(len(buf), i0 + len(seg))
    if end > i0:
        buf[i0:end] += seg[: end - i0]


def _load_48k(path: Path, tmp_dir: Path) -> np.ndarray:
    tmp = tmp_dir / "_tmp_48k.wav"
    subprocess.run([FFMPEG, "-y", "-v", "error", "-i", str(path), "-ar", str(SR), "-ac", "2", str(tmp)], check=True)
    data, _ = sf.read(str(tmp), dtype="float32")
    tmp.unlink(missing_ok=True)
    return data


def _pad(freqs, dur_s: float, att: float = 0.7, rel: float = 0.9, shimmer: float = 0.0) -> np.ndarray:
    n = max(1, int(dur_s * SR))
    t = np.linspace(0.0, dur_s, n, endpoint=False, dtype=np.float32)
    l, r = np.zeros(n, dtype=np.float32), np.zeros(n, dtype=np.float32)
    for idx, f in enumerate(freqs):
        det = 0.0025 * (1 if idx % 2 == 0 else -1)
        vib = 1.0 + 0.002 * np.sin(2 * np.pi * (0.4 + 0.1 * idx) * t)
        sig = (np.sin(2 * np.pi * f * vib * t) + 0.30 * np.sin(4 * np.pi * f * (1 + det) * t) + 0.10 * np.sin(6 * np.pi * f * (1 - det) * t)) / (len(freqs) * 1.15)
        l += sig * (0.65 if idx % 2 == 0 else 0.45)
        r += sig * (0.45 if idx % 2 == 0 else 0.65)
    if shimmer > 0:
        sh = shimmer * np.sin(8 * np.pi * freqs[-1] * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 1.6 * t))
        l += sh * 0.6
        r += sh * 0.6
    e = _env(n, att, rel)
    return np.stack([l * e, r * e], axis=1)


def _boom(dur_s: float = 1.8, f0: float = 120.0, f1: float = 34.0) -> np.ndarray:
    n = max(1, int(dur_s * SR))
    t = np.linspace(0.0, dur_s, n, endpoint=False, dtype=np.float32)
    ph = 2 * np.pi * np.cumsum(f0 * (f1 / f0) ** np.clip(t / (dur_s * 0.55), 0, 1)) / SR
    punch = np.random.default_rng(7).standard_normal(n).astype(np.float32) * np.exp(-t * 22.0) * 0.35
    return (np.sin(ph) * np.exp(-t * 2.6) + punch).astype(np.float32)


def _whoosh(dur_s: float = 2.0, seed: int = 42, intensity: float = 1.0) -> np.ndarray:
    n = max(1, int(dur_s * SR))
    t = np.linspace(0.0, dur_s, n, endpoint=False, dtype=np.float32)
    w = np.random.default_rng(seed).standard_normal(n).astype(np.float32)
    spec = np.fft.rfft(w)
    f = np.fft.rfftfreq(n, 1.0 / SR)
    bp = np.exp(-0.5 * ((f - 420.0) / 340.0) ** 2) + 0.45 * np.exp(-0.5 * ((f - 1250.0) / 550.0) ** 2)
    sig = np.fft.irfft(spec * bp, n).astype(np.float32)
    sig /= max(np.max(np.abs(sig)), 1e-6)
    return (sig * (np.sin(np.pi * t / dur_s) ** 1.4) * (0.72 + 0.28 * np.sin(2 * np.pi * 2.2 * t)) * intensity).astype(np.float32)


def _riser(dur_s: float = 3.0, f0: float = 95.0, f1: float = 540.0) -> np.ndarray:
    n = max(1, int(dur_s * SR))
    t = np.linspace(0.0, dur_s, n, endpoint=False, dtype=np.float32)
    p = t / dur_s
    ph = 2 * np.pi * np.cumsum(f0 * (f1 / f0) ** (p ** 1.6)) / SR
    noise = np.random.default_rng(19).standard_normal(n).astype(np.float32) * 0.16
    return ((0.55 * np.sin(ph) + 0.25 * np.sin(2 * ph) + noise) * (p ** 2.2) * _env(n, 0.05, 0.08)).astype(np.float32)


def _fire(dur_s: float) -> np.ndarray:
    n = max(1, int(dur_s * SR))
    rng = np.random.default_rng(101)
    w = rng.standard_normal(n).astype(np.float32)
    spec = np.fft.rfft(w)
    f = np.fft.rfftfreq(n, 1.0 / SR)
    rumble = np.fft.irfft(spec / (1.0 + (f / 320.0) ** 2), n).astype(np.float32)
    rumble /= max(np.max(np.abs(rumble)), 1e-6)
    cr = np.zeros(n, dtype=np.float32)
    for _ in range(int(dur_s * 14)):
        pos = rng.integers(0, max(1, n - 400))
        ln = rng.integers(40, 220)
        cr[pos : pos + ln] += rng.standard_normal(ln).astype(np.float32) * np.exp(-np.linspace(0, 6, ln)) * 0.45
    return ((rumble * 0.42 + cr * 0.32) * _env(n, 0.3, 0.4)).astype(np.float32)


def _note(freq: float, dur_s: float, vib_hz: float = 4.5) -> np.ndarray:
    n = max(1, int(dur_s * SR))
    t = np.linspace(0.0, dur_s, n, endpoint=False, dtype=np.float32)
    v = 1.0 + 0.004 * np.sin(2 * np.pi * vib_hz * t) * np.clip(t / 0.35, 0, 1)
    sig = 0.72 * np.sin(2 * np.pi * freq * v * t) + 0.20 * np.sin(4 * np.pi * freq * v * t) + 0.08 * np.sin(6 * np.pi * freq * v * t)
    return (sig * _env(n, 0.12, 0.35)).astype(np.float32)


def _lightning_crack(dur_s: float = 0.85, seed: int = 2020) -> np.ndarray:
    """High-voltage electric whip snap + jagged plasma crackle decay."""
    n = max(1, int(dur_s * SR))
    t = np.linspace(0.0, dur_s, n, endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(seed)
    w = rng.standard_normal(n).astype(np.float32)
    spec = np.fft.rfft(w)
    f = np.fft.rfftfreq(n, 1.0 / SR)
    bp = np.exp(-0.5 * ((f - 2800.0) / 1400.0) ** 2) + 0.55 * np.exp(-0.5 * ((f - 6200.0) / 1800.0) ** 2)
    z = np.fft.irfft(spec * bp, n).astype(np.float32)
    z /= max(np.max(np.abs(z)), 1e-6)
    snap = z * np.exp(-t * 14.0) * 0.90
    cr = np.zeros(n, dtype=np.float32)
    for _ in range(int(dur_s * 28)):
        pos = int(rng.integers(0, max(1, n - 240)))
        ln = int(rng.integers(35, 190))
        cr[pos : pos + ln] += rng.standard_normal(ln).astype(np.float32) * np.exp(-np.linspace(0, 7, ln)) * 0.55
    buzz = np.sin(2 * np.pi * 165.0 * t + 3.5 * np.sin(2 * np.pi * 55.0 * t)) * np.exp(-t * 5.2) * 0.24
    return (snap + cr * np.exp(-t * 2.4) + buzz).astype(np.float32)


def _arrow_snap(dur_s: float = 0.34, pitch_mul: float = 1.0, seed: int = 2120) -> np.ndarray:
    """Crisp taut bowstring twang + high-speed radiant solar arrow zip."""
    n = max(1, int(dur_s * SR))
    t = np.linspace(0.0, dur_s, n, endpoint=False, dtype=np.float32)
    twang = (np.sin(2 * np.pi * 240.0 * pitch_mul * t) * 0.55 + np.sin(2 * np.pi * 620.0 * pitch_mul * t) * 0.30) * np.exp(-t * 18.0)
    rng = np.random.default_rng(seed)
    w = rng.standard_normal(n).astype(np.float32)
    spec = np.fft.rfft(w)
    f = np.fft.rfftfreq(n, 1.0 / SR)
    bp = np.exp(-0.5 * ((f - 3200.0 * pitch_mul) / 1100.0) ** 2)
    zip_s = np.fft.irfft(spec * bp, n).astype(np.float32)
    zip_s /= max(np.max(np.abs(zip_s)), 1e-6)
    chime = np.sin(2 * np.pi * 1760.0 * pitch_mul * t) * np.exp(-t * 11.0) * 0.16
    return (twang * 0.65 + zip_s * np.sin(np.pi * t / dur_s) * 0.55 + chime).astype(np.float32)


def _chrono_chime(dur_s: float = 1.4, base_hz: float = 523.25) -> np.ndarray:
    """Celestial astronomical clock bell resonance + crystalline time-lock overtones."""
    n = max(1, int(dur_s * SR))
    t = np.linspace(0.0, dur_s, n, endpoint=False, dtype=np.float32)
    bell = (
        0.55 * np.sin(2 * np.pi * base_hz * t) * np.exp(-t * 2.2)
        + 0.28 * np.sin(2 * np.pi * base_hz * 2.003 * t) * np.exp(-t * 3.8)
        + 0.14 * np.sin(2 * np.pi * base_hz * 3.01 * t) * np.exp(-t * 5.6)
        + 0.08 * np.sin(2 * np.pi * base_hz * 4.52 * t) * np.exp(-t * 7.5)
    )
    tick = np.sin(2 * np.pi * 2400.0 * t) * np.exp(-t * 48.0) * 0.35
    return (bell + tick).astype(np.float32)


def _shield_clang(dur_s: float = 1.25, base_hz: float = 392.0, seed: int = 2420) -> np.ndarray:
    """Heavy metallic celestial shield block + crystalline sacred rune ring."""
    n = max(1, int(dur_s * SR))
    t = np.linspace(0.0, dur_s, n, endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(seed)
    hit = rng.standard_normal(n).astype(np.float32) * np.exp(-t * 34.0) * 0.55
    metal = (
        0.52 * np.sin(2 * np.pi * base_hz * t) * np.exp(-t * 3.2)
        + 0.30 * np.sin(2 * np.pi * base_hz * 2.41 * t) * np.exp(-t * 5.0)
        + 0.18 * np.sin(2 * np.pi * base_hz * 3.87 * t) * np.exp(-t * 7.2)
        + 0.12 * np.sin(2 * np.pi * base_hz * 5.12 * t) * np.exp(-t * 9.5)
    )
    return ((hit + metal) * _env(n, 0.004, 0.15)).astype(np.float32)


def _celestial_horn(dur_s: float = 2.0, base_hz: float = 146.83) -> np.ndarray:
    """Heroic cathedral brass fanfare swell for Xeniel's Angelic Splendor."""
    n = max(1, int(dur_s * SR))
    t = np.linspace(0.0, dur_s, n, endpoint=False, dtype=np.float32)
    vib = 1.0 + 0.003 * np.sin(2 * np.pi * 4.2 * t) * np.clip(t / 0.4, 0, 1)
    sig = (
        0.48 * np.sin(2 * np.pi * base_hz * vib * t)
        + 0.34 * np.sin(2 * np.pi * base_hz * 2.0 * vib * t)
        + 0.22 * np.sin(2 * np.pi * base_hz * 3.0 * vib * t)
        + 0.12 * np.sin(2 * np.pi * base_hz * 4.0 * vib * t)
        + 0.06 * np.sin(2 * np.pi * base_hz * 5.0 * vib * t)
    )
    return (np.tanh(sig * 1.15) * 0.72 * _env(n, 0.22, 0.55)).astype(np.float32)


def _temple_bell(dur_s: float = 2.6, base_hz: float = 130.81) -> np.ndarray:
    """Deep bronze Zen monastery temple bell strike + long shimmering harmonic hum."""
    n = max(1, int(dur_s * SR))
    t = np.linspace(0.0, dur_s, n, endpoint=False, dtype=np.float32)
    strike = np.random.default_rng(2520).standard_normal(n).astype(np.float32) * np.exp(-t * 36.0) * 0.24
    bell = (
        0.54 * np.sin(2 * np.pi * base_hz * t) * np.exp(-t * 1.15)
        + 0.30 * np.sin(2 * np.pi * base_hz * 2.002 * t) * np.exp(-t * 2.05)
        + 0.18 * np.sin(2 * np.pi * base_hz * 2.756 * t) * np.exp(-t * 3.10)
        + 0.12 * np.sin(2 * np.pi * base_hz * 4.07 * t) * np.exp(-t * 4.60)
        + 0.06 * np.sin(2 * np.pi * base_hz * 5.42 * t) * np.exp(-t * 6.40)
    )
    return ((strike + bell) * _env(n, 0.008, 0.28)).astype(np.float32)


def _white_flame_roar(dur_s: float = 1.9, seed: int = 2620) -> np.ndarray:
    """Purifying sacred White Holy Flame surge + celestial crystalline shimmer."""
    n = max(1, int(dur_s * SR))
    t = np.linspace(0.0, dur_s, n, endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(seed)
    w = rng.standard_normal(n).astype(np.float32)
    spec = np.fft.rfft(w)
    f = np.fft.rfftfreq(n, 1.0 / SR)
    bp = np.exp(-0.5 * ((f - 360.0) / 280.0) ** 2) + 0.50 * np.exp(-0.5 * ((f - 1800.0) / 950.0) ** 2)
    roar = np.fft.irfft(spec * bp, n).astype(np.float32)
    roar /= max(np.max(np.abs(roar)), 1e-6)
    shimmer = (
        0.26 * np.sin(2 * np.pi * 880.0 * t)
        + 0.18 * np.sin(2 * np.pi * 1318.51 * t)
        + 0.12 * np.sin(2 * np.pi * 1760.0 * t)
    ) * np.exp(-t * 1.8)
    env = _env(n, 0.08, 0.45) * (0.65 + 0.35 * np.sin(np.pi * t / dur_s))
    return ((roar * 0.62 + shimmer) * env).astype(np.float32)


def _golden_gong(dur_s: float = 2.4, base_hz: float = 164.81, seed: int = 2720) -> np.ndarray:
    """Imperial molten-gold chime-gong strike + rich metallic coin-ring overtones for Gildur."""
    n = max(1, int(dur_s * SR))
    t = np.linspace(0.0, dur_s, n, endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(seed)
    strike = rng.standard_normal(n).astype(np.float32) * np.exp(-t * 32.0) * 0.34
    gong = (
        0.52 * np.sin(2 * np.pi * base_hz * t) * np.exp(-t * 1.45)
        + 0.30 * np.sin(2 * np.pi * base_hz * 1.998 * t) * np.exp(-t * 2.30)
        + 0.20 * np.sin(2 * np.pi * base_hz * 3.015 * t) * np.exp(-t * 3.55)
        + 0.14 * np.sin(2 * np.pi * base_hz * 4.78 * t) * np.exp(-t * 5.20)
        + 0.09 * np.sin(2 * np.pi * base_hz * 6.92 * t) * np.exp(-t * 7.80)
    )
    return ((strike + gong) * _env(n, 0.006, 0.24)).astype(np.float32)


def _forge_hammer_slam(dur_s: float = 2.0, base_hz: float = 110.0, seed: int = 2820) -> np.ndarray:
    """Colossal Iron-Mountain black-steel anvil strike + seismic ground crunch for Taara."""
    n = max(1, int(dur_s * SR))
    t = np.linspace(0.0, dur_s, n, endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(seed)
    crunch = rng.standard_normal(n).astype(np.float32) * np.exp(-t * 26.0) * 0.56
    anvil = (
        0.58 * np.sin(2 * np.pi * base_hz * t) * np.exp(-t * 2.4)
        + 0.32 * np.sin(2 * np.pi * base_hz * 2.76 * t) * np.exp(-t * 4.2)
        + 0.20 * np.sin(2 * np.pi * base_hz * 4.92 * t) * np.exp(-t * 6.8)
        + 0.12 * np.sin(2 * np.pi * base_hz * 7.35 * t) * np.exp(-t * 9.5)
    )
    sub = np.sin(2 * np.pi * (82.0 * np.exp(-t * 3.8) + 26.0) * t) * np.exp(-t * 2.1) * 0.65
    return (np.tanh((crunch + anvil + sub) * 1.1) * 0.85 * _env(n, 0.003, 0.22)).astype(np.float32)


def _molten_steel_roar(dur_s: float = 2.2, seed: int = 2830) -> np.ndarray:
    """Incandescent forge-furnace Thân Thể Thép regeneration surge + sizzling molten steel hiss."""
    n = max(1, int(dur_s * SR))
    t = np.linspace(0.0, dur_s, n, endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(seed)
    w = rng.standard_normal(n).astype(np.float32)
    spec = np.fft.rfft(w)
    f = np.fft.rfftfreq(n, 1.0 / SR)
    bp = np.exp(-0.5 * ((f - 240.0) / 190.0) ** 2) + 0.45 * np.exp(-0.5 * ((f - 1450.0) / 720.0) ** 2)
    roar = np.fft.irfft(spec * bp, n).astype(np.float32)
    roar /= max(np.max(np.abs(roar)), 1e-6)
    pulse = (
        0.38 * np.sin(2 * np.pi * 110.0 * t)
        + 0.24 * np.sin(2 * np.pi * 164.81 * t)
        + 0.14 * np.sin(2 * np.pi * 220.0 * t)
    ) * (0.6 + 0.4 * np.sin(2 * np.pi * 5.2 * t)) * np.exp(-t * 1.1)
    env = _env(n, 0.06, 0.42) * (0.65 + 0.35 * np.sin(np.pi * t / dur_s))
    return ((roar * 0.66 + pulse * 0.48) * env).astype(np.float32)


def _viking_warhorn(dur_s: float = 2.6, base_hz: float = 98.0, seed: int = 2920) -> np.ndarray:
    """Deep roaring Nordic Bloody-Axe warhorn brass call with gritty Nordic overtones for Ormarr."""
    n = max(1, int(dur_s * SR))
    t = np.linspace(0.0, dur_s, n, endpoint=False, dtype=np.float32)
    pitch = base_hz * (0.94 + 0.06 * np.clip(t / 0.28, 0.0, 1.0))
    vib = 1.0 + 0.005 * np.sin(2 * np.pi * 4.6 * t) * np.clip(t / 0.35, 0.0, 1.0)
    ph = 2 * np.pi * np.cumsum(pitch * vib) / SR
    horn = (
        0.52 * np.sin(ph)
        + 0.34 * np.sin(2.0 * ph)
        + 0.24 * np.sin(3.0 * ph)
        + 0.14 * np.sin(4.0 * ph)
        + 0.08 * np.sin(5.0 * ph)
    )
    rng = np.random.default_rng(seed)
    breath = rng.standard_normal(n).astype(np.float32) * 0.04
    return (np.tanh((horn + breath) * 1.35) * 0.72 * _env(n, 0.18, 0.55)).astype(np.float32)


def _nordic_stun_slam(dur_s: float = 1.8, base_hz: float = 130.81, seed: int = 2930) -> np.ndarray:
    """Heavy oak-and-iron warhammer impact + golden Man Lực electric stun crack for Ormarr."""
    n = max(1, int(dur_s * SR))
    t = np.linspace(0.0, dur_s, n, endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(seed)
    thud = rng.standard_normal(n).astype(np.float32) * np.exp(-t * 28.0) * 0.58
    sub = np.sin(2 * np.pi * (95.0 * np.exp(-t * 4.2) + 28.0) * t) * np.exp(-t * 2.2) * 0.68
    stun = (
        0.46 * np.sin(2 * np.pi * base_hz * t) * np.exp(-t * 3.0)
        + 0.28 * np.sin(2 * np.pi * base_hz * 2.52 * t) * np.exp(-t * 5.2)
        + 0.18 * np.sin(2 * np.pi * base_hz * 5.84 * t) * np.exp(-t * 8.5)
    )
    return (np.tanh((thud + sub + stun) * 1.15) * 0.84 * _env(n, 0.003, 0.20)).astype(np.float32)


def _wyvern_roar(dur_s: float = 2.4, seed: int = 3020) -> np.ndarray:
    """Eerie resonant skeletal Plague Wyvern screech-roar + ghostly wind sweep for Preyta."""
    n = max(1, int(dur_s * SR))
    t = np.linspace(0.0, dur_s, n, endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(seed)
    pitch = 155.0 * np.exp(-t * 0.42) + 62.0
    fm = 1.0 + 0.18 * np.sin(2 * np.pi * 24.0 * t)
    ph = 2 * np.pi * np.cumsum(pitch * fm) / SR
    growl = 0.52 * np.sin(ph) + 0.30 * np.sin(2.03 * ph) + 0.18 * np.sin(3.41 * ph)
    w = rng.standard_normal(n).astype(np.float32)
    spec = np.fft.rfft(w)
    f = np.fft.rfftfreq(n, 1.0 / SR)
    bp = np.exp(-0.5 * ((f - 620.0) / 340.0) ** 2) + 0.50 * np.exp(-0.5 * ((f - 1850.0) / 680.0) ** 2)
    hiss = np.fft.irfft(spec * bp, n).astype(np.float32)
    hiss /= max(np.max(np.abs(hiss)), 1e-6)
    return (np.tanh((growl * 0.62 + hiss * 0.48) * 1.2) * 0.72 * _env(n, 0.14, 0.48)).astype(np.float32)


def _plague_acid_burst(dur_s: float = 1.8, seed: int = 3030) -> np.ndarray:
    """Corrosive necrotic Bom Hoại Tử plasma detonation + sizzling emerald acid miasma."""
    n = max(1, int(dur_s * SR))
    t = np.linspace(0.0, dur_s, n, endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(seed)
    w = rng.standard_normal(n).astype(np.float32)
    spec = np.fft.rfft(w)
    f = np.fft.rfftfreq(n, 1.0 / SR)
    bp = np.exp(-0.5 * ((f - 2600.0) / 1350.0) ** 2) + 0.45 * np.exp(-0.5 * ((f - 520.0) / 260.0) ** 2)
    sizz = np.fft.irfft(spec * bp, n).astype(np.float32)
    sizz /= max(np.max(np.abs(sizz)), 1e-6)
    sub = np.sin(2 * np.pi * (120.0 * np.exp(-t * 3.8) + 28.0) * t) * np.exp(-t * 2.0) * 0.62
    eerie = np.sin(2 * np.pi * 311.13 * t) * np.exp(-t * 2.8) * 0.22
    return ((sizz * 0.54 * np.exp(-t * 1.5) + sub + eerie) * _env(n, 0.01, 0.35)).astype(np.float32)


def _nether_beast_hiss(dur_s: float = 2.0, seed: int = 3120) -> np.ndarray:
    """Fierce serpentine Độc Nha Thú nether hiss-roar + demonic spirit shimmer for Natalya."""
    n = max(1, int(dur_s * SR))
    t = np.linspace(0.0, dur_s, n, endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(seed)
    pitch = 230.0 * np.exp(-t * 0.55) + 92.0
    fm = 1.0 + 0.22 * np.sin(2 * np.pi * 34.0 * t)
    ph = 2 * np.pi * np.cumsum(pitch * fm) / SR
    snarl = 0.48 * np.sin(ph) + 0.32 * np.sin(2.47 * ph) + 0.20 * np.sin(3.93 * ph)
    w = rng.standard_normal(n).astype(np.float32)
    spec = np.fft.rfft(w)
    f = np.fft.rfftfreq(n, 1.0 / SR)
    bp = np.exp(-0.5 * ((f - 3100.0) / 1200.0) ** 2) + 0.55 * np.exp(-0.5 * ((f - 1100.0) / 480.0) ** 2)
    hiss = np.fft.irfft(spec * bp, n).astype(np.float32)
    hiss /= max(np.max(np.abs(hiss)), 1e-6)
    return (np.tanh((snarl * 0.55 + hiss * 0.56) * 1.25) * 0.72 * _env(n, 0.08, 0.42)).astype(np.float32)


def _death_laser_beam(dur_s: float = 2.8, seed: int = 3130) -> np.ndarray:
    """Roaring continuous Tia Sáng Tử Vong emerald nether-laser beam + crackling plasma arcs."""
    n = max(1, int(dur_s * SR))
    t = np.linspace(0.0, dur_s, n, endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(seed)
    f_core = 148.0 + 36.0 * np.sin(2 * np.pi * 4.5 * t)
    ph = 2 * np.pi * np.cumsum(f_core) / SR
    beam = 0.46 * np.sin(ph) + 0.30 * np.sin(2.0 * ph) + 0.22 * np.sin(4.02 * ph) + 0.14 * np.sin(7.05 * ph)
    sub = 0.42 * np.sin(2 * np.pi * (55.0 + 18.0 * np.exp(-t * 1.6)) * t)
    w = rng.standard_normal(n).astype(np.float32)
    spec = np.fft.rfft(w)
    f = np.fft.rfftfreq(n, 1.0 / SR)
    bp = np.exp(-0.5 * ((f - 2200.0) / 1100.0) ** 2) + 0.48 * np.exp(-0.5 * ((f - 480.0) / 240.0) ** 2)
    crackle = np.fft.irfft(spec * bp, n).astype(np.float32)
    crackle /= max(np.max(np.abs(crackle)), 1e-6)
    return (np.tanh((beam * 0.56 + sub * 0.50 + crackle * 0.44) * 1.35) * 0.78 * _env(n, 0.05, 0.36)).astype(np.float32)


def _demon_chain_lash(dur_s: float = 1.8, seed: int = 3220) -> np.ndarray:
    """Razor-metallic crimson chain whip snap + heavy iron shackle lock for Omen (`Sát Kiếm` / `Sát Vực`)."""
    n = max(1, int(dur_s * SR))
    t = np.linspace(0.0, dur_s, n, endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(seed)
    w = rng.standard_normal(n).astype(np.float32)
    spec = np.fft.rfft(w)
    f = np.fft.rfftfreq(n, 1.0 / SR)
    bp = np.exp(-0.5 * ((f - 3600.0) / 1400.0) ** 2) + 0.52 * np.exp(-0.5 * ((f - 1450.0) / 520.0) ** 2)
    chain = np.fft.irfft(spec * bp, n).astype(np.float32)
    chain /= max(np.max(np.abs(chain)), 1e-6)
    clink = (0.45 * np.sin(2 * np.pi * 880.0 * t) + 0.32 * np.sin(2 * np.pi * 1345.0 * t) + 0.23 * np.sin(2 * np.pi * 2180.0 * t)) * np.exp(-t * 3.2)
    sub = np.sin(2 * np.pi * (140.0 * np.exp(-t * 4.5) + 32.0) * t) * np.exp(-t * 2.4) * 0.55
    return (np.tanh((chain * 0.58 * np.exp(-t * 1.4) + clink * 0.42 + sub) * 1.25) * 0.78 * _env(n, 0.008, 0.32)).astype(np.float32)


def _abyssal_blade_flurry(dur_s: float = 2.4, seed: int = 3230) -> np.ndarray:
    """Rapid-fire twin forearm scythe-blade slashes + razor steel shriek for Omen (`Sát Khí` flurry)."""
    n = max(1, int(dur_s * SR))
    t = np.linspace(0.0, dur_s, n, endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(seed)
    w = rng.standard_normal(n).astype(np.float32)
    spec = np.fft.rfft(w)
    f = np.fft.rfftfreq(n, 1.0 / SR)
    bp = np.exp(-0.5 * ((f - 2800.0) / 1200.0) ** 2) + 0.48 * np.exp(-0.5 * ((f - 950.0) / 360.0) ** 2)
    swish = np.fft.irfft(spec * bp, n).astype(np.float32)
    swish /= max(np.max(np.abs(swish)), 1e-6)
    pulse = np.maximum(0.0, np.sin(2 * np.pi * 4.8 * t)) ** 2.2
    ring = (0.50 * np.sin(2 * np.pi * 620.0 * t) + 0.35 * np.sin(2 * np.pi * 1490.0 * t)) * pulse
    sub = 0.48 * np.sin(2 * np.pi * (88.0 + 30.0 * pulse) * t) * (0.4 + 0.6 * pulse)
    return (np.tanh((swish * (0.35 + 0.65 * pulse) + ring * 0.36 + sub) * 1.3) * 0.78 * _env(n, 0.02, 0.30)).astype(np.float32)


def _doomspear_pierce(dur_s: float = 1.6, seed: int = 3320) -> np.ndarray:
    """High-velocity steel Doomspear dash-pierce + electric blue-violet crackle for Zephys (`Đâm Lao` / `Liên Kích`)."""
    n = max(1, int(dur_s * SR))
    t = np.linspace(0.0, dur_s, n, endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(seed)
    w = rng.standard_normal(n).astype(np.float32)
    spec = np.fft.rfft(w)
    f = np.fft.rfftfreq(n, 1.0 / SR)
    bp = np.exp(-0.5 * ((f - 3200.0) / 1300.0) ** 2) + 0.50 * np.exp(-0.5 * ((f - 980.0) / 380.0) ** 2)
    zip_s = np.fft.irfft(spec * bp, n).astype(np.float32)
    zip_s /= max(np.max(np.abs(zip_s)), 1e-6)
    chirp = np.sin(2 * np.pi * (920.0 * np.exp(-t * 4.2) + 210.0) * t) * np.exp(-t * 2.2) * 0.48
    sub = np.sin(2 * np.pi * (150.0 * np.exp(-t * 5.0) + 34.0) * t) * np.exp(-t * 2.6) * 0.56
    return (np.tanh((zip_s * 0.54 * np.exp(-t * 1.6) + chirp + sub) * 1.25) * 0.78 * _env(n, 0.006, 0.28)).astype(np.float32)


def _skystrike_thunder_slam(dur_s: float = 2.6, seed: int = 3330) -> np.ndarray:
    """Meteoric aerial Không Kích spear impact + sapphire-violet thunderbolt crater shockwave for Zephys."""
    n = max(1, int(dur_s * SR))
    t = np.linspace(0.0, dur_s, n, endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(seed)
    w = rng.standard_normal(n).astype(np.float32)
    spec = np.fft.rfft(w)
    f = np.fft.rfftfreq(n, 1.0 / SR)
    bp = np.exp(-0.5 * ((f - 1800.0) / 1100.0) ** 2) + 0.65 * np.exp(-0.5 * ((f - 280.0) / 160.0) ** 2)
    crack = np.fft.irfft(spec * bp, n).astype(np.float32)
    crack /= max(np.max(np.abs(crack)), 1e-6)
    sub = np.sin(2 * np.pi * (165.0 * np.exp(-t * 3.4) + 24.0) * t) * np.exp(-t * 1.4) * 0.72
    ring = (0.42 * np.sin(2 * np.pi * 493.88 * t) + 0.28 * np.sin(2 * np.pi * 739.99 * t)) * np.exp(-t * 2.2)
    return (np.tanh((crack * 0.58 * np.exp(-t * 1.2) + sub + ring * 0.34) * 1.35) * 0.82 * _env(n, 0.005, 0.42)).astype(np.float32)


def _chain_sickle_whip(dur_s: float = 1.6, seed: int = 3420) -> np.ndarray:
    """High-tension steel chain rattle + razor-sharp curved sickle whip crack for Enzo (`Câu Hồn` / `Truy Bức`)."""
    n = max(1, int(dur_s * SR))
    t = np.linspace(0.0, dur_s, n, endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(seed)
    w = rng.standard_normal(n).astype(np.float32)
    spec = np.fft.rfft(w)
    f = np.fft.rfftfreq(n, 1.0 / SR)
    bp = np.exp(-0.5 * ((f - 4600.0) / 1600.0) ** 2) + 0.55 * np.exp(-0.5 * ((f - 1650.0) / 520.0) ** 2)
    rattle = np.fft.irfft(spec * bp, n).astype(np.float32)
    rattle /= max(np.max(np.abs(rattle)), 1e-6)
    links = (0.45 + 0.55 * (np.abs(np.sin(2 * np.pi * 19.0 * t)) ** 1.6)) * np.exp(-t * 1.45)
    ring = (0.42 * np.sin(2 * np.pi * 1174.66 * t) + 0.28 * np.sin(2 * np.pi * 1760.0 * t)) * np.exp(-t * 3.0)
    snap = np.sin(2 * np.pi * (185.0 * np.exp(-t * 6.5) + 42.0) * t) * np.exp(-t * 3.2) * 0.52
    return (np.tanh((rattle * 0.56 * links + ring * 0.34 + snap) * 1.28) * 0.78 * _env(n, 0.005, 0.26)).astype(np.float32)


def _execution_slash_burst(dur_s: float = 2.6, seed: int = 3430) -> np.ndarray:
    """Phantom-speed Hành Quyết twin silver-sickle crescent cleave + golden-crimson cathedral shockwave for Enzo."""
    n = max(1, int(dur_s * SR))
    t = np.linspace(0.0, dur_s, n, endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(seed)
    w = rng.standard_normal(n).astype(np.float32)
    spec = np.fft.rfft(w)
    f = np.fft.rfftfreq(n, 1.0 / SR)
    bp = np.exp(-0.5 * ((f - 3600.0) / 1500.0) ** 2) + 0.60 * np.exp(-0.5 * ((f - 780.0) / 340.0) ** 2)
    slice_n = np.fft.irfft(spec * bp, n).astype(np.float32)
    slice_n /= max(np.max(np.abs(slice_n)), 1e-6)
    blade_ring = (0.44 * np.sin(2 * np.pi * 880.0 * t) + 0.34 * np.sin(2 * np.pi * 1318.51 * t) + 0.22 * np.sin(2 * np.pi * 2093.0 * t)) * np.exp(-t * 2.1)
    sub = np.sin(2 * np.pi * (170.0 * np.exp(-t * 3.6) + 26.0) * t) * np.exp(-t * 1.45) * 0.70
    return (np.tanh((slice_n * 0.56 * np.exp(-t * 1.3) + blade_ring * 0.42 + sub) * 1.32) * 0.80 * _env(n, 0.005, 0.40)).astype(np.float32)


def _flame_fist_whoosh(dur_s: float = 1.6, seed: int = 3520) -> np.ndarray:
    """Explosive fiery boxing chi punch + roaring ember vacuum blast for Raz (`Cú Đấm Chân Không` / `Cú Đấm Thăng Hoa`)."""
    n = max(1, int(dur_s * SR))
    t = np.linspace(0.0, dur_s, n, endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(seed)
    w = rng.standard_normal(n).astype(np.float32)
    spec = np.fft.rfft(w)
    f = np.fft.rfftfreq(n, 1.0 / SR)
    bp = np.exp(-0.5 * ((f - 1400.0) / 850.0) ** 2) + 0.65 * np.exp(-0.5 * ((f - 380.0) / 210.0) ** 2)
    roar = np.fft.irfft(spec * bp, n).astype(np.float32)
    roar /= max(np.max(np.abs(roar)), 1e-6)
    punch = np.sin(2 * np.pi * (210.0 * np.exp(-t * 5.8) + 42.0) * t) * np.exp(-t * 2.4) * 0.72
    crackle = np.sin(2 * np.pi * (640.0 * np.exp(-t * 3.8) + 180.0) * t) * np.exp(-t * 2.8) * 0.36
    return (np.tanh((roar * 0.56 * np.exp(-t * 1.4) + punch + crackle) * 1.30) * 0.80 * _env(n, 0.005, 0.28)).astype(np.float32)


def _inferno_flurry_impact(dur_s: float = 2.6, seed: int = 3530) -> np.ndarray:
    """Colossal twin-fist Tả Xung Hữu Đột blazing shockwave + shattering dark armor + heroic Norman brass surge for Raz."""
    n = max(1, int(dur_s * SR))
    t = np.linspace(0.0, dur_s, n, endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(seed)
    w = rng.standard_normal(n).astype(np.float32)
    spec = np.fft.rfft(w)
    f = np.fft.rfftfreq(n, 1.0 / SR)
    bp = np.exp(-0.5 * ((f - 950.0) / 680.0) ** 2) + 0.75 * np.exp(-0.5 * ((f - 240.0) / 140.0) ** 2)
    blast = np.fft.irfft(spec * bp, n).astype(np.float32)
    blast /= max(np.max(np.abs(blast)), 1e-6)
    sub = np.sin(2 * np.pi * (185.0 * np.exp(-t * 3.2) + 28.0) * t) * np.exp(-t * 1.35) * 0.76
    flare = (0.38 * np.sin(2 * np.pi * 440.0 * t) + 0.28 * np.sin(2 * np.pi * 659.25 * t)) * np.exp(-t * 2.0)
    return (np.tanh((blast * 0.60 * np.exp(-t * 1.1) + sub + flare * 0.32) * 1.35) * 0.82 * _env(n, 0.005, 0.42)).astype(np.float32)


def _insect_wing_swarm(dur_s: float = 1.9, seed: int = 3620) -> np.ndarray:
    """Chilling high-speed obsidian beetle wing buzz + venomous chitin click + eerie larval screech for Kriknak."""
    n = max(1, int(dur_s * SR))
    t = np.linspace(0.0, dur_s, n, endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(seed)
    w = rng.standard_normal(n).astype(np.float32)
    spec = np.fft.rfft(w)
    f = np.fft.rfftfreq(n, 1.0 / SR)
    bp = np.exp(-0.5 * ((f - 1850.0) / 720.0) ** 2) + 0.65 * np.exp(-0.5 * ((f - 480.0) / 180.0) ** 2)
    buzz_n = np.fft.irfft(spec * bp, n).astype(np.float32)
    buzz_n /= max(np.max(np.abs(buzz_n)), 1e-6)
    wing_mod = 0.55 + 0.45 * np.sin(2 * np.pi * 38.0 * t)
    screech = np.sin(2 * np.pi * (920.0 * np.exp(-t * 2.4) + 240.0) * t) * np.exp(-t * 1.6) * 0.38
    chitin = np.sin(2 * np.pi * (165.0 + 35.0 * np.sin(2 * np.pi * 19.0 * t)) * t) * np.exp(-t * 1.1) * 0.46
    return (np.tanh((buzz_n * wing_mod * 0.54 + screech + chitin) * 1.25) * 0.78 * _env(n, 0.015, 0.26)).astype(np.float32)


def _drone_dive_impact(dur_s: float = 2.6, seed: int = 3630) -> np.ndarray:
    """Hiểm Họa Không Trung supersonic beetle dive shriek -> tectonic crypt floor slam + emerald-violet venom burst for Kriknak."""
    n = max(1, int(dur_s * SR))
    t = np.linspace(0.0, dur_s, n, endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(seed)
    w = rng.standard_normal(n).astype(np.float32)
    spec = np.fft.rfft(w)
    f = np.fft.rfftfreq(n, 1.0 / SR)
    bp = np.exp(-0.5 * ((f - 1100.0) / 740.0) ** 2) + 0.80 * np.exp(-0.5 * ((f - 210.0) / 120.0) ** 2)
    crater = np.fft.irfft(spec * bp, n).astype(np.float32)
    crater /= max(np.max(np.abs(crater)), 1e-6)
    sub = np.sin(2 * np.pi * (200.0 * np.exp(-t * 3.5) + 26.0) * t) * np.exp(-t * 1.3) * 0.80
    venom = np.sin(2 * np.pi * (780.0 * np.exp(-t * 2.8) + 190.0) * t) * np.exp(-t * 2.1) * 0.32
    return (np.tanh((crater * 0.62 * np.exp(-t * 1.1) + sub + venom) * 1.35) * 0.84 * _env(n, 0.005, 0.40)).astype(np.float32)


def _voodoo_flask_shatter(dur_s: float = 1.6, seed: int = 3720) -> np.ndarray:
    """Shattering alchemy glass vial -> toxic emerald acid hiss + eerie detuned jester music-box chime for Mganga."""
    n = max(1, int(dur_s * SR))
    t = np.linspace(0.0, dur_s, n, endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(seed)
    w = rng.standard_normal(n).astype(np.float32)
    glass = (w * np.exp(-t * 18.0)) * 0.52
    bubble = 0.55 + 0.45 * np.sin(2 * np.pi * 16.0 * t + 1.4 * np.sin(2 * np.pi * 5.0 * t))
    hiss = w * np.exp(-t * 1.9) * bubble * 0.34
    chime = (np.sin(2 * np.pi * 932.33 * t) * 0.24 + np.sin(2 * np.pi * 1318.51 * t) * 0.16 + np.sin(2 * np.pi * 622.25 * t) * 0.20) * np.exp(-t * 3.1)
    return (np.tanh((glass + hiss + chime) * 1.22) * 0.76 * _env(n, 0.003, 0.28)).astype(np.float32)


def _voodoo_detonation_blast(dur_s: float = 2.8, seed: int = 3730) -> np.ndarray:
    """Độc Dược 5-stack voodoo snap -> colossal violet-green toxic detonation pillar + twisted bell resonance for Mganga."""
    n = max(1, int(dur_s * SR))
    t = np.linspace(0.0, dur_s, n, endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(seed)
    w = rng.standard_normal(n).astype(np.float32)
    spec = np.fft.rfft(w)
    f = np.fft.rfftfreq(n, 1.0 / SR)
    bp = np.exp(-0.5 * ((f - 1050.0) / 720.0) ** 2) + 0.82 * np.exp(-0.5 * ((f - 200.0) / 115.0) ** 2)
    blast = np.fft.irfft(spec * bp, n).astype(np.float32)
    blast /= max(np.max(np.abs(blast)), 1e-6)
    sub = np.sin(2 * np.pi * (195.0 * np.exp(-t * 2.8) + 27.0) * t) * np.exp(-t * 1.2) * 0.80
    tritone = (0.32 * np.sin(2 * np.pi * 311.13 * t) + 0.28 * np.sin(2 * np.pi * 440.0 * t) + 0.18 * np.sin(2 * np.pi * 622.25 * t)) * np.exp(-t * 1.7)
    return (np.tanh((blast * 0.64 * np.exp(-t * 1.0) + sub + tritone) * 1.36) * 0.84 * _env(n, 0.004, 0.44)).astype(np.float32)


def _scythe_reap_slash(dur_s: float = 1.6, seed: int = 3820) -> np.ndarray:
    """Heavy colossal obsidian-steel war-scythe whistling whirl + razor metallic crimson ring for Mina."""
    n = max(1, int(dur_s * SR))
    t = np.linspace(0.0, dur_s, n, endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(seed)
    w = rng.standard_normal(n).astype(np.float32)
    spec = np.fft.rfft(w)
    f = np.fft.rfftfreq(n, 1.0 / SR)
    bp = np.exp(-0.5 * ((f - 1850.0) / 920.0) ** 2) + 0.75 * np.exp(-0.5 * ((f - 480.0) / 260.0) ** 2)
    whirl = np.fft.irfft(spec * bp, n).astype(np.float32)
    whirl /= max(np.max(np.abs(whirl)), 1e-6)
    blade = (np.sin(2 * np.pi * (1480.0 * np.exp(-t * 3.2) + 520.0) * t) * 0.34 + np.sin(2 * np.pi * 2217.46 * t) * 0.16) * np.exp(-t * 2.5)
    sub = np.sin(2 * np.pi * (150.0 * np.exp(-t * 3.4) + 36.0) * t) * np.exp(-t * 1.8) * 0.48
    return (np.tanh((whirl * np.exp(-t * 1.6) * 0.56 + blade + sub) * 1.28) * 0.80 * _env(n, 0.005, 0.28)).astype(np.float32)


def _dark_dominion_taunt(dur_s: float = 2.8, seed: int = 3830) -> np.ndarray:
    """Ma Lực Bóng Tối abyssal scythe ground slam -> crimson vortex roar + metallic shockwave burst for Mina."""
    n = max(1, int(dur_s * SR))
    t = np.linspace(0.0, dur_s, n, endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(seed)
    w = rng.standard_normal(n).astype(np.float32)
    spec = np.fft.rfft(w)
    f = np.fft.rfftfreq(n, 1.0 / SR)
    bp = np.exp(-0.5 * ((f - 980.0) / 680.0) ** 2) + 0.85 * np.exp(-0.5 * ((f - 190.0) / 110.0) ** 2)
    roar = np.fft.irfft(spec * bp, n).astype(np.float32)
    roar /= max(np.max(np.abs(roar)), 1e-6)
    sub = np.sin(2 * np.pi * (210.0 * np.exp(-t * 2.9) + 26.0) * t) * np.exp(-t * 1.15) * 0.82
    steel = (0.30 * np.sin(2 * np.pi * 587.33 * t) + 0.24 * np.sin(2 * np.pi * 830.61 * t) + 0.16 * np.sin(2 * np.pi * 1174.66 * t)) * np.exp(-t * 1.9)
    return (np.tanh((roar * 0.62 * np.exp(-t * 1.0) + sub + steel) * 1.38) * 0.84 * _env(n, 0.004, 0.44)).astype(np.float32)


def _zip_gobble_vortex(dur_s: float = 2.0, seed: int = 3920) -> np.ndarray:
    """Khí Thôn dimensional cyan vacuum suction sweep + elastic bloat puff resonance for Zip."""
    n = max(1, int(dur_s * SR))
    t = np.linspace(0.0, dur_s, n, endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(seed)
    w = rng.standard_normal(n).astype(np.float32)
    spec = np.fft.rfft(w)
    f = np.fft.rfftfreq(n, 1.0 / SR)
    bp = np.exp(-0.5 * ((f - 1250.0) / 720.0) ** 2) + 0.80 * np.exp(-0.5 * ((f - 320.0) / 180.0) ** 2)
    suck = np.fft.irfft(spec * bp, n).astype(np.float32)
    suck /= max(np.max(np.abs(suck)), 1e-6)
    p = t / max(dur_s, 1e-4)
    # Upward suction sweep into dimensional pop!
    sweep = np.sin(2 * np.pi * (140.0 + 480.0 * (p ** 1.6)) * t) * (0.32 + 0.40 * np.sin(np.pi * p))
    sub = np.sin(2 * np.pi * (90.0 + 110.0 * np.exp(-((p - 0.72) / 0.14) ** 2)) * t) * 0.48
    return (np.tanh((suck * (0.40 + 0.55 * p) + sweep + sub) * 1.24) * 0.80 * _env(n, 0.015, 0.25)).astype(np.float32)


def _zip_roll_bounce_boom(dur_s: float = 3.2, seed: int = 3930) -> np.ndarray:
    """Lăn Long Lóc supersonic golden-cyan orb roll -> double obsidian wall-bounce shockwave for Zip."""
    n = max(1, int(dur_s * SR))
    t = np.linspace(0.0, dur_s, n, endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(seed)
    w = rng.standard_normal(n).astype(np.float32)
    spec = np.fft.rfft(w)
    f = np.fft.rfftfreq(n, 1.0 / SR)
    bp = np.exp(-0.5 * ((f - 620.0) / 420.0) ** 2) + 0.90 * np.exp(-0.5 * ((f - 150.0) / 90.0) ** 2)
    rumble = np.fft.irfft(spec * bp, n).astype(np.float32)
    rumble /= max(np.max(np.abs(rumble)), 1e-6)
    hit1 = np.exp(-np.maximum(0.0, t - 0.22) * 3.8) * (t >= 0.22)
    hit2 = np.exp(-np.maximum(0.0, t - 1.55) * 3.2) * (t >= 1.55)
    sub = (np.sin(2 * np.pi * (220.0 * np.exp(-np.maximum(0.0, t - 0.22) * 4.0) + 28.0) * t) * hit1 * 0.84 +
           np.sin(2 * np.pi * (245.0 * np.exp(-np.maximum(0.0, t - 1.55) * 3.6) + 26.0) * t) * hit2 * 0.78)
    orb = np.sin(2 * np.pi * (310.0 + 180.0 * np.sin(t * 7.5)) * t) * np.exp(-t * 0.55) * 0.24
    return (np.tanh((rumble * 0.58 * np.exp(-t * 0.65) + sub + orb) * 1.34) * 0.84 * _env(n, 0.006, 0.42)).astype(np.float32)


def _grakk_chain_hook(dur_s: float = 1.9, seed: int = 4020) -> np.ndarray:
    """Xích Ma Quái heavy rusted iron chain rattle -> metallic barbed hook snag & violent yank for Grakk."""
    n = max(1, int(dur_s * SR))
    t = np.linspace(0.0, dur_s, n, endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(seed)
    w = rng.standard_normal(n).astype(np.float32)
    spec = np.fft.rfft(w)
    f = np.fft.rfftfreq(n, 1.0 / SR)
    bp = np.exp(-0.5 * ((f - 2450.0) / 1100.0) ** 2) + 0.70 * np.exp(-0.5 * ((f - 680.0) / 340.0) ** 2)
    rattle = np.fft.irfft(spec * bp, n).astype(np.float32)
    rattle /= max(np.max(np.abs(rattle)), 1e-6)
    clinks = (0.55 + 0.45 * np.sin(2 * np.pi * 22.0 * t)) * np.exp(-t * 1.1)
    snag = np.exp(-np.maximum(0.0, t - 0.34) * 5.2) * (t >= 0.34)
    iron = (np.sin(2 * np.pi * 740.0 * t) * 0.38 + np.sin(2 * np.pi * 1108.73 * t) * 0.24 + np.sin(2 * np.pi * 1567.98 * t) * 0.16) * snag
    sub = np.sin(2 * np.pi * (175.0 * np.exp(-np.maximum(0.0, t - 0.34) * 3.8) + 30.0) * t) * snag * 0.74
    return (np.tanh((rattle * clinks * 0.56 + iron + sub) * 1.32) * 0.82 * _env(n, 0.005, 0.28)).astype(np.float32)


def _grakk_devour_vortex(dur_s: float = 3.2, seed: int = 4030) -> np.ndarray:
    """Nuốt Chửng cavernous hollow-belly soul furnace vacuum roar + eerie ghostly spirit wail for Grakk."""
    n = max(1, int(dur_s * SR))
    t = np.linspace(0.0, dur_s, n, endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(seed)
    w = rng.standard_normal(n).astype(np.float32)
    spec = np.fft.rfft(w)
    f = np.fft.rfftfreq(n, 1.0 / SR)
    bp = np.exp(-0.5 * ((f - 540.0) / 360.0) ** 2) + 0.92 * np.exp(-0.5 * ((f - 135.0) / 80.0) ** 2)
    roar = np.fft.irfft(spec * bp, n).astype(np.float32)
    roar /= max(np.max(np.abs(roar)), 1e-6)
    p = t / max(dur_s, 1e-4)
    sub = np.sin(2 * np.pi * (42.0 + 38.0 * np.sin(np.pi * p) + 12.0 * np.sin(t * 6.5)) * t) * 0.76
    wail = (np.sin(2 * np.pi * (246.94 + 95.0 * np.sin(t * 2.8)) * t) * 0.22 + np.sin(2 * np.pi * (369.99 - 60.0 * p) * t) * 0.16) * (0.4 + 0.6 * np.sin(np.pi * p))
    return (np.tanh((roar * (0.55 + 0.35 * np.sin(np.pi * p)) + sub + wail) * 1.34) * 0.84 * _env(n, 0.012, 0.42)).astype(np.float32)


def _starlight_bow_volley(dur_s: float = 1.8, seed: int = 4110) -> np.ndarray:
    """Ưng Nhãn & Ám Tiễn celestial elven bowstring twang -> whistling starlight-chaos piercing arrows."""
    n = max(1, int(dur_s * SR))
    t = np.linspace(0.0, dur_s, n, endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(seed)
    w = rng.standard_normal(n).astype(np.float32)
    spec = np.fft.rfft(w)
    f = np.fft.rfftfreq(n, 1.0 / SR)
    bp = np.exp(-0.5 * ((f - 2900.0) / 1100.0) ** 2) + 0.65 * np.exp(-0.5 * ((f - 880.0) / 360.0) ** 2)
    whistle = np.fft.irfft(spec * bp, n).astype(np.float32)
    whistle /= max(np.max(np.abs(whistle)), 1e-6)
    twang = (np.sin(2 * np.pi * (440.0 + 320.0 * np.exp(-t * 9.0)) * t) * 0.36 + np.sin(2 * np.pi * 880.0 * t) * 0.22) * np.exp(-t * 4.5)
    chime = (np.sin(2 * np.pi * 1174.66 * t) * 0.22 + np.sin(2 * np.pi * 1760.0 * t) * 0.14) * np.exp(-t * 2.4)
    return (np.tanh((twang + chime + whistle * np.exp(-t * 1.4) * 0.56) * 1.28) * 0.80 * _env(n, 0.004, 0.24)).astype(np.float32)


def _chaos_arrow_detonation(dur_s: float = 3.0, seed: int = 4170) -> np.ndarray:
    """Hỗn Mang Tiễn supersonic starlight + abyssal chaos dual-helix piercing shockwave explosion."""
    n = max(1, int(dur_s * SR))
    t = np.linspace(0.0, dur_s, n, endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(seed)
    w = rng.standard_normal(n).astype(np.float32)
    spec = np.fft.rfft(w)
    f = np.fft.rfftfreq(n, 1.0 / SR)
    bp = np.exp(-0.5 * ((f - 1400.0) / 850.0) ** 2) + 0.85 * np.exp(-0.5 * ((f - 210.0) / 130.0) ** 2)
    blast = np.fft.irfft(spec * bp, n).astype(np.float32)
    blast /= max(np.max(np.abs(blast)), 1e-6)
    hit = np.exp(-np.maximum(0.0, t - 0.18) * 2.2) * (t >= 0.18)
    sub = np.sin(2 * np.pi * (190.0 * np.exp(-np.maximum(0.0, t - 0.18) * 3.4) + 34.0) * t) * hit * 0.84
    star = (np.sin(2 * np.pi * 587.33 * t) * 0.24 + np.sin(2 * np.pi * 880.0 * t) * 0.20 + np.sin(2 * np.pi * 1174.66 * t) * 0.14) * hit
    return (np.tanh((blast * (0.48 + 0.42 * hit) + sub + star) * 1.32) * 0.84 * _env(n, 0.008, 0.36)).astype(np.float32)


def _wind_blade_gale(dur_s: float = 1.8, seed: int = 4210) -> np.ndarray:
    """EP42 Zill Phong Đao & Phong Độn: razor-sharp spinning crescent wind blades + airy jade forest gale whistle."""
    n = max(1, int(dur_s * SR))
    t = np.linspace(0.0, dur_s, n, endpoint=False, dtype=np.float32)
    p = t / max(dur_s, 1e-6)
    rng = np.random.default_rng(seed)
    w = rng.standard_normal(n).astype(np.float32)
    spec = np.fft.rfft(w)
    f = np.fft.rfftfreq(n, 1.0 / SR)
    bp = np.exp(-0.5 * ((f - 1950.0) / 760.0) ** 2) + 0.72 * np.exp(-0.5 * ((f - 620.0) / 260.0) ** 2)
    gale = np.fft.irfft(spec * bp, n).astype(np.float32)
    gale /= max(np.max(np.abs(gale)), 1e-6)
    spin = 0.55 + 0.45 * np.sin(2 * np.pi * (5.2 + 3.0 * p) * t)
    blade_ring = (np.sin(2 * np.pi * (740.0 + 480.0 * np.sin(np.pi * p)) * t) * 0.26 + np.sin(2 * np.pi * 1480.0 * t) * 0.14) * np.exp(-t * 2.2)
    flute = np.sin(2 * np.pi * (587.33 + 12.0 * np.sin(2 * np.pi * 5.0 * t)) * t) * 0.14 * np.sin(np.pi * p)
    return (np.tanh((gale * spin * 0.72 + blade_ring + flute) * 1.28) * 0.80 * _env(n, 0.008, 0.26)).astype(np.float32)


def _tempest_hurricane_slash(dur_s: float = 3.0, seed: int = 4270) -> np.ndarray:
    """EP42 Zill Phong Ba ultimate cyclone: howling tempest vortex + 5 rapid razor wind-blade slashes + pressure drop."""
    n = max(1, int(dur_s * SR))
    t = np.linspace(0.0, dur_s, n, endpoint=False, dtype=np.float32)
    p = t / max(dur_s, 1e-6)
    rng = np.random.default_rng(seed)
    w = rng.standard_normal(n).astype(np.float32)
    spec = np.fft.rfft(w)
    f = np.fft.rfftfreq(n, 1.0 / SR)
    bp = np.exp(-0.5 * ((f - 1350.0) / 880.0) ** 2) + 0.90 * np.exp(-0.5 * ((f - 280.0) / 160.0) ** 2)
    cyclone = np.fft.irfft(spec * bp, n).astype(np.float32)
    cyclone /= max(np.max(np.abs(cyclone)), 1e-6)
    slashes = np.zeros(n, dtype=np.float32)
    for k, t0 in enumerate((0.14, 0.56, 1.02, 1.48, 1.98)):
        if t0 < dur_s - 0.15:
            dt = np.maximum(0.0, t - t0)
            env_k = np.exp(-dt * 9.5) * (t >= t0)
            f_sw = 1850.0 * np.exp(-dt * 5.2) + 420.0 + k * 55.0
            slashes += np.sin(2 * np.pi * f_sw * dt) * env_k * 0.36
    sub = np.sin(2 * np.pi * (145.0 * np.exp(-p * 2.2) + 38.0) * t) * (0.45 + 0.45 * np.sin(np.pi * p)) * 0.65
    howl = np.sin(2 * np.pi * (392.0 + 165.0 * np.sin(np.pi * p)) * t) * 0.18 * np.sin(np.pi * p)
    return (np.tanh((cyclone * (0.55 + 0.38 * np.sin(np.pi * p)) + slashes + sub + howl) * 1.32) * 0.84 * _env(n, 0.010, 0.36)).astype(np.float32)


def _seismic_stone_slam(dur_s: float = 1.9, seed: int = 4310) -> np.ndarray:
    """EP43 Lumburr Stone Shatter & Rampage: colossal granite fist impact + sub-bass tectonic tremor + cascading rock crunch."""
    n = max(1, int(dur_s * SR))
    t = np.linspace(0.0, dur_s, n, endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(seed)
    w = rng.standard_normal(n).astype(np.float32)
    spec = np.fft.rfft(w)
    f = np.fft.rfftfreq(n, 1.0 / SR)
    bp = np.exp(-0.5 * ((f - 180.0) / 120.0) ** 2) + 0.65 * np.exp(-0.5 * ((f - 760.0) / 360.0) ** 2)
    crunch = np.fft.irfft(spec * bp, n).astype(np.float32)
    crunch /= max(np.max(np.abs(crunch)), 1e-6)
    hit = np.exp(-t * 2.6)
    sub = np.sin(2 * np.pi * (125.0 * np.exp(-t * 5.0) + 32.0) * t) * hit * 0.90
    granite = (np.sin(2 * np.pi * 196.0 * t) * 0.24 + np.sin(2 * np.pi * 293.66 * t) * 0.16) * np.exp(-t * 3.8)
    return (np.tanh((sub + crunch * (0.42 + 0.45 * hit) + granite) * 1.30) * 0.84 * _env(n, 0.005, 0.30)).astype(np.float32)


def _earth_splitter_quake(dur_s: float = 3.0, seed: int = 4370) -> np.ndarray:
    """EP43 Lumburr Long Trời Lở Đất ultimate: colossal double-fist ground impact -> tearing tectonic faultline + erupting magma boulders!"""
    n = max(1, int(dur_s * SR))
    t = np.linspace(0.0, dur_s, n, endpoint=False, dtype=np.float32)
    p = t / max(dur_s, 1e-6)
    rng = np.random.default_rng(seed)
    w = rng.standard_normal(n).astype(np.float32)
    spec = np.fft.rfft(w)
    f = np.fft.rfftfreq(n, 1.0 / SR)
    bp = np.exp(-0.5 * ((f - 140.0) / 110.0) ** 2) + 0.82 * np.exp(-0.5 * ((f - 580.0) / 380.0) ** 2)
    quake = np.fft.irfft(spec * bp, n).astype(np.float32)
    quake /= max(np.max(np.abs(quake)), 1e-6)
    hit = np.exp(-np.maximum(0.0, t - 0.14) * 1.8) * (t >= 0.14)
    sub = np.sin(2 * np.pi * (155.0 * np.exp(-np.maximum(0.0, t - 0.14) * 3.2) + 28.0) * t) * hit * 0.92
    cracks = np.zeros(n, dtype=np.float32)
    for k, t0 in enumerate((0.18, 0.52, 0.95, 1.42, 1.92)):
        if t0 < dur_s - 0.15:
            dt = np.maximum(0.0, t - t0)
            cracks += np.sin(2 * np.pi * (340.0 * np.exp(-dt * 6.5) + 95.0) * dt) * np.exp(-dt * 8.0) * (t >= t0) * 0.34
    horn = (np.sin(2 * np.pi * 73.42 * t) * 0.24 + np.sin(2 * np.pi * 110.0 * t) * 0.18) * np.sin(np.pi * p)
    return (np.tanh((quake * (0.50 + 0.45 * hit) + sub + cracks + horn) * 1.34) * 0.85 * _env(n, 0.008, 0.38)).astype(np.float32)


def _spirit_lute_flutter(dur_s: float = 1.8, seed: int = 4410) -> np.ndarray:
    """EP44 Eland'orr Spirit Lantern & Butterfly flutter: crystalline plucked elven lute arpeggio + airy cyan butterfly wing shimmer."""
    n = max(1, int(dur_s * SR))
    t = np.linspace(0.0, dur_s, n, endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(seed)
    w = rng.standard_normal(n).astype(np.float32)
    spec = np.fft.rfft(w)
    f = np.fft.rfftfreq(n, 1.0 / SR)
    bp = np.exp(-0.5 * ((f - 3200.0) / 1100.0) ** 2) + 0.65 * np.exp(-0.5 * ((f - 1450.0) / 480.0) ** 2)
    flutter = np.fft.irfft(spec * bp, n).astype(np.float32)
    flutter /= max(np.max(np.abs(flutter)), 1e-6)
    mod = 0.55 + 0.45 * np.sin(2 * np.pi * 14.0 * t)
    lute = np.zeros(n, dtype=np.float32)
    notes = (523.25, 659.25, 783.99, 1046.50, 1318.51)
    for k, freq in enumerate(notes):
        t0 = k * 0.11
        if t0 < dur_s - 0.1:
            dt = np.maximum(0.0, t - t0)
            env_k = np.exp(-dt * 4.2) * (t >= t0)
            lute += (np.sin(2 * np.pi * freq * dt) * 0.24 + np.sin(2 * np.pi * freq * 2.0 * dt) * 0.10) * env_k
    return (np.tanh((lute + flutter * mod * np.exp(-t * 1.1) * 0.46) * 1.24) * 0.80 * _env(n, 0.006, 0.26)).astype(np.float32)


def _cocoon_break_swarm(dur_s: float = 3.0, seed: int = 4470) -> np.ndarray:
    """EP44 Eland'orr Phá Kén ultimate: soaring elven lute harmonic bloom + crystalline swarm of thousands of Spirit Butterflies shockwave!"""
    n = max(1, int(dur_s * SR))
    t = np.linspace(0.0, dur_s, n, endpoint=False, dtype=np.float32)
    p = t / max(dur_s, 1e-6)
    rng = np.random.default_rng(seed)
    w = rng.standard_normal(n).astype(np.float32)
    spec = np.fft.rfft(w)
    f = np.fft.rfftfreq(n, 1.0 / SR)
    bp = np.exp(-0.5 * ((f - 2400.0) / 1150.0) ** 2) + 0.80 * np.exp(-0.5 * ((f - 680.0) / 340.0) ** 2)
    swarm = np.fft.irfft(spec * bp, n).astype(np.float32)
    swarm /= max(np.max(np.abs(swarm)), 1e-6)
    hit = np.exp(-np.maximum(0.0, t - 0.16) * 2.0) * (t >= 0.16)
    sub = np.sin(2 * np.pi * (165.0 * np.exp(-np.maximum(0.0, t - 0.16) * 3.6) + 38.0) * t) * hit * 0.72
    chord = (
        np.sin(2 * np.pi * 523.25 * t) * 0.20
        + np.sin(2 * np.pi * 659.25 * t) * 0.18
        + np.sin(2 * np.pi * 783.99 * t) * 0.18
        + np.sin(2 * np.pi * 1046.50 * t) * 0.16
        + np.sin(2 * np.pi * 1567.98 * t) * 0.12
    ) * (0.40 + 0.60 * hit)
    return (np.tanh((swarm * (0.52 + 0.36 * np.sin(np.pi * p)) + sub + chord) * 1.28) * 0.82 * _env(n, 0.008, 0.36)).astype(np.float32)


def _verno_vine_whip(dur_s: float = 1.6, seed: int = 4504) -> np.ndarray:
    """EP45 Y'bneth Dây Leo / Cây Đổ / Thiên Nhiên Vỗ Về: snapping ancient timber creak + whipping thorny vines + heavy redwood trunk slam."""
    n = max(1, int(dur_s * SR))
    t = np.linspace(0.0, dur_s, n, endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(seed)
    w = rng.standard_normal(n).astype(np.float32)
    spec = np.fft.rfft(w)
    f = np.fft.rfftfreq(n, 1.0 / SR)
    bp = np.exp(-0.5 * ((f - 1150.0) / 520.0) ** 2) + 0.85 * np.exp(-0.5 * ((f - 320.0) / 140.0) ** 2)
    whip = np.fft.irfft(spec * bp, n).astype(np.float32)
    whip /= max(np.max(np.abs(whip)), 1e-6)
    slam = np.sin(2 * np.pi * (135.0 * np.exp(-t * 6.5) + 42.0) * t) * np.exp(-t * 3.8) * 0.84
    wood = np.sin(2 * np.pi * 246.94 * t) * np.exp(-t * 5.2) * 0.24 + np.sin(2 * np.pi * 369.99 * t) * np.exp(-t * 6.0) * 0.16
    return (np.tanh((slam + wood + whip * np.exp(-t * 2.1) * 0.62) * 1.32) * 0.82 * _env(n, 0.006, 0.24)).astype(np.float32)


def _seed_realm_barrage(dur_s: float = 3.0, seed: int = 4570) -> np.ndarray:
    """EP45 Y'bneth Hạt Giống Sinh Mệnh ultimate: resonant Verno forest chord + cascading barrage of 12 luminous falling seeds exploding across ground!"""
    n = max(1, int(dur_s * SR))
    t = np.linspace(0.0, dur_s, n, endpoint=False, dtype=np.float32)
    p = t / max(dur_s, 1e-6)
    rng = np.random.default_rng(seed)
    w = rng.standard_normal(n).astype(np.float32)
    spec = np.fft.rfft(w)
    f = np.fft.rfftfreq(n, 1.0 / SR)
    bp = np.exp(-0.5 * ((f - 1600.0) / 820.0) ** 2) + 0.90 * np.exp(-0.5 * ((f - 280.0) / 140.0) ** 2)
    rustle = np.fft.irfft(spec * bp, n).astype(np.float32)
    rustle /= max(np.max(np.abs(rustle)), 1e-6)
    barrage = np.zeros(n, dtype=np.float32)
    for k in range(12):
        t0 = 0.08 + k * 0.20
        if t0 < dur_s - 0.12:
            dt = np.maximum(0.0, t - t0)
            m = (t >= t0).astype(np.float32)
            freq_k = 190.0 + (k % 4) * 35.0
            barrage += (np.sin(2 * np.pi * (freq_k * np.exp(-dt * 9.0) + 46.0) * dt) * np.exp(-dt * 6.5) * 0.44 + np.sin(2 * np.pi * (587.33 + (k % 5) * 110.0) * dt) * np.exp(-dt * 11.0) * 0.14) * m
    chord = (
        np.sin(2 * np.pi * 146.83 * t) * 0.22
        + np.sin(2 * np.pi * 220.0 * t) * 0.20
        + np.sin(2 * np.pi * 293.66 * t) * 0.18
        + np.sin(2 * np.pi * 440.0 * t) * 0.14
    ) * (0.45 + 0.55 * np.sin(np.pi * p))
    return (np.tanh((barrage + rustle * 0.46 + chord) * 1.28) * 0.84 * _env(n, 0.008, 0.34)).astype(np.float32)


def _totem_hoof_stomp(dur_s: float = 1.8, seed: int = 4604) -> np.ndarray:
    """EP46 Baldum Vật Tổ Vỗ Tất & Địa Chấn: thundering centaur stone-hoof stomps + metallic Andura Cosmic Totem strike."""
    n = max(1, int(dur_s * SR))
    t = np.linspace(0.0, dur_s, n, endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(seed)
    w = rng.standard_normal(n).astype(np.float32)
    spec = np.fft.rfft(w)
    f = np.fft.rfftfreq(n, 1.0 / SR)
    bp = np.exp(-0.5 * ((f - 260.0) / 140.0) ** 2) + 0.55 * np.exp(-0.5 * ((f - 1100.0) / 420.0) ** 2)
    crunch = np.fft.irfft(spec * bp, n).astype(np.float32)
    crunch /= max(np.max(np.abs(crunch)), 1e-6)
    stomp = np.zeros(n, dtype=np.float32)
    for k in range(3):
        t0 = k * 0.42
        if t0 < dur_s - 0.12:
            dt = np.maximum(0.0, t - t0)
            m = (t >= t0).astype(np.float32)
            stomp += (np.sin(2 * np.pi * (145.0 * np.exp(-dt * 8.0) + 34.0) * dt) * np.exp(-dt * 4.5) * 0.68 + np.sin(2 * np.pi * 523.25 * dt) * np.exp(-dt * 9.0) * 0.14) * m
    return (np.tanh((stomp + crunch * np.exp(-t * 1.4) * 0.46) * 1.30) * 0.84 * _env(n, 0.006, 0.24)).astype(np.float32)


def _wild_prison_collapse(dur_s: float = 3.0, seed: int = 4670) -> np.ndarray:
    """EP46 Baldum Địa Giam ultimate: crystalline Andura time-freeze lock -> cavernous subterranean rock prison collapse & upward shatter eruption!"""
    n = max(1, int(dur_s * SR))
    t = np.linspace(0.0, dur_s, n, endpoint=False, dtype=np.float32)
    p = t / max(dur_s, 1e-6)
    rng = np.random.default_rng(seed)
    w = rng.standard_normal(n).astype(np.float32)
    spec = np.fft.rfft(w)
    f = np.fft.rfftfreq(n, 1.0 / SR)
    bp = np.exp(-0.5 * ((f - 180.0) / 110.0) ** 2) + 0.65 * np.exp(-0.5 * ((f - 980.0) / 480.0) ** 2)
    quake = np.fft.irfft(spec * bp, n).astype(np.float32)
    quake /= max(np.max(np.abs(quake)), 1e-6)
    # Time-lock crystalline chime at 0.06s, subterranean cavern slam at 0.28s, explosive upward release at 1.85s
    dt1 = np.maximum(0.0, t - 0.26)
    slam1 = np.sin(2 * np.pi * (165.0 * np.exp(-dt1 * 5.0) + 30.0) * dt1) * np.exp(-dt1 * 2.2) * (t >= 0.26) * 0.84
    dt2 = np.maximum(0.0, t - 1.80)
    slam2 = np.sin(2 * np.pi * (210.0 * np.exp(-dt2 * 6.5) + 36.0) * dt2) * np.exp(-dt2 * 2.8) * (t >= 1.80) * 0.78
    andura = (np.sin(2 * np.pi * 440.0 * t) * 0.16 + np.sin(2 * np.pi * 659.25 * t) * 0.15 + np.sin(2 * np.pi * 880.0 * t) * 0.12) * (0.35 + 0.65 * np.sin(np.pi * p))
    return (np.tanh((slam1 + slam2 + quake * 0.56 + andura) * 1.30) * 0.84 * _env(n, 0.008, 0.34)).astype(np.float32)


def _chameleon_vanish_shimmer(dur_s: float = 1.6, seed: int = 4704) -> np.ndarray:
    """EP47 Krizzix Ẩn Đột / Ngụy Trang Đơn Lẻ / Vạn Vật Hấp Dẫn: iridescent stealth shimmer whoosh + arcane vacuum pull pop."""
    n = max(1, int(dur_s * SR))
    t = np.linspace(0.0, dur_s, n, endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(seed)
    w = rng.standard_normal(n).astype(np.float32)
    spec = np.fft.rfft(w)
    f = np.fft.rfftfreq(n, 1.0 / SR)
    bp = np.exp(-0.5 * ((f - 2800.0) / 1100.0) ** 2) + 0.70 * np.exp(-0.5 * ((f - 760.0) / 300.0) ** 2)
    shimmer = np.fft.irfft(spec * bp, n).astype(np.float32)
    shimmer /= max(np.max(np.abs(shimmer)), 1e-6)
    chirp = np.sin(2 * np.pi * (420.0 + 780.0 * (1.0 - np.exp(-t * 3.8))) * t) * np.exp(-t * 3.2) * 0.34
    pop = np.sin(2 * np.pi * (160.0 * np.exp(-np.maximum(0.0, t - 0.32) * 8.0) + 48.0) * t) * np.exp(-np.maximum(0.0, t - 0.32) * 5.2) * (t >= 0.32) * 0.66
    return (np.tanh((shimmer * np.exp(-t * 1.4) * 0.52 + chirp + pop) * 1.26) * 0.80 * _env(n, 0.006, 0.24)).astype(np.float32)


def _gravity_pull_smoke_burst(dur_s: float = 3.0, seed: int = 4770) -> np.ndarray:
    """EP47 Krizzix Màn Khói Ẩn Thân / Ngụy Trang Đồng Bộ ultimate: ancient dragon-blood pulse + swirling emerald-cyan camouflage smoke veil + swift phantom escape whooshes!"""
    n = max(1, int(dur_s * SR))
    t = np.linspace(0.0, dur_s, n, endpoint=False, dtype=np.float32)
    p = t / max(dur_s, 1e-6)
    rng = np.random.default_rng(seed)
    w = rng.standard_normal(n).astype(np.float32)
    spec = np.fft.rfft(w)
    f = np.fft.rfftfreq(n, 1.0 / SR)
    bp = np.exp(-0.5 * ((f - 1900.0) / 960.0) ** 2) + 0.80 * np.exp(-0.5 * ((f - 460.0) / 220.0) ** 2)
    veil = np.fft.irfft(spec * bp, n).astype(np.float32)
    veil /= max(np.max(np.abs(veil)), 1e-6)
    mod = 0.55 + 0.45 * np.sin(2 * np.pi * 6.5 * t)
    pulse = np.sin(2 * np.pi * (140.0 * np.exp(-np.maximum(0.0, t - 0.14) * 4.2) + 42.0) * t) * np.exp(-np.maximum(0.0, t - 0.14) * 2.2) * (t >= 0.14) * 0.72
    chord = (
        np.sin(2 * np.pi * 329.63 * t) * 0.18
        + np.sin(2 * np.pi * 493.88 * t) * 0.16
        + np.sin(2 * np.pi * 659.25 * t) * 0.15
        + np.sin(2 * np.pi * 987.77 * t) * 0.12
    ) * (0.38 + 0.62 * np.sin(np.pi * p))
    return (np.tanh((veil * mod * 0.62 + pulse + chord) * 1.26) * 0.82 * _env(n, 0.008, 0.34)).astype(np.float32)


def run_gate3(ep: Episode) -> Path:
    total_dur = float(ep.data["duration_sec"])
    n_total = int(total_dur * SR)
    bgm = np.zeros((n_total, 2), dtype=np.float32)
    sfx = np.zeros((n_total, 2), dtype=np.float32)
    voice = np.zeros((n_total, 2), dtype=np.float32)
    tmp_dir = ep.draft_dir / "audio"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    sfx_cache: dict[str, np.ndarray] = {}

    def get_sfx(rel_path: str) -> np.ndarray:
        if rel_path not in sfx_cache:
            sfx_cache[rel_path] = _load_48k(ep.resolve_path(rel_path), tmp_dir)
        return sfx_cache[rel_path]

    drum = _boom(0.55, 110.0, 46.0)
    # Scene-driven procedural score based on optional movie `music_theme` or legacy `beat_type` & `motion_preset`
    for sc in ep.data["scenes"]:
        st, en = float(sc["start"]), float(sc["end"])
        dur = en - st
        bt = sc.get("beat_type", "normal")
        preset = sc.get("motion_preset", "")
        mtheme = sc.get("music_theme", "")

        if mtheme == "prologue_omen":
            _add(bgm, _pad([65.41, 98.0, 155.56, 196.0], dur, 0.5, 0.5, shimmer=0.05), st, 0.28)
            _add(sfx, _boom(1.8, 105.0, 32.0), st + 0.35, 0.34)
            _add(sfx, _whoosh(min(3.0, dur), 17, 0.24), st + 0.1, 0.55)
        elif mtheme == "heroic_gold":
            # Warm D-major / A-major epic brass-string swell for Arthur & Thane
            _add(bgm, _pad([73.42, 110.0, 146.83, 185.0, 220.0], dur + 0.15, 0.45, 0.55, shimmer=0.08), st, 0.32)
            for ts in np.arange(st + 0.25, en - 0.3, 1.35):
                _add(bgm, drum, ts, 0.24)
            for off, f, d in [(0.4, 587.33, 1.3), (2.0, 659.25, 1.2), (3.4, 739.99, 1.6), (5.4, 880.0, 2.0)]:
                if st + off < en - 0.5:
                    _add(bgm, _note(f, d), st + off, 0.065, pan=0.16)
        elif mtheme == "abyss_betrayal":
            # Dark C# minor ominous pulse for corrupt nobles, Nakroth & Veera
            _add(bgm, _pad([69.30, 103.83, 138.59, 164.81], dur + 0.1, 0.4, 0.45, shimmer=0.04), st, 0.30)
            for ts in np.arange(st + 0.30, en - 0.3, 1.15):
                _add(bgm, _boom(0.45, 92.0, 36.0), ts, 0.25)
            _add(sfx, _riser(min(2.4, max(0.9, dur - 0.4)), 85.0, 420.0), max(st, en - 2.4), 0.20)
        elif mtheme == "rose_elegance":
            # Graceful G-minor/major waltz harp & warm shimmer for Florentino & Young Astrid
            _add(bgm, _pad([98.0, 146.83, 196.0, 246.94], dur + 0.15, 0.55, 0.65, shimmer=0.07), st, 0.25)
            waltz = [392.0, 493.88, 587.33, 739.99, 587.33, 493.88]
            for k, ts in enumerate(np.arange(st + 0.25, en - 0.35, 0.58)):
                _add(bgm, _note(waltz[k % len(waltz)], 0.52, 3.2), ts, 0.055, pan=-0.22 if k % 2 else 0.22)
        elif mtheme == "arctica_tragedy":
            # Desolate icy E-minor wind + tragic cello/bell motif for Arctica betrayal & Arduin's fall
            _add(bgm, _pad([82.41, 123.47, 164.81, 196.0], dur + 0.15, 0.5, 0.6, shimmer=0.06), st, 0.33)
            _add(sfx, _whoosh(min(4.2, dur), 77, 0.32), st + 0.15, 0.55)
            for ts in np.arange(st + 0.20, en - 0.3, 0.92):
                _add(bgm, drum, ts, 0.27)
            for off, f, d in [(0.5, 659.25, 1.5), (2.4, 587.33, 1.4), (4.2, 493.88, 1.8), (6.5, 392.0, 2.2)]:
                if st + off < en - 0.5:
                    _add(bgm, _note(f, d), st + off, 0.070, pan=-0.18)
        elif mtheme == "quiet_grief":
            # Intentional cinematic breather: sparse soft cello pad & gentle bells after Arctica fall
            _add(bgm, _pad([73.42, 110.0, 174.61], dur + 0.1, 0.9, 1.1, shimmer=0.02), st, 0.17)
            for off, f, d in [(0.8, 587.33, 2.2), (3.6, 523.25, 2.0), (6.2, 440.0, 2.4)]:
                if st + off < en - 0.6:
                    _add(bgm, _note(f, d), st + off, 0.065, pan=-0.12)
        elif mtheme == "final_war":
            # High-intensity Grand Climax orchestral storm for Norman Siege (Thane + Astrid + Rourke vs Arduin + Taara)
            is_peak = preset in ("dual_rose_excalibur_1080p", "ai_i2v_dual_rose_impact", "scatter_bolt_1080p", "battlefield_breakout_zoomout")
            ch = [110.0, 164.81, 220.0, 293.66, 440.0] if is_peak else [82.41, 146.83, 220.0, 293.66, 349.23]
            _add(bgm, _pad(ch, dur + 0.15, 0.15, 0.35, shimmer=0.14 if is_peak else 0.09), st, 0.45 if is_peak else 0.39)
            for ts in np.arange(st + 0.10, en - 0.2, 0.56):
                _add(bgm, drum, ts, 0.31)
            arp = [587.33, 698.46, 880.0, 1174.66, 1046.50, 880.0]
            for k, ts in enumerate(np.arange(st + 0.15, en - 0.2, 0.28)):
                _add(bgm, _note(arp[k % len(arp)], 0.28, 0.0), ts, 0.052, pan=0.28 if k % 2 else -0.28)
            if preset == "dual_rose_excalibur_1080p":
                _add(sfx, _riser(max(2.2, dur - 0.5), 115.0, 820.0), st + 0.4, 0.30)
            elif preset == "ai_i2v_dual_rose_impact":
                _add(sfx, _whoosh(1.2, 91, 0.98), max(0.0, st - 0.20), 0.68)
                _add(sfx, _boom(2.6, 260.0, 24.0), st + 0.22, 0.70)
                _add(sfx, _pad([293.66, 440.0, 587.33, 880.0, 1174.66], 2.5, 0.08, 1.6, shimmer=0.24), st + 0.28, 0.36)
            elif preset == "battlefield_breakout_zoomout":
                for off in [0.25, 0.95, 1.65, 2.35]:
                    if st + off < en:
                        _add(sfx, _boom(1.4, 165.0, 32.0), st + off, 0.36)
                _add(sfx, _whoosh(min(3.0, dur), 92, 0.55), st + 0.1, 0.50)
        elif mtheme == "dawn_hope":
            # Warm triumphant D-major resolution for Rourke & Florentino epilogue
            _add(bgm, _pad([73.42, 110.0, 146.83, 185.0, 293.66], dur + 0.15, 0.7, 1.0, shimmer=0.06), st, 0.24)
            for off, f, d in [(0.5, 587.33, 1.6), (2.4, 739.99, 1.5), (4.2, 880.0, 2.0), (6.6, 1174.66, 2.2)]:
                if st + off < en - 0.6:
                    _add(bgm, _note(f, d), st + off, 0.068, pan=0.14)
        elif mtheme == "s2_cliffhanger":
            # Chilling Veera/Maloch/Ilumia abyssal chord -> hard cut to silence!
            _add(bgm, _pad([61.74, 123.47, 146.83, 185.0], max(0.5, dur - 0.05), 0.6, 0.08, shimmer=0.05), st, 0.18)
            _add(sfx, _boom(2.0, 96.0, 28.0), st + 0.40, 0.38)
            bgm[int(en * SR) :] = 0.0
        elif mtheme == "s2_prologue_orphean":
            # Mythic Mount Orphean storm omen: ancient D-minor celestial choir drone + deep thunder
            _add(bgm, _pad([73.42, 110.0, 146.83, 174.61, 220.0], dur + 0.15, 0.45, 0.55, shimmer=0.07), st, 0.30)
            _add(sfx, _boom(2.0, 115.0, 30.0), st + 0.30, 0.36)
            _add(sfx, _lightning_crack(1.05, 3200 + int(sc.get("index", 0))), st + 0.85, 0.34, pan=-0.18)
            _add(sfx, _whoosh(min(3.2, dur), 321, 0.28), st + 0.12, 0.48)
        elif mtheme == "s2_orphean_oath":
            # Noble solemn Lydian brass & harp for Edras, Tamyn & Mount Orphean Golden Era
            _add(bgm, _pad([87.31, 130.81, 174.61, 220.0, 261.63], dur + 0.15, 0.55, 0.65, shimmer=0.09), st, 0.29)
            _add(sfx, _celestial_horn(2.2, 146.83), st + 0.35, 0.24)
            oath = [523.25, 659.25, 783.99, 880.0, 783.99, 659.25]
            for k, ts in enumerate(np.arange(st + 0.45, en - 0.45, 0.95)):
                _add(bgm, _note(oath[k % len(oath)], 0.95, 3.6), ts, 0.058, pan=0.18 if k % 2 else -0.18)
        elif mtheme == "s2_abyss_temptation":
            # Haunting dark C# minor pulse + eerie abyssal drift for Rift pact & Forbidden Gate
            _add(bgm, _pad([69.30, 103.83, 138.59, 164.81], dur + 0.15, 0.45, 0.55, shimmer=0.05), st, 0.30)
            for ts in np.arange(st + 0.35, en - 0.35, 1.25):
                _add(bgm, _boom(0.50, 90.0, 34.0), ts, 0.23)
            _add(sfx, _whoosh(min(3.0, dur), 324, 0.25), st + 0.15, 0.46)
            _add(sfx, _riser(min(2.2, max(0.8, dur - 0.4)), 85.0, 390.0), max(st, en - 2.2), 0.19)
        elif mtheme == "s2_schism_war":
            # Fierce Mount Orphean rupture duel: Volkath shattering Edras
            _add(bgm, _pad([82.41, 123.47, 164.81, 246.94], dur + 0.15, 0.20, 0.40, shimmer=0.11), st, 0.40)
            for ts in np.arange(st + 0.12, en - 0.20, 0.58):
                _add(bgm, drum, ts, 0.31)
            _add(sfx, _lightning_crack(1.15, 3205), st + 0.45, 0.42, pan=0.22)
            _add(sfx, _boom(2.1, 185.0, 28.0), st + 0.50, 0.48)
        elif mtheme == "s2_quiet_lament":
            # Sparse poignant cello & crystalline snow/sanctum bells (intentional emotional breather)
            _add(bgm, _pad([73.42, 110.0, 174.61], dur + 0.15, 0.85, 1.05, shimmer=0.03), st, 0.18)
            for off, f, d in [(0.7, 587.33, 2.2), (3.2, 523.25, 2.1), (5.8, 440.0, 2.4), (8.4, 392.0, 2.2)]:
                if st + off < en - 0.5:
                    _add(bgm, _note(f, d), st + off, 0.062, pan=-0.15)
        elif mtheme == "s2_goddess_mask":
            # Cold sovereign cathedral glass harmonics & high-tension Veda strings for Ilumia
            _add(bgm, _pad([98.0, 146.83, 220.0, 293.66], dur + 0.15, 0.50, 0.60, shimmer=0.12), st, 0.27)
            _add(sfx, _chrono_chime(1.8, 587.33), st + 0.30, 0.26, pan=0.16)
            for off, f, d in [(0.8, 783.99, 1.6), (3.1, 739.99, 1.5), (5.6, 659.25, 1.8), (8.0, 587.33, 2.0)]:
                if st + off < en - 0.5:
                    _add(bgm, _note(f, d, 3.0), st + off, 0.056, pan=0.20)
        elif mtheme == "s2_prison_wraith":
            # Subterranean gothic drone & pulsing shadow swarm power for Marja in Nguc U Anh
            is_break = preset == "shadow_swarm_1080p"
            _add(bgm, _pad([65.41, 98.0, 146.83, 196.0], dur + 0.15, 0.35, 0.45, shimmer=0.09 if is_break else 0.05), st, 0.38 if is_break else 0.31)
            step = 0.62 if is_break else 1.05
            for ts in np.arange(st + 0.18, en - 0.25, step):
                _add(bgm, _boom(0.48, 96.0, 32.0), ts, 0.29 if is_break else 0.23)
            if is_break:
                _add(sfx, _riser(max(2.0, dur - 0.6), 105.0, 680.0), st + 0.4, 0.26)
                _add(sfx, _boom(2.0, 175.0, 28.0), st + 0.35, 0.44)
        elif mtheme == "s2_soul_tower":
            # Bittersweet ethereal choir & resonant temple chimes for Kahlii's Soul Tower
            _add(bgm, _pad([82.41, 130.81, 196.0, 246.94, 329.63], dur + 0.15, 0.65, 0.85, shimmer=0.10), st, 0.26)
            _add(sfx, _temple_bell(2.6, 164.81), st + 0.30, 0.30)
            for off, f, d in [(0.6, 659.25, 1.9), (2.9, 783.99, 1.8), (5.2, 987.77, 2.0), (7.6, 783.99, 2.2)]:
                if st + off < en - 0.5:
                    _add(bgm, _note(f, d, 4.0), st + off, 0.060, pan=-0.20)
        elif mtheme == "s2_lokheim_rise":
            # Heavy volcanic anvil war drums & infernal low brass for Volkath & Maloch founding Lokheim
            _add(bgm, _pad([55.0, 82.41, 110.0, 155.56], dur + 0.15, 0.30, 0.45, shimmer=0.06), st, 0.35)
            for ts in np.arange(st + 0.20, en - 0.25, 0.78):
                _add(bgm, _boom(0.62, 108.0, 30.0), ts, 0.31)
            _add(sfx, _fire(dur), st, 0.18)
            _add(sfx, _celestial_horn(2.2, 110.0), st + 0.40, 0.28)
        elif mtheme == "s2_dual_awakening":
            # Transcendent Light+Dark convergence swell for Edras's Dual-Form Enlightenment
            _add(bgm, _pad([73.42, 110.0, 146.83, 220.0, 293.66, 369.99], dur + 0.15, 0.55, 0.65, shimmer=0.15), st, 0.34)
            _add(sfx, _riser(max(2.0, dur - 0.5), 95.0, 740.0), st + 0.35, 0.26)
            _add(sfx, _chrono_chime(2.0, 587.33), st + 0.45, 0.30)
        elif mtheme == "s2_final_schism":
            # Grand Act III Mythological Climax: Tamyn, Veera, Ilumia, Volkath+Maloch & Dual-Form Edras!
            is_peak = preset in ("holy_spear_convergence_1080p", "cataclysm_array_1080p", "soul_legion_1080p", "mythic_schism_climax_1080p", "ai_i2v_schism_impact", "battlefield_breakout_zoomout")
            ch = [110.0, 164.81, 220.0, 293.66, 440.0] if is_peak else [82.41, 146.83, 220.0, 293.66, 349.23]
            _add(bgm, _pad(ch, dur + 0.15, 0.15, 0.35, shimmer=0.16 if is_peak else 0.10), st, 0.46 if is_peak else 0.40)
            for ts in np.arange(st + 0.10, en - 0.20, 0.54):
                _add(bgm, drum, ts, 0.32)
            arp = [587.33, 698.46, 880.0, 1174.66, 1046.50, 880.0]
            for k, ts in enumerate(np.arange(st + 0.14, en - 0.20, 0.27)):
                _add(bgm, _note(arp[k % len(arp)], 0.27, 0.0), ts, 0.052, pan=0.28 if k % 2 else -0.28)
            if preset == "holy_spear_convergence_1080p":
                _add(sfx, _riser(max(1.8, dur - 0.5), 140.0, 820.0), st + 0.30, 0.26)
                _add(sfx, _shield_clang(1.2, 440.0, 3219), st + 0.45, 0.36)
            elif preset == "cataclysm_array_1080p":
                _add(sfx, _celestial_horn(2.2, 164.81), st + 0.20, 0.34)
                _add(sfx, _chrono_chime(2.0, 659.25), st + 0.35, 0.34)
            elif preset == "soul_legion_1080p":
                _add(sfx, _temple_bell(2.6, 164.81), st + 0.22, 0.34)
                _add(sfx, _chrono_chime(2.2, 587.33), st + 0.45, 0.30)
                _add(sfx, _riser(max(1.8, dur - 0.6), 130.0, 740.0), st + 0.30, 0.22)
            elif preset == "mythic_schism_climax_1080p":
                _add(sfx, _riser(max(2.4, dur - 0.5), 110.0, 920.0), st + 0.35, 0.32)
                _add(sfx, _celestial_horn(2.6, 146.83), st + 0.25, 0.38)
                _add(sfx, _lightning_crack(1.25, 3223), st + max(0.8, dur - 1.6), 0.44, pan=0.24)
            elif preset == "ai_i2v_schism_impact":
                _add(sfx, _whoosh(1.25, 3224, 1.0), max(0.0, st - 0.20), 0.70)
                _add(sfx, _boom(2.8, 280.0, 24.0), st + 0.20, 0.72)
                _add(sfx, _lightning_crack(1.3, 3225), st + 0.24, 0.54, pan=-0.22)
                _add(sfx, _pad([293.66, 440.0, 587.33, 880.0, 1174.66], 2.7, 0.08, 1.7, shimmer=0.26), st + 0.28, 0.38)
            elif preset == "battlefield_breakout_zoomout":
                for off in [0.25, 0.95, 1.65, 2.35]:
                    if st + off < en:
                        _add(sfx, _boom(1.4, 165.0, 32.0), st + off, 0.36)
                _add(sfx, _celestial_horn(2.4, 146.83), st + 0.35, 0.30)
                _add(sfx, _whoosh(min(3.0, dur), 3225, 0.55), st + 0.1, 0.50)
        elif mtheme == "s2_balance_epilogue":
            # Majestic bittersweet resolution chord: Golden Light & Amethyst Shadow in equilibrium
            _add(bgm, _pad([73.42, 110.0, 146.83, 185.0, 293.66], dur + 0.15, 0.70, 1.0, shimmer=0.07), st, 0.23)
            for off, f, d in [(0.6, 587.33, 1.8), (2.8, 659.25, 1.7), (5.0, 880.0, 2.1), (7.6, 739.99, 2.2)]:
                if st + off < en - 0.6:
                    _add(bgm, _note(f, d), st + off, 0.062, pan=0.14)
        elif mtheme == "s2b_cliffhanger":
            # Chilling Veera + Aleister trickster chord + distant Tulen thunder -> hard black cut to silence!
            _add(bgm, _pad([61.74, 123.47, 146.83, 185.0], max(0.5, dur - 0.05), 0.55, 0.08, shimmer=0.06), st, 0.19)
            _add(sfx, _boom(2.0, 96.0, 28.0), st + 0.35, 0.38)
            _add(sfx, _lightning_crack(0.95, 3228), st + max(0.6, dur * 0.48), 0.36, pan=0.25)
            bgm[int(en * SR) :] = 0.0
        elif mtheme == "s2_outro_echo":
            # Delayed soft atmospheric coda chord after the 0.40s hard-black-cut silence
            _add(bgm, _pad([73.42, 146.83, 220.0, 293.66], max(0.6, dur - 0.45), 0.70, 1.2, shimmer=0.05), st + 0.40, 0.16)
        elif mtheme == "s3_prologue_betrayal":
            # S2B_MOVIE Opening Omen: Temple of Light storm breach & Aleister's golden-violet crackle
            _add(bgm, _pad([73.42, 110.0, 146.83, 174.61, 220.0], dur + 0.15, 0.40, 0.50, shimmer=0.08), st, 0.31)
            _add(sfx, _boom(2.0, 120.0, 30.0), st + 0.25, 0.36)
            _add(sfx, _lightning_crack(1.0, 3300 + int(sc.get("index", 0))), st + 0.75, 0.35, pan=0.20)
            _add(sfx, _whoosh(min(3.0, dur), 331, 0.32), st + 0.12, 0.45)
        elif mtheme == "s3_trickster_web":
            # Aleister & Veera scheming web: sly pizzicato pulse, dark strings & Magic Prison surge
            is_trap = preset == "ai_i2v_prison_impact"
            _add(bgm, _pad([65.41, 98.0, 146.83, 196.0], dur + 0.15, 0.35, 0.45, shimmer=0.09 if is_trap else 0.05), st, 0.37 if is_trap else 0.28)
            pizz = [392.0, 466.16, 440.0, 349.23, 392.0, 523.25]
            for k, ts in enumerate(np.arange(st + 0.30, en - 0.35, 0.72 if is_trap else 0.96)):
                _add(bgm, _note(pizz[k % len(pizz)], 0.32, 0.0), ts, 0.062, pan=0.22 if k % 2 else -0.22)
            if is_trap:
                _add(sfx, _lightning_crack(1.15, 3304), st + 0.28, 0.44, pan=-0.16)
                _add(sfx, _boom(2.0, 180.0, 28.0), st + 0.24, 0.48)
                _add(sfx, _riser(min(2.0, max(0.8, dur - 0.5)), 110.0, 620.0), st + 0.35, 0.24)
        elif mtheme == "s3_thunder_pride":
            # Tulen's regal electric storm: bright high-voltage strings & crackling thunderbolts
            is_strike = preset == "ai_i2v_thunderbird_impact"
            _add(bgm, _pad([98.0, 146.83, 196.0, 293.66, 392.0], dur + 0.15, 0.22, 0.40, shimmer=0.14 if is_strike else 0.09), st, 0.41 if is_strike else 0.33)
            for ts in np.arange(st + 0.15, en - 0.25, 0.56 if is_strike else 0.84):
                _add(bgm, drum, ts, 0.30 if is_strike else 0.22)
            _add(sfx, _lightning_crack(1.20, 3306 + int(sc.get("index", 0))), st + 0.26, 0.48 if is_strike else 0.32, pan=0.20)
            if is_strike:
                _add(sfx, _boom(2.2, 220.0, 26.0), st + 0.24, 0.56)
                _add(sfx, _lightning_crack(1.05, 3307), st + 1.45, 0.42, pan=-0.22)
        elif mtheme == "s3_solar_oath":
            # Yorn's resolute mortal archer horn & sweeping golden solar volley
            _add(bgm, _pad([87.31, 130.81, 174.61, 261.63, 349.23], dur + 0.15, 0.30, 0.45, shimmer=0.13), st, 0.37)
            _add(sfx, _celestial_horn(2.2, 174.61), st + 0.25, 0.30)
            for k, off in enumerate([0.45, 0.80, 1.15, 1.55]):
                if st + off < en - 0.4:
                    _add(sfx, _arrow_snap(0.36, 1.0 + 0.08 * k, 3308 + k), st + off, 0.34, pan=-0.18 + 0.12 * k)
            _add(sfx, _riser(min(2.4, max(0.8, dur - 0.6)), 130.0, 740.0), max(st, en - 2.4), 0.24)
        elif mtheme == "s3_chrono_warmth":
            # Alice's crystalline chrono music-box warmth (s08) & time-freeze chime impact (s10)
            is_combat = preset == "ai_i2v_chrono_impact"
            _add(bgm, _pad([98.0, 146.83, 196.0, 246.94, 392.0], dur + 0.15, 0.45, 0.65, shimmer=0.11), st, 0.35 if is_combat else 0.23)
            chime_notes = [587.33, 739.99, 880.0, 1174.66, 880.0, 739.99]
            for k, ts in enumerate(np.arange(st + 0.40, en - 0.45, 0.88 if is_combat else 1.15)):
                _add(bgm, _note(chime_notes[k % len(chime_notes)], 0.90, 2.8), ts, 0.058, pan=0.18 if k % 2 else -0.18)
            if is_combat:
                _add(sfx, _chrono_chime(2.0, 587.33), st + 0.25, 0.44)
                _add(sfx, _boom(2.0, 170.0, 30.0), st + 0.32, 0.46)
                _add(sfx, _chrono_chime(1.6, 880.0), st + 1.55, 0.32, pan=-0.20)
            else:
                _add(sfx, _chrono_chime(1.6, 659.25), st + 0.45, 0.22, pan=0.14)
        elif mtheme == "s3_gospel_wings":
            # Lauriel's radiant cathedral choir & 1v5 Archangel Judgment chimes
            is_dance = preset == "ai_i2v_archangel_impact"
            _add(bgm, _pad([110.0, 164.81, 220.0, 277.18, 329.63], dur + 0.15, 0.25, 0.45, shimmer=0.14), st, 0.40 if is_dance else 0.35)
            for ts in np.arange(st + 0.15, en - 0.25, 0.58):
                _add(bgm, drum, ts, 0.26)
            _add(sfx, _celestial_horn(2.0, 164.81), st + 0.22, 0.28)
            _add(sfx, _chrono_chime(1.8, 783.99), st + 0.40, 0.32, pan=0.18)
            if is_dance:
                _add(sfx, _whoosh(1.4, 3312, 0.85), st + 0.20, 0.50)
                _add(sfx, _boom(2.1, 200.0, 28.0), st + 0.30, 0.50)
        elif mtheme == "s3_divine_wall":
            # Maloch's volcanic siege vs Xeniel's Angelic Splendor shield wall
            is_drop = preset == "ai_i2v_xeniel_descent"
            _add(bgm, _pad([65.41, 98.0, 146.83, 220.0], dur + 0.15, 0.22, 0.40, shimmer=0.11 if is_drop else 0.07), st, 0.42 if is_drop else 0.35)
            for ts in np.arange(st + 0.16, en - 0.22, 0.60 if is_drop else 0.78):
                _add(bgm, _boom(0.55, 110.0, 30.0), ts, 0.30)
            if is_drop:
                _add(sfx, _celestial_horn(2.4, 146.83), st + 0.15, 0.42)
                _add(sfx, _boom(2.4, 240.0, 26.0), st + 0.26, 0.58)
                _add(sfx, _shield_clang(1.4, 440.0, 3314), st + 0.34, 0.46)
            else:
                _add(sfx, _celestial_horn(2.0, 130.81), st + 0.35, 0.28)
                _add(sfx, _fire(dur), st, 0.16)
        elif mtheme == "s3_zen_purify":
            # Jinna's resonant temple bells, chanting drone & Relic Sanctum 10-orb vortex
            is_vortex = preset in ("ai_i2v_jinna_vortex", "jinna_sanctum_1080p")
            _add(bgm, _pad([82.41, 123.47, 164.81, 246.94, 329.63], dur + 0.15, 0.35, 0.55, shimmer=0.11), st, 0.39 if is_vortex else 0.29)
            _add(sfx, _temple_bell(2.8, 130.81), st + 0.25, 0.40 if is_vortex else 0.32)
            if is_vortex:
                for ts in np.arange(st + 0.18, en - 0.25, 0.54):
                    _add(bgm, drum, ts, 0.29)
                _add(sfx, _boom(2.1, 195.0, 28.0), st + 0.30, 0.50)
                _add(sfx, _temple_bell(2.2, 196.0), st + 1.55, 0.34, pan=-0.16)
        elif mtheme == "s3_red_inferno_grief":
            # Tragic crackling Red Hellfire engulfing the Tower of Contemplation around mortal scholar Ignis
            _add(bgm, _pad([65.41, 98.0, 130.81, 155.56], dur + 0.15, 0.65, 0.85, shimmer=0.04), st, 0.26)
            _add(sfx, _fire(dur), st, 0.26)
            _add(sfx, _boom(1.8, 130.0, 32.0), st + 0.30, 0.36)
            for off, f, d in [(0.8, 493.88, 2.2), (3.4, 440.0, 2.2), (6.2, 392.0, 2.4), (9.0, 349.23, 2.6)]:
                if st + off < en - 0.5:
                    _add(bgm, _note(f, d, 3.2), st + off, 0.058, pan=-0.15)
        elif mtheme == "s3_white_flame_miracle":
            # Miracle of the 100-year-extinguished White Holy Flame rekindling & purifying rain
            is_rain = preset == "ai_i2v_ignis_rain"
            _add(bgm, _pad([98.0, 146.83, 196.0, 293.66, 369.99, 440.0], dur + 0.15, 0.45, 0.60, shimmer=0.16), st, 0.40 if is_rain else 0.35)
            _add(sfx, _white_flame_roar(2.2, 3318 + int(sc.get("index", 0))), st + 0.28, 0.46 if is_rain else 0.38)
            _add(sfx, _celestial_horn(2.4, 196.0), st + 0.35, 0.34)
            if is_rain:
                for ts in np.arange(st + 0.15, en - 0.25, 0.56):
                    _add(bgm, drum, ts, 0.29)
                _add(sfx, _boom(2.0, 190.0, 30.0), st + 0.32, 0.46)
            else:
                _add(sfx, _riser(max(2.0, dur - 0.6), 110.0, 820.0), st + 0.35, 0.28)
        elif mtheme == "s3_holy_war_climax":
            # Grand Act III 7-Guardian Unified Sanctuary Climax: Ignis White Flame + 6 Guardians vs Maloch & Aleister!
            is_peak = preset in ("ignis_holyflame_1080p", "thunder_solar_chrono_1080p", "holy_war_sanctuary_climax_1080p", "ai_i2v_holywar_impact", "battlefield_breakout_zoomout")
            ch = [110.0, 164.81, 220.0, 293.66, 440.0] if is_peak else [87.31, 146.83, 220.0, 293.66, 349.23]
            _add(bgm, _pad(ch, dur + 0.15, 0.15, 0.35, shimmer=0.18 if is_peak else 0.12), st, 0.47 if is_peak else 0.41)
            for ts in np.arange(st + 0.10, en - 0.20, 0.52):
                _add(bgm, drum, ts, 0.33)
            arp = [587.33, 739.99, 880.0, 1174.66, 1046.50, 880.0]
            for k, ts in enumerate(np.arange(st + 0.14, en - 0.20, 0.26)):
                _add(bgm, _note(arp[k % len(arp)], 0.26, 0.0), ts, 0.054, pan=0.28 if k % 2 else -0.28)
            if preset == "thunder_solar_chrono_1080p":
                _add(sfx, _lightning_crack(1.05, 3321), st + 0.35, 0.42, pan=-0.20)
                _add(sfx, _arrow_snap(0.38, 1.12, 3322), st + 0.70, 0.36, pan=0.22)
                _add(sfx, _chrono_chime(1.6, 739.99), st + 0.25, 0.30)
            elif preset == "ignis_holyflame_1080p":
                _add(sfx, _white_flame_roar(2.0, 3320), st + 0.30, 0.38)
                _add(sfx, _celestial_horn(2.2, 164.81), st + 0.20, 0.32)
            elif preset == "holy_war_sanctuary_climax_1080p":
                _add(sfx, _riser(max(2.4, dur - 0.5), 110.0, 960.0), st + 0.30, 0.34)
                _add(sfx, _celestial_horn(2.6, 174.61), st + 0.25, 0.40)
                _add(sfx, _white_flame_roar(2.2, 3323), st + 0.55, 0.44)
                _add(sfx, _lightning_crack(1.15, 3324), st + max(0.9, dur - 1.5), 0.42, pan=-0.22)
            elif preset == "ai_i2v_holywar_impact":
                _add(sfx, _whoosh(1.25, 3324, 1.0), max(0.0, st - 0.20), 0.72)
                _add(sfx, _boom(2.9, 290.0, 24.0), st + 0.20, 0.74)
                _add(sfx, _white_flame_roar(2.5, 3325), st + 0.24, 0.62)
                _add(sfx, _lightning_crack(1.25, 3326), st + 0.30, 0.48, pan=0.20)
                _add(sfx, _celestial_horn(2.6, 196.0), st + 0.40, 0.40)
                _add(sfx, _pad([293.66, 440.0, 587.33, 880.0, 1174.66], 2.8, 0.08, 1.8, shimmer=0.28), st + 0.28, 0.40)
            elif preset == "battlefield_breakout_zoomout":
                for off in [0.25, 0.95, 1.65, 2.35]:
                    if st + off < en:
                        _add(sfx, _boom(1.4, 165.0, 32.0), st + off, 0.34)
                _add(sfx, _celestial_horn(2.6, 174.61), st + 0.30, 0.34)
                _add(sfx, _whoosh(min(3.0, dur), 3325, 0.55), st + 0.10, 0.48)
        elif mtheme == "s3_dawn_sanctuary":
            # Radiant humble D-major sunrise over Temple of Light (Ignis & Ilumia epilogue)
            _add(bgm, _pad([73.42, 110.0, 146.83, 185.0, 293.66, 369.99], dur + 0.15, 0.70, 1.0, shimmer=0.09), st, 0.24)
            _add(sfx, _temple_bell(2.6, 146.83), st + 0.45, 0.24)
            for off, f, d in [(0.6, 587.33, 1.8), (2.8, 739.99, 1.8), (5.2, 880.0, 2.1), (7.8, 1174.66, 2.3)]:
                if st + off < en - 0.6:
                    _add(bgm, _note(f, d), st + off, 0.062, pan=0.14)
        elif mtheme == "s3_postcredit_afata":
            # Ominous multi-arc cliffhanger (Veera S2C/S3A & disguised Aleister S7B) -> hard black cut!
            is_end_cut = sc.get("id") == "s28"
            _add(bgm, _pad([61.74, 123.47, 146.83, 185.0], max(0.5, dur - (0.05 if is_end_cut else 0.0)), 0.55, 0.08 if is_end_cut else 0.40, shimmer=0.06), st, 0.20)
            _add(sfx, _boom(2.0, 96.0, 28.0), st + 0.35, 0.38)
            _add(sfx, _lightning_crack(0.95, 3328 + int(sc.get("index", 0))), st + max(0.6, dur * 0.45), 0.34, pan=-0.22)
            if is_end_cut:
                bgm[int(en * SR) :] = 0.0
        elif mtheme == "s3_outro_echo":
            # Delayed serene platinum-gold coda chord after hard black cut
            _add(bgm, _pad([73.42, 146.83, 220.0, 293.66], max(0.6, dur - 0.45), 0.70, 1.2, shimmer=0.06), st + 0.40, 0.16)
        elif mtheme == "s2c_prologue_north":
            # S2C_MOVIE Opening: Lokheim obsidian war table & undercover spy Raz memorizing the Northern invasion plan
            _add(bgm, _pad([65.41, 98.0, 130.81, 155.56, 196.0], dur + 0.15, 0.40, 0.50, shimmer=0.07), st, 0.31)
            for ts in np.arange(st + 0.35, en - 0.35, 1.05):
                _add(bgm, drum, ts, 0.24)
            _add(sfx, _boom(2.0, 118.0, 30.0), st + 0.25, 0.36)
            _add(sfx, _whoosh(min(3.0, dur), 3601, 0.34), st + 0.15, 0.44)
        elif mtheme == "s2c_gilded_greed":
            # Gildur's gilded White-Red City hubris, Jinna's Linh Chau bell & Iron Mountains betrayal
            _add(bgm, _pad([73.42, 110.0, 146.83, 220.0], dur + 0.15, 0.38, 0.50, shimmer=0.08), st, 0.29)
            _add(sfx, _golden_gong(2.4, 164.81, 3602 + int(sc.get("index", 0))), st + 0.28, 0.34)
            if sc.get("id") == "s02":
                _add(sfx, _temple_bell(2.6, 130.81), st + max(0.8, dur * 0.48), 0.32, pan=0.18)
            else:
                _add(sfx, _whoosh(min(2.6, dur), 3603, 0.35), st + max(0.8, dur * 0.45), 0.36)
        elif mtheme == "s2c_iron_wrath":
            # Taara's Iron Mountains steel rage smashing Gildur's Golden Outpost
            _add(bgm, _pad([61.74, 92.50, 123.47, 185.0, 246.94], dur + 0.15, 0.20, 0.38, shimmer=0.12), st, 0.41)
            for ts in np.arange(st + 0.14, en - 0.24, 0.54):
                _add(bgm, drum, ts, 0.31)
            _add(sfx, _forge_hammer_slam(2.1, 110.0, 3604), st + 0.24, 0.52)
            _add(sfx, _molten_steel_roar(2.2, 3605), st + 0.36, 0.42, pan=-0.16)
            _add(sfx, _golden_gong(2.0, 174.61, 3606), st + max(1.2, dur * 0.50), 0.34, pan=0.20)
        elif mtheme == "s2c_bloody_axe":
            # Bloody Axe Viking warhorns & Ormarr's unbreakable snow fortress stand
            is_frenzy = preset == "ai_i2v_ormarr_frenzy"
            _add(bgm, _pad([65.41, 98.0, 146.83, 196.0, 293.66], dur + 0.15, 0.22, 0.40, shimmer=0.12 if is_frenzy else 0.08), st, 0.41 if is_frenzy else 0.33)
            for ts in np.arange(st + 0.15, en - 0.25, 0.52 if is_frenzy else 0.78):
                _add(bgm, drum, ts, 0.32 if is_frenzy else 0.25)
            _add(sfx, _viking_warhorn(2.6, 98.0, 3605 + int(sc.get("index", 0))), st + 0.22, 0.40 if is_frenzy else 0.34)
            if is_frenzy:
                _add(sfx, _nordic_stun_slam(1.9, 130.81, 3606), st + 0.28, 0.54)
                _add(sfx, _boom(2.1, 210.0, 28.0), st + 0.30, 0.50)
        elif mtheme == "s2c_plague_dirge":
            # Preyta's bitter necrotic dirge, Plague Wyvern wings & emerald acid storm
            is_plague = preset == "ai_i2v_preyta_plague"
            _add(bgm, _pad([58.27, 87.31, 116.54, 155.56, 207.65], dur + 0.15, 0.32, 0.48, shimmer=0.10 if is_plague else 0.06), st, 0.40 if is_plague else 0.30)
            _add(sfx, _wyvern_roar(2.4, 3608 + int(sc.get("index", 0))), st + 0.26, 0.42 if is_plague else 0.30)
            if is_plague:
                for ts in np.arange(st + 0.16, en - 0.24, 0.58):
                    _add(bgm, drum, ts, 0.28)
                _add(sfx, _plague_acid_burst(2.0, 3609), st + 0.28, 0.50)
                _add(sfx, _boom(2.0, 175.0, 28.0), st + 0.25, 0.46)
        elif mtheme == "s2c_natalya_lullaby":
            # Natalya's haunting lost-tribe lullaby motif erupting into emerald Death Ray prison break
            is_beam = preset == "ai_i2v_natalya_beam"
            _add(bgm, _pad([61.74, 92.50, 123.47, 185.0, 246.94], dur + 0.15, 0.35, 0.55, shimmer=0.11 if is_beam else 0.06), st, 0.40 if is_beam else 0.27)
            lull = [493.88, 440.0, 369.99, 329.63, 369.99, 440.0]
            for k, ts in enumerate(np.arange(st + 0.45, en - 0.45, 0.92 if is_beam else 1.25)):
                _add(bgm, _note(lull[k % len(lull)], 0.85, 3.0), ts, 0.056, pan=-0.18 if k % 2 else 0.18)
            _add(sfx, _nether_beast_hiss(2.0, 3610 + int(sc.get("index", 0))), st + 0.30, 0.38 if is_beam else 0.26)
            if is_beam:
                _add(sfx, _death_laser_beam(2.8, 3611), st + 0.24, 0.54)
                _add(sfx, _boom(2.0, 195.0, 28.0), st + 0.26, 0.46)
        elif mtheme == "s2c_shadow_omen":
            # Shadow Cave icy-lucid steel tension & Omen's Death's Beckon crimson chain hunt
            is_hunt = preset == "ai_i2v_omen_execute"
            _add(bgm, _pad([55.0, 82.41, 110.0, 146.83, 164.81], dur + 0.15, 0.25, 0.42, shimmer=0.11 if is_hunt else 0.05), st, 0.41 if is_hunt else 0.29)
            if is_hunt:
                for ts in np.arange(st + 0.14, en - 0.24, 0.52):
                    _add(bgm, drum, ts, 0.31)
                _add(sfx, _demon_chain_lash(1.9, 3613), st + 0.22, 0.52, pan=-0.15)
                _add(sfx, _abyssal_blade_flurry(2.4, 3614), st + 0.38, 0.48, pan=0.16)
                _add(sfx, _boom(2.0, 200.0, 26.0), st + 0.26, 0.48)
            else:
                _add(sfx, _demon_chain_lash(1.6, 3612), st + 0.42, 0.28)
        elif mtheme == "s2c_zephys_discipline":
            # Cold dawn rain, disciplined military pulse & Zephys's Death from Above skystrike
            is_strike = preset == "ai_i2v_zephys_skystrike"
            _add(bgm, _pad([65.41, 110.0, 146.83, 196.0, 220.0], dur + 0.15, 0.25, 0.42, shimmer=0.12 if is_strike else 0.07), st, 0.41 if is_strike else 0.30)
            for ts in np.arange(st + 0.20, en - 0.25, 0.56 if is_strike else 0.88):
                _add(bgm, drum, ts, 0.30 if is_strike else 0.22)
            _add(sfx, _doomspear_pierce(1.6, 3614 + int(sc.get("index", 0))), st + 0.30, 0.42 if is_strike else 0.28)
            if is_strike:
                _add(sfx, _skystrike_thunder_slam(2.6, 3615), st + 0.24, 0.56)
                _add(sfx, _lightning_crack(1.1, 3616), st + 0.36, 0.44, pan=0.20)
        elif mtheme == "s2c_raz_memory":
            # Intimate glowing memory of King Thane & Archangel Lauriel healing Raz's battered soul
            _add(bgm, _pad([87.31, 130.81, 174.61, 220.0, 261.63], dur + 0.15, 0.60, 0.85, shimmer=0.09), st, 0.25)
            for off, f, d in [(0.7, 523.25, 2.0), (3.1, 659.25, 2.0), (5.8, 783.99, 2.2), (9.2, 659.25, 2.4)]:
                if st + off < en - 0.5:
                    _add(bgm, _note(f, d, 2.6), st + off, 0.058, pan=0.16)
            _add(sfx, _chrono_chime(2.0, 659.25), st + max(0.9, dur * 0.48), 0.26, pan=-0.14)
        elif mtheme == "s2c_enzo_dawn":
            # Enzo's icy aristocratic dawn ritual strings & golden-crimson execution chains
            is_exec = preset == "ai_i2v_enzo_execute"
            _add(bgm, _pad([73.42, 110.0, 146.83, 220.0, 293.66], dur + 0.15, 0.24, 0.42, shimmer=0.12 if is_exec else 0.07), st, 0.40 if is_exec else 0.29)
            _add(sfx, _chain_sickle_whip(1.6, 3617 + int(sc.get("index", 0))), st + 0.24, 0.48 if is_exec else 0.30, pan=-0.18)
            if is_exec:
                for ts in np.arange(st + 0.14, en - 0.24, 0.52):
                    _add(bgm, drum, ts, 0.30)
                _add(sfx, _execution_slash_burst(2.6, 3618), st + 0.30, 0.54)
                _add(sfx, _boom(2.0, 200.0, 28.0), st + 0.26, 0.48)
        elif mtheme == "s2c_grand_breakout_climax":
            # Act III Battle of Bloody Axe Pass: All 9 S2C Heroes converging -> Raz Blazing Fist Breakout!
            is_peak = preset in ("northern_frontline_clash_1080p", "abyssal_border_trap_1080p", "border_breakout_climax_1080p", "ai_i2v_raz_flurry", "battlefield_breakout_zoomout")
            ch = [110.0, 164.81, 220.0, 293.66, 440.0] if is_peak else [82.41, 130.81, 196.0, 261.63, 329.63]
            _add(bgm, _pad(ch, dur + 0.15, 0.15, 0.35, shimmer=0.17 if is_peak else 0.11), st, 0.46 if is_peak else 0.40)
            for ts in np.arange(st + 0.10, en - 0.20, 0.50):
                _add(bgm, drum, ts, 0.33)
            arp = [523.25, 659.25, 783.99, 1046.50, 987.77, 783.99]
            for k, ts in enumerate(np.arange(st + 0.14, en - 0.20, 0.25)):
                _add(bgm, _note(arp[k % len(arp)], 0.25, 0.0), ts, 0.054, pan=0.28 if k % 2 else -0.28)
            if preset == "northern_frontline_clash_1080p":
                _add(sfx, _viking_warhorn(2.4, 98.0, 3619), st + 0.22, 0.40, pan=-0.20)
                _add(sfx, _forge_hammer_slam(1.9, 110.0, 3620), st + 0.48, 0.44, pan=0.18)
                _add(sfx, _demon_chain_lash(1.6, 3621), st + 1.10, 0.34)
            elif preset == "abyssal_border_trap_1080p":
                _add(sfx, _plague_acid_burst(1.9, 3622), st + 0.26, 0.42, pan=-0.22)
                _add(sfx, _chain_sickle_whip(1.6, 3623), st + 0.52, 0.44, pan=0.22)
            elif preset == "border_breakout_climax_1080p":
                _add(sfx, _riser(max(2.4, dur - 0.5), 110.0, 940.0), st + 0.30, 0.34)
                _add(sfx, _flame_fist_whoosh(1.8, 3624), st + 0.42, 0.48)
                _add(sfx, _celestial_horn(2.4, 164.81), st + 0.25, 0.36)
            elif preset == "ai_i2v_raz_flurry":
                _add(sfx, _whoosh(1.25, 3625, 1.0), max(0.0, st - 0.18), 0.72)
                _add(sfx, _inferno_flurry_impact(2.8, 3626), st + 0.20, 0.72)
                _add(sfx, _boom(2.8, 285.0, 24.0), st + 0.22, 0.72)
                _add(sfx, _chain_sickle_whip(1.4, 3627), st + 0.42, 0.42, pan=0.22)
                _add(sfx, _celestial_horn(2.6, 196.0), st + 0.45, 0.38)
                _add(sfx, _pad([261.63, 392.0, 523.25, 783.99, 1046.50], 2.8, 0.08, 1.8, shimmer=0.26), st + 0.28, 0.38)
            elif preset == "battlefield_breakout_zoomout":
                for off in [0.25, 0.95, 1.65, 2.35]:
                    if st + off < en:
                        _add(sfx, _boom(1.4, 165.0, 32.0), st + off, 0.34)
                _add(sfx, _viking_warhorn(2.6, 110.0, 3628), st + 0.28, 0.36, pan=-0.16)
                _add(sfx, _celestial_horn(2.6, 174.61), st + 0.40, 0.34, pan=0.16)
                _add(sfx, _whoosh(min(3.0, dur), 3629, 0.55), st + 0.10, 0.46)
        elif mtheme == "s2c_norman_blue_sky":
            # Radiant sunlit Norman triumph & Bloody Axe honor restored
            _add(bgm, _pad([73.42, 110.0, 146.83, 185.0, 293.66, 369.99], dur + 0.15, 0.65, 1.0, shimmer=0.10), st, 0.26)
            _add(sfx, _celestial_horn(2.4, 146.83), st + 0.35, 0.28)
            for off, f, d in [(0.6, 587.33, 1.8), (2.8, 739.99, 1.8), (5.2, 880.0, 2.1), (7.8, 1174.66, 2.3)]:
                if st + off < en - 0.6:
                    _add(bgm, _note(f, d), st + off, 0.062, pan=0.14)
        elif mtheme == "s2c_postcredit_deep_tomb":
            # Enzo's sunlit warning + Veera's deep-tomb tease + Kriknak S2D awakening -> hard black cut!
            is_end_cut = sc.get("id") == "s28"
            _add(bgm, _pad([55.0, 110.0, 138.59, 174.61], max(0.5, dur - (0.05 if is_end_cut else 0.0)), 0.55, 0.08 if is_end_cut else 0.40, shimmer=0.06), st, 0.21)
            _add(sfx, _boom(2.0, 92.0, 26.0), st + 0.35, 0.38)
            if is_end_cut:
                _add(sfx, _nether_beast_hiss(1.8, 3629), st + max(0.5, dur * 0.38), 0.34, pan=-0.18)
                bgm[int(en * SR) :] = 0.0
            else:
                _add(sfx, _chain_sickle_whip(1.4, 3627), st + 0.45, 0.28, pan=-0.18)
        elif mtheme == "s2c_outro_echo":
            # Delayed deep amber-crimson coda chord after hard black cut
            _add(bgm, _pad([73.42, 146.83, 220.0, 293.66], max(0.6, dur - 0.45), 0.70, 1.2, shimmer=0.06), st + 0.40, 0.16)
        elif mtheme == "s2d_abyss_overture":
            # Deep Lokheim Underbelly Overture: subterranean rumble + dark gothic brass & velvet suspense
            _add(bgm, _pad([65.41, 98.0, 130.81, 155.56, 196.0], dur + 0.15, 0.35, 0.45, shimmer=0.10), st, 0.36)
            for ts in np.arange(st + 0.25, en - 0.30, 1.35):
                _add(bgm, drum, ts, 0.25)
            _add(sfx, _boom(1.8, 125.0, 28.0), st + 0.35, 0.36)
        elif mtheme == "s2d_shadow_tomb":
            # Marja & Kriknak Deep Shadow Tomb: eerie insect-wing shimmer + haunting minor-second crypt choir
            _add(bgm, _pad([73.42, 110.0, 146.83, 174.61, 220.0], dur + 0.15, 0.55, 0.70, shimmer=0.14), st, 0.31)
            _add(sfx, _insect_wing_swarm(min(2.2, dur * 0.45), 4102 + int(sc.get("index", 0))), st + 0.28, 0.32, pan=-0.16)
            for off, f, d in [(0.8, 587.33, 1.8), (3.4, 622.25, 1.6), (6.2, 523.25, 2.0)]:
                if st + off < en - 0.6:
                    _add(bgm, _note(f, d, 4.5), st + off, 0.048, pan=0.18)
        elif mtheme == "s2d_toxic_carnival":
            # Mganga Dead Jungle & Hair-Snip Trap: twisted dark tritone carnival pluck + toxic vial sizzle
            _add(bgm, _pad([77.78, 110.0, 155.56, 185.0, 233.08], dur + 0.15, 0.40, 0.55, shimmer=0.13), st, 0.31)
            trit = [311.13, 440.0, 466.16, 369.99, 622.25]
            for k, ts in enumerate(np.arange(st + 0.25, en - 0.35, 0.62)):
                _add(bgm, _note(trit[k % len(trit)], 0.32, 6.0), ts, 0.046, pan=0.22 if k % 2 else -0.22)
            _add(sfx, _voodoo_flask_shatter(1.4, 4104 + int(sc.get("index", 0))), st + 0.32, 0.34, pan=0.16)
        elif mtheme == "s2d_reaper_scar":
            # Mina's Icy Gothic Grief & Scythe Fury: mournful gothic string chord + razor steel ring
            is_act = preset in ("ai_i2v_mina_whirl", "ai_i2v_mina_hook")
            _add(bgm, _pad([73.42, 110.0, 146.83, 174.61, 220.0], dur + 0.15, 0.35, 0.55, shimmer=0.12), st, 0.36 if is_act else 0.29)
            _add(sfx, _scythe_reap_slash(1.6, 4106 + int(sc.get("index", 0))), st + 0.22, 0.52 if is_act else 0.32, pan=-0.16)
            if is_act:
                for ts in np.arange(st + 0.14, en - 0.24, 0.52):
                    _add(bgm, drum, ts, 0.30)
                _add(sfx, _boom(1.8, 220.0, 26.0), st + 0.30, 0.50)
        elif mtheme == "s2d_imp_spark":
            # Zip's Playful-Chaotic Abyssal Spark: sprightly mischievous arpeggio + dimensional suction/roll bounce!
            is_act = preset in ("ai_i2v_zip_gobble", "ai_i2v_zip_roll")
            _add(bgm, _pad([98.0, 146.83, 196.0, 246.94, 293.66], dur + 0.15, 0.25, 0.45, shimmer=0.14), st, 0.37 if is_act else 0.28)
            arp = [587.33, 739.99, 880.0, 1174.66, 987.77, 783.99]
            for k, ts in enumerate(np.arange(st + 0.18, en - 0.25, 0.34 if is_act else 0.54)):
                _add(bgm, _note(arp[k % len(arp)], 0.22, 0.0), ts, 0.048, pan=0.25 if k % 2 else -0.25)
            if preset == "ai_i2v_zip_gobble":
                _add(sfx, _zip_gobble_vortex(2.2, 4109), st + 0.12, 0.62)
                _add(sfx, _boom(1.6, 210.0, 26.0), st + 0.48, 0.48)
            elif preset == "ai_i2v_zip_roll":
                _add(sfx, _zip_roll_bounce_boom(min(3.0, dur - 0.2), 4110), st + 0.10, 0.62)
                for ts in np.arange(st + 0.14, en - 0.24, 0.48):
                    _add(bgm, drum, ts, 0.30)
        elif mtheme == "s2d_glutton_awakes":
            # Grakk Awakening & Border Raid Breach: subterranean abyssal sub-bass + rattling iron chains!
            is_hook = preset == "ai_i2v_grakk_hook"
            _add(bgm, _pad([61.74, 92.50, 123.47, 155.56, 185.0], dur + 0.15, 0.30, 0.45, shimmer=0.12), st, 0.38 if is_hook else 0.32)
            for ts in np.arange(st + 0.20, en - 0.25, 0.72 if is_hook else 1.15):
                _add(bgm, drum, ts, 0.28)
            _add(sfx, _grakk_chain_hook(1.8, 4113 + int(sc.get("index", 0))), st + 0.22, 0.62 if is_hook else 0.38, pan=-0.12)
            if is_hook:
                _add(sfx, _shield_clang(1.0, 349.23, 4115), st + 0.42, 0.50, pan=0.20)
                _add(sfx, _boom(1.9, 230.0, 24.0), st + 0.36, 0.54)
        elif mtheme == "s2d_abyss_climax":
            # Act III All 6/6 S2D Outcasts Converge -> Grakk World Devourer 3-Beat Finale!
            is_peak = preset in ("marja_kriknak_crypt_1080p", "mina_zip_chaos_1080p", "abyss_devourer_climax_1080p", "ai_i2v_grakk_devour", "s2d_aftermath_zoomout")
            ch = [65.41, 98.0, 130.81, 155.56, 261.63, 311.13] if is_peak else [73.42, 110.0, 146.83, 174.61, 220.0]
            _add(bgm, _pad(ch, dur + 0.15, 0.15, 0.35, shimmer=0.18 if is_peak else 0.12), st, 0.46 if is_peak else 0.40)
            for ts in np.arange(st + 0.10, en - 0.20, 0.48):
                _add(bgm, drum, ts, 0.33)
            arp = [392.0, 466.16, 587.33, 783.99, 698.46, 587.33]
            for k, ts in enumerate(np.arange(st + 0.14, en - 0.20, 0.24)):
                _add(bgm, _note(arp[k % len(arp)], 0.24, 0.0), ts, 0.052, pan=0.28 if k % 2 else -0.28)
            if preset == "marja_kriknak_crypt_1080p":
                _add(sfx, _insect_wing_swarm(2.0, 4116), st + 0.18, 0.44, pan=-0.20)
                _add(sfx, _drone_dive_impact(2.2, 4117), st + 0.44, 0.48, pan=0.16)
            elif preset == "ai_i2v_mina_hook":
                _add(sfx, _voodoo_detonation_blast(2.0, 4118), st + 0.14, 0.48, pan=-0.20)
                _add(sfx, _scythe_reap_slash(1.6, 4119), st + 0.34, 0.54, pan=0.20)
                _add(sfx, _boom(1.8, 240.0, 24.0), st + 0.30, 0.50)
            elif preset == "mina_zip_chaos_1080p":
                _add(sfx, _dark_dominion_taunt(2.2, 4120), st + 0.16, 0.46, pan=-0.18)
                _add(sfx, _zip_roll_bounce_boom(2.4, 4121), st + 0.42, 0.50, pan=0.18)
            elif preset == "abyss_devourer_climax_1080p":
                _add(sfx, _grakk_chain_hook(1.8, 4122), st + 0.14, 0.54)
                _add(sfx, _riser(max(2.2, dur - 0.5), 95.0, 820.0), st + 0.28, 0.36)
                _add(sfx, _boom(2.0, 195.0, 22.0), st + 0.36, 0.48)
            elif preset == "ai_i2v_grakk_devour":
                _add(sfx, _whoosh(1.2, 4123, 1.0), max(0.0, st - 0.18), 0.70)
                _add(sfx, _grakk_devour_vortex(min(3.6, dur - 0.1), 4124), st + 0.08, 0.74)
                _add(sfx, _boom(2.8, 305.0, 18.0), st + 0.20, 0.70)
                _add(sfx, _shield_clang(1.0, 293.66, 4125), st + 0.46, 0.44, pan=0.22)
                _add(sfx, _pad([61.74, 123.47, 185.0, 246.94, 369.99], 2.8, 0.08, 1.8, shimmer=0.28), st + 0.26, 0.38)
            elif preset == "s2d_aftermath_zoomout":
                _add(sfx, _grakk_chain_hook(1.6, 4126), st + 0.20, 0.36, pan=-0.16)
                _add(sfx, _temple_bell(3.0, 92.50), st + 0.30, 0.36, pan=0.16)
                _add(sfx, _whoosh(min(3.0, dur), 4127, 0.52), st + 0.10, 0.44)
        elif mtheme == "s2d_epilogue_abyss":
            # Darkly humorous fractured Epilogue: Mina high heels vs Zip + Mganga slinking toward S3B!
            _add(bgm, _pad([73.42, 110.0, 146.83, 174.61, 220.0], dur + 0.15, 0.55, 0.85, shimmer=0.10), st, 0.25)
            for off, f, d in [(0.7, 587.33, 1.5), (3.2, 659.25, 1.4), (5.8, 622.25, 1.8), (8.6, 523.25, 2.0)]:
                if st + off < en - 0.6:
                    _add(bgm, _note(f, d, 3.0), st + off, 0.052, pan=-0.14)
        elif mtheme == "s2d_postcredit_afata":
            # Maloch & Veera aiming Grakk's eternal hunger straight at Afata World Tree (S3A) -> hard black cut!
            is_end_cut = sc.get("id") == "s24"
            _add(bgm, _pad([61.74, 123.47, 155.56, 185.0], max(0.5, dur - (0.05 if is_end_cut else 0.0)), 0.55, 0.08 if is_end_cut else 0.40, shimmer=0.08), st, 0.23)
            _add(sfx, _boom(2.0, 96.0, 24.0), st + 0.35, 0.40)
            if is_end_cut:
                _add(sfx, _grakk_chain_hook(1.5, 4128), st + max(0.4, dur * 0.34), 0.36, pan=-0.16)
                bgm[int(en * SR) :] = 0.0
        elif mtheme == "s2d_outro_echo":
            # Delayed deep emerald-obsidian coda chord after hard black cut
            _add(bgm, _pad([61.74, 123.47, 185.0, 246.94], max(0.6, dur - 0.45), 0.70, 1.2, shimmer=0.07), st + 0.40, 0.16)
        elif bt == "establishing":
            _add(bgm, _pad([73.42, 110.0, 146.83, 174.61], dur, 0.3, 0.25), st, 0.33)
            _add(sfx, _fire(dur), st, 0.22)
            for ts in np.arange(st + 0.25, en - 0.3, 1.55):
                _add(bgm, drum, ts, 0.25)
            _add(sfx, _boom(1.1, 130.0, 40.0), st + 0.45, 0.30)
        elif bt == "anomaly" and sc["id"] == "s01":
            _add(bgm, _pad([146.83, 220.0, 293.66, 329.63], dur, 0.7, 0.6, shimmer=0.06), st, 0.18)
            _add(sfx, _whoosh(1.0, 11, 0.22), max(0.0, st - 0.08), 0.65)
        elif "flashback" in preset:
            mid = st + dur * 0.50
            _add(bgm, _pad([87.31, 130.81, 174.61, 220.0], dur * 0.54, 1.0, 1.0, shimmer=0.04), st, 0.24)
            _add(bgm, _pad([73.42, 110.0, 174.61, 220.0], dur * 0.52, 1.0, 1.2, shimmer=0.05), mid, 0.24)
            for off, f, d in [(0.3, 587.33, 1.4), (1.8, 698.46, 1.2), (3.1, 880.0, 1.9), (5.5, 783.99, 1.4), (7.4, 698.46, 1.5), (9.6, 659.25, 1.8), (11.8, 587.33, 2.5)]:
                if st + off < en - 0.5:
                    _add(bgm, _note(f, d), st + off, 0.085, pan=-0.18)
        elif bt == "suspicion":
            _add(bgm, _pad([65.41, 98.0, 138.59, 196.0], dur, 0.5, 0.5, shimmer=0.03), st, 0.30)
            _add(sfx, _boom(2.0, 88.0, 32.0), st + dur * 0.60, 0.28)
        elif bt == "normal":
            _add(bgm, _pad([73.42, 110.0, 164.81, 220.0], dur, 0.25, 0.3), st, 0.35)
            for ts in np.arange(st + 0.15, en - 0.2, 1.05):
                _add(bgm, drum, ts, 0.28)
            _add(sfx, _riser(min(2.6, max(1.0, dur - 0.3)), 95.0, 480.0), max(st, en - 2.6), 0.22)
        elif bt == "climax":
            is_high = preset in ("starfall_summon_1080p", "blade_storm_1080p", "bullet_storm_1080p", "holy_judgment_1080p", "sanctuary_bloom_1080p", "excalibur_summon_1080p", "frost_axe_1080p", "floral_blade_1080p", "embertrail_sweep_1080p", "scatter_bolt_1080p", "dual_balance_1080p", "holy_spear_convergence_1080p", "immortal_steed_1080p", "shadow_swarm_1080p", "soul_legion_1080p", "cataclysm_array_1080p", "inferno_bats_1080p", "purgatory_leap_1080p", "magic_prison_1080p", "thunderbird_summon_1080p", "solar_arrow_1080p", "chrono_vortex_1080p", "chrono_mortar_1080p", "chrono_slow_crush_1080p", "chrono_duo_dread_1080p", "archangel_judgment_1080p", "xeniel_splendor_1080p", "jinna_sanctum_1080p", "ignis_holyflame_1080p", "gildur_kingdom_1080p", "taara_steelbody_1080p", "ormarr_frenzy_1080p", "preyta_plague_1080p", "natalya_beam_1080p", "omen_arena_1080p", "zephys_skystrike_1080p", "enzo_execution_1080p", "raz_flurry_1080p", "kriknak_drone_drop_1080p", "mganga_detonation_1080p", "mina_dominion_1080p", "zip_bloat_1080p", "grakk_devour_1080p", "chaos_arrow_summon_1080p", "wind_blade_aerial_1080p", "tempest_hurricane_summon_1080p", "earth_bastion_protect_1080p", "earth_splitter_summon_1080p", "spirit_mark_volley_1080p", "cocoon_break_summon_1080p", "verno_thorns_surge_1080p", "natures_realm_summon_1080p", "baldum_fortitude_charge_1080p", "wild_prison_summon_1080p", "krizzix_ambush_bolt_1080p", "camo_smoke_summon_1080p", "ai_i2v_thunder_cone", "ai_i2v_thunder_blink", "ai_i2v_solar_burst", "ai_i2v_solar_rain", "ai_i2v_chrono_burst", "ai_i2v_chrono_glide", "ai_i2v_chrono_shield", "ai_i2v_archangel_path", "ai_i2v_archangel_wings", "ai_i2v_xeniel_shield", "ai_i2v_xeniel_hammer", "ai_i2v_jinna_beads", "ai_i2v_jinna_banish", "ai_i2v_ignis_fireball", "ai_i2v_ignis_rain", "ai_i2v_gildur_blast", "ai_i2v_gildur_punch", "ai_i2v_taara_leap", "ai_i2v_taara_whirlwind", "ai_i2v_ormarr_charge", "ai_i2v_ormarr_slam", "ai_i2v_preyta_breath", "ai_i2v_preyta_bomb", "ai_i2v_natalya_spirits", "ai_i2v_natalya_nova", "ai_i2v_omen_beckon", "ai_i2v_omen_parry", "ai_i2v_zephys_dash", "ai_i2v_zephys_flurry", "ai_i2v_enzo_hook", "ai_i2v_enzo_pursuit", "ai_i2v_raz_vacuum", "ai_i2v_raz_uppercut", "ai_i2v_kriknak_larva", "ai_i2v_kriknak_charge", "ai_i2v_mganga_toxic", "ai_i2v_mganga_wave", "ai_i2v_mina_whirl", "ai_i2v_mina_hook", "ai_i2v_zip_hex", "ai_i2v_zip_gobble", "ai_i2v_grakk_quake", "ai_i2v_grakk_hook", "ai_i2v_telannas_eagle", "ai_i2v_telannas_penetrate", "ai_i2v_zill_windshift", "ai_i2v_zill_elemental", "ai_i2v_lumburr_shatter", "ai_i2v_lumburr_rampage", "ai_i2v_elandorr_butterfly", "ai_i2v_elandorr_dance", "ai_i2v_ybneth_rush", "ai_i2v_ybneth_clap", "ai_i2v_baldum_toss", "ai_i2v_baldum_stomp", "ai_i2v_krizzix_stealth", "ai_i2v_krizzix_pull", "ai_i2v_meteor_impact", "ai_i2v_blade_impact", "ai_i2v_silver_impact", "ai_i2v_holy_impact", "ai_i2v_sanctuary_impact", "ai_i2v_excalibur_impact", "ai_i2v_frost_impact", "ai_i2v_floral_impact", "ai_i2v_embertrail_impact", "ai_i2v_scatter_impact", "ai_i2v_dual_impact", "ai_i2v_spear_impact", "ai_i2v_abyss_impact", "ai_i2v_wraith_impact", "ai_i2v_soul_impact", "ai_i2v_cataclysm_impact", "ai_i2v_inferno_impact", "ai_i2v_purgatory_impact", "ai_i2v_prison_impact", "ai_i2v_thunderbird_impact", "ai_i2v_solar_impact", "ai_i2v_chrono_impact", "ai_i2v_archangel_impact", "ai_i2v_xeniel_descent", "ai_i2v_jinna_vortex", "ai_i2v_ignis_purify", "ai_i2v_gildur_kingdom", "ai_i2v_taara_rampage", "ai_i2v_ormarr_frenzy", "ai_i2v_preyta_plague", "ai_i2v_natalya_beam", "ai_i2v_omen_execute", "ai_i2v_zephys_skystrike", "ai_i2v_enzo_execute", "ai_i2v_raz_flurry", "ai_i2v_kriknak_dive", "ai_i2v_mganga_burst", "ai_i2v_mina_reap", "ai_i2v_zip_roll", "ai_i2v_grakk_devour", "ai_i2v_chaos_arrow_impact", "ai_i2v_zill_tornado_impact", "ai_i2v_lumburr_quake_impact", "ai_i2v_elandorr_cocoon_impact", "ai_i2v_ybneth_seeds_impact", "ai_i2v_baldum_prison_impact", "ai_i2v_krizzix_vanish_impact", "battlefield_epic_zoomout", "battlefield_breakout_zoomout", "thunder_aftermath_zoomout", "solar_aftermath_zoomout", "chrono_aftermath_zoomout", "archangel_aftermath_zoomout", "xeniel_aftermath_zoomout", "jinna_aftermath_zoomout", "ignis_aftermath_zoomout", "gildur_aftermath_zoomout", "taara_aftermath_zoomout", "ormarr_aftermath_zoomout", "preyta_aftermath_zoomout", "natalya_aftermath_zoomout", "omen_aftermath_zoomout", "zephys_aftermath_zoomout", "enzo_aftermath_zoomout", "raz_aftermath_zoomout", "kriknak_aftermath_zoomout", "mganga_aftermath_zoomout", "mina_aftermath_zoomout", "zip_aftermath_zoomout", "grakk_aftermath_zoomout", "telannas_aftermath_zoomout", "zill_aftermath_zoomout", "lumburr_aftermath_zoomout", "elandorr_aftermath_zoomout", "verno_aftermath_zoomout", "baldum_aftermath_zoomout", "krizzix_aftermath_zoomout")
            ch = [98.0, 196.0, 293.66, 392.0, 587.33] if is_high else [73.42, 146.83, 220.0, 293.66, 349.23]
            _add(bgm, _pad(ch, dur + 0.15, 0.15, 0.35, shimmer=0.12 if is_high else 0.08), st, 0.45 if is_high else 0.40)
            for ts in np.arange(st + 0.1, en - 0.2, 0.625):
                _add(bgm, drum, ts, 0.30)
            arp = [587.33, 698.46, 880.0, 1174.66, 880.0, 698.46]
            for k, ts in enumerate(np.arange(st + 0.15, en - 0.2, 0.3125)):
                _add(bgm, _note(arp[k % len(arp)], 0.32, 0.0), ts, 0.05, pan=0.25 if k % 2 else -0.25)
            if preset in ("starfall_summon_1080p", "blade_storm_1080p", "bullet_storm_1080p", "holy_judgment_1080p", "sanctuary_bloom_1080p", "excalibur_summon_1080p", "frost_axe_1080p", "floral_blade_1080p", "embertrail_sweep_1080p", "scatter_bolt_1080p", "dual_balance_1080p", "holy_spear_convergence_1080p", "immortal_steed_1080p", "shadow_swarm_1080p", "soul_legion_1080p", "cataclysm_array_1080p", "inferno_bats_1080p", "purgatory_leap_1080p", "magic_prison_1080p", "thunderbird_summon_1080p", "solar_arrow_1080p", "chrono_vortex_1080p", "chrono_mortar_1080p", "chrono_slow_crush_1080p", "chrono_duo_dread_1080p", "archangel_judgment_1080p", "xeniel_splendor_1080p", "jinna_sanctum_1080p", "ignis_holyflame_1080p", "gildur_kingdom_1080p", "taara_steelbody_1080p", "ormarr_frenzy_1080p", "preyta_plague_1080p", "natalya_beam_1080p", "omen_arena_1080p", "zephys_skystrike_1080p", "enzo_execution_1080p", "raz_flurry_1080p", "kriknak_drone_drop_1080p", "mganga_detonation_1080p", "mina_dominion_1080p", "zip_bloat_1080p", "grakk_devour_1080p", "chaos_arrow_summon_1080p", "wind_blade_aerial_1080p", "tempest_hurricane_summon_1080p", "earth_bastion_protect_1080p", "earth_splitter_summon_1080p", "spirit_mark_volley_1080p", "cocoon_break_summon_1080p", "verno_thorns_surge_1080p", "natures_realm_summon_1080p", "baldum_fortitude_charge_1080p", "wild_prison_summon_1080p", "krizzix_ambush_bolt_1080p", "camo_smoke_summon_1080p"):
                _add(sfx, _riser(max(2.0, dur - 0.6), 120.0, 760.0), st + 0.5, 0.28)
                if preset == "thunderbird_summon_1080p":
                    _add(sfx, _lightning_crack(1.2, 2070), st + 0.25, 0.48, pan=-0.20)
                    _add(sfx, _lightning_crack(1.4, 2071), st + max(1.2, dur - 1.8), 0.54, pan=0.22)
                    _add(sfx, _boom(1.8, 170.0, 30.0), st + 0.35, 0.42)
                elif preset == "solar_arrow_1080p":
                    _add(sfx, _arrow_snap(0.45, 0.85, 2170), st + 0.22, 0.46)
                    _add(sfx, _pad([293.66, 440.0, 587.33, 880.0], max(1.5, dur - 0.4), 0.35, 0.45, shimmer=0.22), st + 0.30, 0.26)
                    _add(sfx, _boom(1.6, 160.0, 32.0), st + max(0.8, dur - 1.5), 0.40)
                elif preset == "chrono_vortex_1080p":
                    _add(sfx, _chrono_chime(1.6, 523.25), st + 0.18, 0.46, pan=-0.20)
                    _add(sfx, _chrono_chime(1.6, 659.25), st + max(1.2, dur - 1.6), 0.50, pan=0.20)
                    _add(sfx, _boom(1.7, 155.0, 28.0), st + 0.35, 0.40)
                elif preset == "chrono_mortar_1080p":
                    # High whistling parabolic artillery arc -> rising warning shimmer
                    _add(sfx, _chrono_chime(1.0, 783.99), st + 0.10, 0.44, pan=-0.32)
                    _add(sfx, _whoosh(min(2.2, dur * 0.55), 2216, 0.96), st + 0.25, 0.58)
                    _add(sfx, _chrono_chime(1.2, 587.33), st + max(0.8, dur - 1.3), 0.46, pan=0.28)
                elif preset == "chrono_slow_crush_1080p":
                    # Heavy descending slow-motion clockwork chimes + deep sub-gravity pulse
                    _add(sfx, _chrono_chime(2.0, 329.63), st + 0.15, 0.52)
                    _add(sfx, _boom(2.4, 130.0, 24.0), st + 0.28, 0.54)
                    _add(sfx, _chrono_chime(1.8, 261.63), st + max(1.4, dur * 0.52), 0.48)
                elif preset == "archangel_judgment_1080p":
                    # Cathedral Gospel bells + ascending celestial choir chord
                    _add(sfx, _chrono_chime(2.0, 440.0), st + 0.14, 0.50, pan=-0.22)
                    _add(sfx, _chrono_chime(2.0, 659.25), st + max(1.1, dur - 1.7), 0.52, pan=0.22)
                    _add(sfx, _pad([293.66, 440.0, 587.33, 880.0, 1174.66], max(1.6, dur - 0.4), 0.30, 0.65, shimmer=0.28), st + 0.28, 0.32)
                    _add(sfx, _boom(1.8, 165.0, 28.0), st + 0.35, 0.44)
                elif preset == "xeniel_splendor_1080p":
                    # Heroic cathedral brass horn fanfare + ascending angelic wings whoosh + salvation halo chime
                    _add(sfx, _celestial_horn(2.4, 146.83), st + 0.12, 0.50, pan=-0.18)
                    _add(sfx, _celestial_horn(2.2, 220.0), st + max(1.0, dur - 2.1), 0.46, pan=0.18)
                    _add(sfx, _chrono_chime(1.8, 587.33), st + 0.28, 0.44, pan=0.0)
                    _add(sfx, _pad([146.83, 293.66, 440.0, 587.33, 880.0], max(1.8, dur - 0.35), 0.35, 0.65, shimmer=0.26), st + 0.24, 0.32)
                    _add(sfx, _boom(1.8, 160.0, 28.0), st + 0.32, 0.44)
                elif preset == "jinna_sanctum_1080p":
                    # Deep bronze monastery temple bell + surging Zen Relic Sanctum chime swirl
                    _add(sfx, _temple_bell(2.8, 130.81), st + 0.10, 0.46)
                    _add(sfx, _chrono_chime(1.8, 523.25), st + 0.32, 0.38, pan=-0.22)
                    _add(sfx, _chrono_chime(1.8, 659.25), st + max(1.0, dur - 1.9), 0.40, pan=0.22)
                    _add(sfx, _pad([130.81, 196.0, 261.63, 392.0, 523.25], max(1.8, dur - 0.35), 0.35, 0.65, shimmer=0.24), st + 0.24, 0.30)
                    _add(sfx, _boom(1.8, 155.0, 26.0), st + 0.30, 0.40)
                elif preset == "ignis_holyflame_1080p":
                    # White Holy Flame Hỏa Trận ignition roar + cathedral horn swell + crystalline fire choir
                    _add(sfx, _white_flame_roar(2.4, 2607), st + 0.10, 0.48)
                    _add(sfx, _celestial_horn(2.4, 146.83), st + 0.20, 0.42, pan=-0.18)
                    _add(sfx, _chrono_chime(1.8, 659.25), st + max(1.0, dur - 1.8), 0.38, pan=0.20)
                    _add(sfx, _pad([146.83, 293.66, 440.0, 587.33, 880.0], max(1.8, dur - 0.35), 0.35, 0.65, shimmer=0.26), st + 0.24, 0.30)
                    _add(sfx, _boom(1.8, 160.0, 28.0), st + 0.30, 0.40)
                elif preset == "gildur_kingdom_1080p":
                    # Imperial Vương Quốc Vàng golden gong resonance + heavy brass fanfare + molten gold aura hum
                    _add(sfx, _golden_gong(2.8, 164.81, 2707), st + 0.10, 0.48)
                    _add(sfx, _celestial_horn(2.4, 130.81), st + 0.22, 0.42, pan=-0.18)
                    _add(sfx, _chrono_chime(1.8, 659.25), st + max(1.0, dur - 1.8), 0.38, pan=0.20)
                    _add(sfx, _pad([130.81, 196.0, 261.63, 392.0, 523.25], max(1.8, dur - 0.35), 0.35, 0.65, shimmer=0.26), st + 0.24, 0.30)
                    _add(sfx, _boom(1.8, 165.0, 26.0), st + 0.30, 0.42)
                elif preset == "taara_steelbody_1080p":
                    # Thân Thể Thép roaring Iron-Mountain forge furnace + steel-anvil resonance + fierce low war-horn
                    _add(sfx, _forge_hammer_slam(2.0, 110.0, 2807), st + 0.08, 0.54)
                    _add(sfx, _molten_steel_roar(2.6, 2808), st + 0.18, 0.50)
                    _add(sfx, _celestial_horn(2.4, 110.0), st + 0.26, 0.44, pan=-0.16)
                    _add(sfx, _pad([110.0, 164.81, 220.0, 261.63, 329.63], max(1.8, dur - 0.35), 0.30, 0.65, shimmer=0.22), st + 0.24, 0.32)
                    _add(sfx, _boom(2.0, 175.0, 24.0), st + 0.32, 0.46)
                elif preset == "ormarr_frenzy_1080p":
                    # Hiên Ngang roaring Nordic Bloody-Axe warhorn + amber Man Lực thunder crackle + heroic storm brass
                    _add(sfx, _viking_warhorn(2.6, 98.0, 2907), st + 0.08, 0.52, pan=-0.14)
                    _add(sfx, _nordic_stun_slam(1.8, 130.81, 2908), st + 0.22, 0.52)
                    _add(sfx, _whoosh(2.2, 2909, 0.94), st + 0.30, 0.48)
                    _add(sfx, _pad([98.0, 146.83, 196.0, 293.66, 392.0], max(1.8, dur - 0.35), 0.30, 0.65, shimmer=0.24), st + 0.24, 0.32)
                    _add(sfx, _boom(2.0, 170.0, 24.0), st + 0.32, 0.44)
                elif preset == "preyta_plague_1080p":
                    # Siêu Khuẩn skeletal Plague Wyvern roar + emerald shield hum + tragic gothic organ chord
                    _add(sfx, _wyvern_roar(2.6, 3007), st + 0.08, 0.52)
                    _add(sfx, _plague_acid_burst(2.2, 3008), st + 0.24, 0.44, pan=0.14)
                    _add(sfx, _temple_bell(2.4, 116.54), st + 0.16, 0.36, pan=-0.18)
                    _add(sfx, _pad([116.54, 174.61, 207.65, 293.66, 349.23], max(1.8, dur - 0.35), 0.32, 0.65, shimmer=0.22), st + 0.24, 0.34)
                    _add(sfx, _boom(1.8, 155.0, 24.0), st + 0.30, 0.42)
                elif preset == "natalya_beam_1080p":
                    # Tia Sáng Tử Vong hex shield activation + Độc Nha Thú hiss-roar + rising plasma laser core hum
                    _add(sfx, _nether_beast_hiss(2.4, 3107), st + 0.08, 0.52)
                    _add(sfx, _shield_clang(1.0, 440.0, 3108), st + 0.22, 0.38, pan=-0.22)
                    _add(sfx, _shield_clang(0.9, 523.25, 3109), st + 0.55, 0.36, pan=0.22)
                    _add(sfx, _pad([123.47, 185.0, 246.94, 311.13, 369.99], max(1.8, dur - 0.35), 0.30, 0.65, shimmer=0.26), st + 0.22, 0.34)
                    _add(sfx, _boom(1.8, 165.0, 26.0), st + 0.28, 0.42)
                elif preset == "omen_arena_1080p":
                    # Sát Vực Sword-Pillar ground slam + taut crimson chains locking raiders in dark arena
                    _add(sfx, _boom(2.0, 195.0, 22.0), st + 0.08, 0.56)
                    _add(sfx, _demon_chain_lash(2.2, 3207), st + 0.16, 0.54, pan=-0.16)
                    _add(sfx, _demon_chain_lash(1.8, 3208), st + 0.54, 0.46, pan=0.18)
                    _add(sfx, _pad([92.50, 138.59, 185.0, 220.0, 277.18], max(1.8, dur - 0.35), 0.30, 0.65, shimmer=0.22), st + 0.22, 0.34)
                elif preset == "zephys_skystrike_1080p":
                    # Không Kích aerial vault whoosh + sapphire-violet sky lightning lock + cold storm chord
                    _add(sfx, _whoosh(1.4, 3307, 0.96), st + 0.06, 0.56)
                    _add(sfx, _lightning_crack(1.2, 3308), st + 0.20, 0.50, pan=-0.18)
                    _add(sfx, _lightning_crack(1.2, 3309), st + max(1.0, dur - 1.6), 0.52, pan=0.18)
                    _add(sfx, _pad([110.0, 164.81, 220.0, 246.94, 329.63], max(1.8, dur - 0.35), 0.30, 0.65, shimmer=0.24), st + 0.22, 0.34)
                    _add(sfx, _boom(1.8, 160.0, 26.0), st + 0.30, 0.42)
                elif preset == "enzo_execution_1080p":
                    # Hành Quyết taut golden-crimson chain lock + sunlit inquisitor cathedral chimes + dawn brass swell
                    _add(sfx, _chain_sickle_whip(1.8, 3407), st + 0.06, 0.56, pan=-0.16)
                    _add(sfx, _chrono_chime(2.0, 587.33), st + 0.18, 0.44, pan=0.18)
                    _add(sfx, _celestial_horn(2.4, 146.83), st + 0.26, 0.44, pan=-0.14)
                    _add(sfx, _chain_sickle_whip(1.4, 3408), st + max(1.0, dur - 1.7), 0.50, pan=0.16)
                    _add(sfx, _pad([146.83, 220.0, 293.66, 349.23, 440.0], max(1.8, dur - 0.35), 0.30, 0.65, shimmer=0.26), st + 0.22, 0.34)
                    _add(sfx, _boom(1.8, 165.0, 26.0), st + 0.32, 0.42)
                elif preset == "raz_flurry_1080p":
                    # Tả Xung Hữu Đột roaring boxing inferno chi charge + heroic Norman brass horn swell
                    _add(sfx, _flame_fist_whoosh(1.8, 3507), st + 0.06, 0.56)
                    _add(sfx, _fire(max(1.8, dur - 0.4)), st + 0.14, 0.38)
                    _add(sfx, _celestial_horn(2.4, 130.81), st + 0.22, 0.46, pan=-0.14)
                    _add(sfx, _pad([130.81, 196.0, 261.63, 329.63, 392.0], max(1.8, dur - 0.35), 0.30, 0.65, shimmer=0.26), st + 0.22, 0.34)
                    _add(sfx, _boom(1.9, 175.0, 24.0), st + 0.30, 0.44)
                elif preset == "kriknak_drone_drop_1080p":
                    # Hiểm Họa Không Trung obsidian beetle wing ascent + eerie larval target-lock shimmer + crypt bass swell
                    _add(sfx, _insect_wing_swarm(min(2.6, dur - 0.3), 3607), st + 0.06, 0.58)
                    _add(sfx, _riser(max(1.8, dur - 0.5), 115.0, 860.0), st + 0.25, 0.32)
                    _add(sfx, _pad([73.42, 110.0, 146.83, 185.0, 220.0], max(1.8, dur - 0.35), 0.30, 0.65, shimmer=0.22), st + 0.20, 0.34)
                    _add(sfx, _boom(1.8, 160.0, 24.0), st + 0.32, 0.42)
                elif preset == "mganga_detonation_1080p":
                    # Độc Dược 5-stack Voodoo skull lock -> eerie bubbling swamp resonance + sinister carnival chime riser
                    _add(sfx, _voodoo_flask_shatter(min(2.2, dur - 0.3), 3707), st + 0.08, 0.54)
                    _add(sfx, _riser(max(1.8, dur - 0.5), 125.0, 880.0), st + 0.25, 0.34)
                    _add(sfx, _pad([77.78, 110.0, 155.56, 185.0, 233.08], max(1.8, dur - 0.35), 0.30, 0.65, shimmer=0.24), st + 0.20, 0.34)
                    _add(sfx, _boom(1.8, 165.0, 24.0), st + 0.32, 0.42)
                elif preset == "mina_dominion_1080p":
                    # Ma Lực Bóng Tối scythe butt slam -> deep crimson taunt vortex surge + metallic revenge ring
                    _add(sfx, _scythe_reap_slash(min(2.2, dur - 0.3), 3807), st + 0.06, 0.56)
                    _add(sfx, _riser(max(1.8, dur - 0.5), 110.0, 840.0), st + 0.24, 0.34)
                    _add(sfx, _pad([73.42, 110.0, 146.83, 174.61, 220.0], max(1.8, dur - 0.35), 0.30, 0.65, shimmer=0.24), st + 0.20, 0.34)
                    _add(sfx, _boom(2.0, 175.0, 24.0), st + 0.30, 0.46)
                elif preset == "zip_bloat_1080p":
                    # Béo Đô Đô max balloon bloat charge -> shimmering dimensional cyan vortex + energetic riser for Lăn Long Lóc
                    _add(sfx, _zip_gobble_vortex(min(2.2, dur - 0.3), 3907), st + 0.06, 0.54)
                    _add(sfx, _riser(max(1.8, dur - 0.5), 140.0, 960.0), st + 0.22, 0.36)
                    _add(sfx, _pad([98.0, 146.83, 196.0, 246.94, 293.66], max(1.8, dur - 0.35), 0.30, 0.65, shimmer=0.28), st + 0.20, 0.34)
                    _add(sfx, _boom(1.8, 185.0, 26.0), st + 0.30, 0.44)
                elif preset == "grakk_devour_1080p":
                    # Nuốt Chửng hollow belly ribcage opening -> rattling chains + cavernous emerald soul-vacuum riser
                    _add(sfx, _grakk_chain_hook(min(2.0, dur - 0.3), 4007), st + 0.06, 0.54)
                    _add(sfx, _riser(max(1.8, dur - 0.5), 95.0, 740.0), st + 0.24, 0.36)
                    _add(sfx, _pad([61.74, 92.50, 123.47, 155.56, 185.0], max(1.8, dur - 0.35), 0.30, 0.65, shimmer=0.26), st + 0.20, 0.36)
                    _add(sfx, _boom(2.0, 170.0, 22.0), st + 0.30, 0.48)
                elif preset == "chaos_arrow_summon_1080p":
                    # Hỗn Mang Tiễn celestial bow draw -> golden Morning Star & abyssal dual-helix convergence riser!
                    _add(sfx, _starlight_bow_volley(min(2.0, dur - 0.3), 4107), st + 0.06, 0.54)
                    _add(sfx, _riser(max(1.8, dur - 0.5), 146.83, 1046.5), st + 0.22, 0.36)
                    _add(sfx, _pad([146.83, 220.0, 293.66, 369.99, 440.0], max(1.8, dur - 0.35), 0.30, 0.65, shimmer=0.30), st + 0.18, 0.34)
                    _add(sfx, _boom(1.9, 175.0, 26.0), st + 0.28, 0.44)
                elif preset == "wind_blade_aerial_1080p":
                    # EP42 Zill s04: Aerial Phong Đao boomerang twin crescent blades slicing demon wings in mid-air!
                    _add(sfx, _wind_blade_gale(min(2.2, dur - 0.3), 4204), st + 0.12, 0.58, pan=-0.22)
                    _add(sfx, _whoosh(0.55, 4205, 0.96), st + 0.52, 0.56, pan=0.26)
                    _add(sfx, _wind_blade_gale(min(2.0, max(1.0, dur * 0.42)), 4206), st + max(1.2, dur * 0.52), 0.54, pan=0.18)
                    _add(sfx, _shield_clang(0.75, 440.0, 4207), st + max(1.4, dur * 0.58), 0.42, pan=-0.16)
                elif preset == "tempest_hurricane_summon_1080p":
                    # EP42 Zill s07a: Phong Ba towering jade cyclone riser + howling wind blades!
                    _add(sfx, _wind_blade_gale(min(2.2, dur - 0.3), 4207), st + 0.06, 0.60)
                    _add(sfx, _riser(max(1.8, dur - 0.5), 130.81, 1174.66), st + 0.20, 0.38)
                    _add(sfx, _pad([130.81, 196.0, 261.63, 392.0, 523.25], max(1.8, dur - 0.35), 0.30, 0.65, shimmer=0.30), st + 0.18, 0.34)
                    _add(sfx, _boom(1.9, 168.0, 24.0), st + 0.28, 0.46)
                elif preset == "earth_bastion_protect_1080p":
                    # EP43 Lumburr s04: Ỷ Mạnh Vệ Yếu golden stone-armor bastion deflecting abyssal axe!
                    _add(sfx, _seismic_stone_slam(min(1.8, dur - 0.3), 4304), st + 0.10, 0.56)
                    _add(sfx, _shield_clang(0.95, 293.66, 4305), st + 0.48, 0.52, pan=0.18)
                    _add(sfx, _celestial_horn(2.2, 98.0), st + max(1.0, dur * 0.45), 0.38, pan=-0.16)
                elif preset == "earth_splitter_summon_1080p":
                    # EP43 Lumburr s07a: Long Trời Lở Đất tectonic rumble + levitating boulders + ancient earth horn riser!
                    _add(sfx, _seismic_stone_slam(min(2.0, dur - 0.3), 4307), st + 0.06, 0.60)
                    _add(sfx, _celestial_horn(2.4, 73.42), st + 0.16, 0.42)
                    _add(sfx, _riser(max(1.8, dur - 0.5), 73.42, 620.0), st + 0.22, 0.38)
                    _add(sfx, _pad([73.42, 110.0, 146.83, 220.0, 293.66], max(1.8, dur - 0.35), 0.30, 0.65, shimmer=0.26), st + 0.18, 0.36)
                elif preset == "spirit_mark_volley_1080p":
                    # EP44 Eland'orr s04: 3-stack Tinh Linh Ấn spirit-bolt volley + crystalline butterfly detonation!
                    _add(sfx, _spirit_lute_flutter(min(2.0, dur - 0.3), 4404), st + 0.08, 0.56, pan=-0.18)
                    for k, pn in enumerate((-0.26, 0.0, 0.26)):
                        _add(sfx, _note(783.99 + k * 130.81, 0.28, 0.0), st + 0.32 + k * 0.18, 0.22, pan=pn)
                    _add(sfx, _boom(1.5, 210.0, 28.0), st + max(1.0, dur * 0.52), 0.44)
                elif preset == "cocoon_break_summon_1080p":
                    # EP44 Eland'orr s07a: Phá Kén soaring elven lute bloom + rising crystalline butterfly wings!
                    _add(sfx, _spirit_lute_flutter(min(2.2, dur - 0.3), 4407), st + 0.06, 0.60)
                    _add(sfx, _chrono_chime(2.2, 659.25), st + 0.22, 0.38, pan=-0.18)
                    _add(sfx, _riser(max(1.8, dur - 0.5), 196.0, 1318.51), st + 0.20, 0.36)
                    _add(sfx, _pad([130.81, 196.0, 261.63, 392.0, 523.25], max(1.8, dur - 0.35), 0.30, 0.65, shimmer=0.32), st + 0.18, 0.36)
                elif preset == "verno_thorns_surge_1080p":
                    # EP45 Y'bneth s04: Nội tại Đất Mẹ bush heal chime + Dây Leo whipping thorny vines!
                    _add(sfx, _chrono_chime(1.2, 587.33), st + 0.10, 0.36, pan=-0.16)
                    _add(sfx, _verno_vine_whip(min(1.8, dur - 0.3), 4504), st + 0.38, 0.60, pan=0.14)
                    _add(sfx, _boom(1.6, 175.0, 26.0), st + max(1.0, dur * 0.54), 0.48)
                elif preset == "natures_realm_summon_1080p":
                    # EP45 Y'bneth s07a: Hạt Giống Sinh Mệnh deep ancient forest horn + emerald barrier expansion riser!
                    _add(sfx, _verno_vine_whip(min(2.0, dur - 0.3), 4507), st + 0.06, 0.58)
                    _add(sfx, _celestial_horn(2.4, 98.0), st + 0.16, 0.44, pan=-0.14)
                    _add(sfx, _riser(max(1.8, dur - 0.5), 110.0, 880.0), st + 0.22, 0.36)
                    _add(sfx, _pad([98.0, 146.83, 196.0, 293.66, 392.0], max(1.8, dur - 0.35), 0.30, 0.65, shimmer=0.28), st + 0.18, 0.36)
                elif preset == "baldum_fortitude_charge_1080p":
                    # EP46 Baldum s04: Nội tại Cường Tráng steel-stone parry + Cosmic Totem thunder smash!
                    _add(sfx, _shield_clang(0.95, 246.94, 4604), st + 0.12, 0.54, pan=-0.16)
                    _add(sfx, _totem_hoof_stomp(min(1.9, dur - 0.3), 4605), st + 0.36, 0.62)
                    _add(sfx, _chrono_chime(1.3, 659.25), st + max(1.0, dur * 0.55), 0.36, pan=0.20)
                elif preset == "wild_prison_summon_1080p":
                    # EP46 Baldum s07a: Địa Giam Andura Cosmic Totem slam + time-lock chime + tectonic cavern riser!
                    _add(sfx, _totem_hoof_stomp(min(2.0, dur - 0.3), 4607), st + 0.06, 0.62)
                    _add(sfx, _chrono_chime(2.2, 523.25), st + 0.16, 0.42, pan=-0.18)
                    _add(sfx, _celestial_horn(2.4, 82.41), st + 0.20, 0.46, pan=0.14)
                    _add(sfx, _riser(max(1.8, dur - 0.5), 82.41, 780.0), st + 0.22, 0.38)
                    _add(sfx, _pad([82.41, 123.47, 164.81, 246.94, 329.63], max(1.8, dur - 0.35), 0.30, 0.65, shimmer=0.30), st + 0.18, 0.36)
                elif preset == "krizzix_ambush_bolt_1080p":
                    # EP47 Krizzix s04: Nội tại Ẩn Đột stealth bush bolt slow burst!
                    _add(sfx, _chameleon_vanish_shimmer(min(1.8, dur - 0.3), 4704), st + 0.10, 0.58, pan=-0.18)
                    _add(sfx, _boom(1.5, 200.0, 30.0), st + 0.46, 0.48)
                    _add(sfx, _chrono_chime(1.2, 783.99), st + max(1.0, dur * 0.54), 0.34, pan=0.22)
                elif preset == "camo_smoke_summon_1080p":
                    # EP47 Krizzix s07a: Màn Khói Ẩn Thân / Ngụy Trang Đồng Bộ squad stealth shroud & vision ping riser!
                    _add(sfx, _chameleon_vanish_shimmer(min(2.0, dur - 0.3), 4707), st + 0.06, 0.60)
                    _add(sfx, _chrono_chime(2.0, 880.0), st + 0.24, 0.38, pan=0.20)
                    _add(sfx, _riser(max(1.8, dur - 0.5), 146.83, 1174.66), st + 0.20, 0.36)
                    _add(sfx, _pad([146.83, 220.0, 293.66, 440.0, 587.33], max(1.8, dur - 0.35), 0.30, 0.65, shimmer=0.30), st + 0.18, 0.34)
            elif preset == "ai_i2v_thunder_cone":
                for k, pn in enumerate((-0.35, 0.0, 0.35)):
                    _add(sfx, _lightning_crack(0.75, 2050 + k), st + 0.22 + k * 0.14, 0.50, pan=pn)
                _add(sfx, _whoosh(0.65, 2055, 0.92), st + 0.15, 0.54)
                _add(sfx, _boom(1.8, 220.0, 28.0), st + 0.42, 0.56)
            elif preset == "ai_i2v_thunder_blink":
                _add(sfx, _whoosh(0.42, 2060, 1.0), st + 0.06, 0.64, pan=-0.32)
                _add(sfx, _lightning_crack(0.65, 2061), st + 0.10, 0.54, pan=-0.25)
                for k, pn in enumerate((-0.42, 0.42, -0.22, 0.22, 0.0)):
                    _add(sfx, _lightning_crack(0.45, 2062 + k), st + 0.26 + k * 0.12, 0.44, pan=pn)
                _add(sfx, _boom(2.0, 240.0, 26.0), st + 0.36, 0.62)
            elif preset == "ai_i2v_solar_burst":
                # Explosive Tên Nổ blast + rapid 7-arrow Vô Tận Tên golden volley
                _add(sfx, _arrow_snap(0.38, 0.90, 2150), st + 0.12, 0.56, pan=-0.25)
                _add(sfx, _boom(1.9, 250.0, 26.0), st + 0.32, 0.64)
                for k in range(7):
                    _add(sfx, _arrow_snap(0.24, 1.05 + k * 0.06, 2151 + k), st + 0.58 + k * 0.11, 0.40, pan=-0.30 + k * 0.10)
            elif preset == "ai_i2v_solar_rain":
                # Sky-piercing volley -> 10 cascading falling golden sun-arrows hammering shields
                _add(sfx, _whoosh(0.55, 2160, 0.96), st + 0.08, 0.56)
                for k in range(10):
                    pn = -0.45 + (k % 5) * 0.22
                    t_ar = st + 0.24 + k * 0.13
                    _add(sfx, _arrow_snap(0.26, 1.15 - (k % 3) * 0.08, 2161 + k), t_ar, 0.38, pan=pn)
                    if k % 2 == 0:
                        _add(sfx, _boom(0.65, 210.0, 34.0), t_ar + 0.05, 0.34, pan=pn)
                _add(sfx, _boom(2.0, 235.0, 26.0), st + 0.44, 0.56)
            elif preset == "ai_i2v_chrono_burst":
                # Time-freeze chime snap + explosive Vụ Nổ Thời Không shockwave + speed shimmer
                _add(sfx, _chrono_chime(1.2, 659.25), st + 0.12, 0.52, pan=-0.22)
                _add(sfx, _whoosh(0.55, 2250, 0.95), st + 0.18, 0.56)
                _add(sfx, _boom(1.9, 240.0, 26.0), st + 0.32, 0.64)
                _add(sfx, _chrono_chime(1.0, 880.0), st + 0.44, 0.42, pan=0.25)
            elif preset == "ai_i2v_chrono_glide":
                # Whipping agile wind-glide whoosh past heavy missed axe slam + sparkling speed chimes
                _add(sfx, _boom(1.3, 195.0, 32.0), st + 0.14, 0.54, pan=-0.35)
                _add(sfx, _whoosh(0.50, 2255, 0.98), st + 0.20, 0.60, pan=0.25)
                for k, hz in enumerate((880.0, 1046.50, 1318.51)):
                    _add(sfx, _chrono_chime(0.65, hz), st + 0.28 + k * 0.15, 0.34, pan=-0.10 + k * 0.20)
            elif preset == "ai_i2v_chrono_shield":
                # Crystalline Lá Chắn Thời Không dome expansion + deflected fire burst + speed surge
                _add(sfx, _chrono_chime(1.4, 587.33), st + 0.08, 0.50, pan=0.0)
                _add(sfx, _whoosh(0.65, 2260, 0.92), st + 0.18, 0.54)
                _add(sfx, _boom(1.8, 210.0, 30.0), st + 0.34, 0.56)
                for k, f in enumerate((783.99, 987.77, 1174.66)):
                    _add(sfx, _chrono_chime(0.85, f), st + 0.40 + k * 0.18, 0.34, pan=-0.28 + k * 0.28)
            elif preset == "ai_i2v_archangel_path":
                # Con Đường Sám Hối twin-phase holy wave slash -> resonant Trời Phạt brand pop
                _add(sfx, _whoosh(0.55, 2350, 0.96), st + 0.10, 0.60, pan=-0.25)
                _add(sfx, _chrono_chime(1.2, 659.25), st + 0.16, 0.50, pan=0.0)
                _add(sfx, _boom(1.9, 250.0, 26.0), st + 0.32, 0.64)
                _add(sfx, _chrono_chime(1.1, 987.77), st + 0.56, 0.46, pan=0.28)
            elif preset == "ai_i2v_archangel_wings":
                # Whipping angel-wing blink evade past heavy blades + 3 homing holy bolts striking armor
                _add(sfx, _boom(1.4, 210.0, 30.0), st + 0.12, 0.54, pan=-0.36)
                _add(sfx, _whoosh(0.42, 2360, 1.0), st + 0.18, 0.64, pan=0.30)
                for k, hz in enumerate((880.0, 1108.73, 1318.51)):
                    _add(sfx, _chrono_chime(0.75, hz), st + 0.28 + k * 0.14, 0.40, pan=0.25 - k * 0.28)
                    _add(sfx, _boom(0.75, 235.0, 34.0), st + 0.34 + k * 0.14, 0.36, pan=-0.25 + k * 0.18)
            elif preset == "ai_i2v_xeniel_shield":
                # Thần Hộ Thể heavy metallic shield block -> sacred dome detonation + Sách Thánh Tích rune hammer counter
                _add(sfx, _shield_clang(1.25, 392.0, 2450), st + 0.08, 0.62, pan=-0.16)
                _add(sfx, _whoosh(0.50, 2451, 0.96), st + 0.22, 0.56)
                _add(sfx, _boom(2.0, 255.0, 24.0), st + 0.34, 0.68)
                _add(sfx, _chrono_chime(1.2, 587.33), st + 0.38, 0.46, pan=0.22)
                _add(sfx, _shield_clang(1.0, 523.25, 2452), st + 0.72, 0.44, pan=0.28)
            elif preset == "ai_i2v_xeniel_hammer":
                # Chùy Thần Lực leaping heavy hammer slam -> golden lightning stun shockwave across marble steps
                _add(sfx, _whoosh(0.45, 2460, 1.0), st + 0.06, 0.60, pan=-0.20)
                _add(sfx, _boom(2.2, 285.0, 22.0), st + 0.24, 0.74)
                _add(sfx, _lightning_crack(0.90, 2461), st + 0.26, 0.56, pan=0.0)
                _add(sfx, _shield_clang(1.1, 329.63, 2462), st + 0.32, 0.48, pan=0.24)
                _add(sfx, _chrono_chime(1.1, 783.99), st + 0.55, 0.38, pan=-0.22)
            elif preset == "ai_i2v_jinna_beads":
                # Loạn Hạt ricocheting golden Spirit Orbs -> piercing Ấn Chú beam shattering iron tower shield
                for k, (pn, hz) in enumerate(((-0.28, 659.25), (0.30, 783.99), (-0.12, 987.77), (0.38, 1174.66))):
                    _add(sfx, _chrono_chime(0.65, hz), st + 0.08 + k * 0.14, 0.42, pan=pn)
                    _add(sfx, _shield_clang(0.55, 440.0 + k * 55.0, 2550 + k), st + 0.12 + k * 0.14, 0.38, pan=pn)
                _add(sfx, _whoosh(0.52, 2555, 0.96), st + 0.22, 0.58)
                _add(sfx, _boom(1.9, 250.0, 24.0), st + 0.36, 0.66)
            elif preset == "ai_i2v_jinna_banish":
                # Hàng Yêu Phục Ma fearless forward dash -> heavy bronze bell pulse & circular gravity slow shockwave
                _add(sfx, _whoosh(0.42, 2560, 1.0), st + 0.06, 0.54)
                _add(sfx, _temple_bell(2.2, 146.83), st + 0.18, 0.46)
                _add(sfx, _boom(2.2, 260.0, 22.0), st + 0.24, 0.54)
                _add(sfx, _chrono_chime(1.2, 523.25), st + 0.36, 0.36, pan=0.24)
            elif preset == "ai_i2v_ignis_fireball":
                # Hỏa Cầu white-flame cone burst + Hỏa Hồn brand ignition + White-Flame Shield chime
                _add(sfx, _whoosh(0.48, 2650, 0.96), st + 0.08, 0.52)
                _add(sfx, _white_flame_roar(1.8, 2651), st + 0.16, 0.50)
                _add(sfx, _boom(1.8, 240.0, 26.0), st + 0.30, 0.52)
                _add(sfx, _chrono_chime(1.1, 783.99), st + 0.42, 0.36, pan=-0.20)
            elif preset == "ai_i2v_ignis_rain":
                # Hỏa Hoạn cascading rain of White Holy Fire + crackling stun freeze
                _add(sfx, _white_flame_roar(2.2, 2660), st + 0.10, 0.48)
                for k, pn in enumerate((-0.40, 0.40, -0.20, 0.20, 0.0)):
                    t_r = st + 0.18 + k * 0.18
                    _add(sfx, _whoosh(0.35, 2661 + k, 0.88), t_r, 0.36, pan=pn)
                    _add(sfx, _boom(0.85, 220.0 - k * 10.0, 28.0), t_r + 0.06, 0.30, pan=pn)
                _add(sfx, _chrono_chime(1.2, 880.0), st + 0.48, 0.34)
            elif preset == "ai_i2v_gildur_blast":
                # Vụ Nổ Vàng ranged molten-gold blast detonation + Bàn Tay Vàng golden barrier arrow deflect
                _add(sfx, _shield_clang(1.1, 440.0, 2750), st + 0.08, 0.46, pan=-0.24)
                _add(sfx, _whoosh(0.45, 2751, 0.96), st + 0.18, 0.56)
                _add(sfx, _golden_gong(1.8, 220.0, 2752), st + 0.28, 0.46, pan=0.22)
                _add(sfx, _boom(1.9, 255.0, 26.0), st + 0.30, 0.58)
                _add(sfx, _chrono_chime(1.0, 783.99), st + 0.42, 0.34, pan=0.26)
            elif preset == "ai_i2v_gildur_punch":
                # Quả Đấm Vàng golden flash dash -> heavy reinforced Bàn Tay Vàng iron-shield knockback smash
                _add(sfx, _whoosh(0.38, 2760, 1.0), st + 0.06, 0.62, pan=-0.26)
                _add(sfx, _shield_clang(1.35, 349.23, 2761), st + 0.22, 0.64, pan=0.12)
                _add(sfx, _boom(2.2, 290.0, 22.0), st + 0.24, 0.70)
                _add(sfx, _golden_gong(1.6, 196.0, 2762), st + 0.30, 0.44, pan=0.20)
            elif preset == "ai_i2v_taara_leap":
                # Trăn Trối soaring leap whoosh -> earth-shattering black-steel warhammer ground slam & magma fissure crack
                _add(sfx, _whoosh(0.42, 2850, 1.0), st + 0.05, 0.62, pan=-0.20)
                _add(sfx, _forge_hammer_slam(2.1, 108.0, 2851), st + 0.22, 0.68)
                _add(sfx, _boom(2.2, 280.0, 22.0), st + 0.24, 0.66)
                _add(sfx, _molten_steel_roar(1.6, 2852), st + 0.32, 0.38, pan=0.18)
            elif preset == "ai_i2v_taara_whirlwind":
                # Đập Tan + Chiến Ý dual 360° blazing hammer sweeps shattering golden Veda tower shields
                _add(sfx, _whoosh(0.42, 2860, 1.0), st + 0.06, 0.60, pan=-0.30)
                _add(sfx, _shield_clang(1.35, 329.63, 2861), st + 0.20, 0.62, pan=0.24)
                _add(sfx, _forge_hammer_slam(1.8, 123.47, 2862), st + 0.24, 0.62)
                _add(sfx, _whoosh(0.40, 2863, 0.96), st + 0.62, 0.56, pan=0.28)
                _add(sfx, _shield_clang(1.20, 392.0, 2864), st + 0.76, 0.54, pan=-0.20)
                _add(sfx, _boom(2.0, 260.0, 24.0), st + 0.78, 0.58)
            elif preset == "ai_i2v_ormarr_charge":
                # Búa Cuồng explosive Viking dash -> upward warhammer launch + Man Lực golden stun crack!
                _add(sfx, _whoosh(0.38, 2950, 1.0), st + 0.05, 0.62, pan=-0.24)
                _add(sfx, _nordic_stun_slam(1.9, 146.83, 2951), st + 0.20, 0.68)
                _add(sfx, _lightning_crack(0.75, 2952), st + 0.24, 0.46, pan=0.18)
                _add(sfx, _shield_clang(1.1, 349.23, 2953), st + 0.28, 0.50, pan=0.26)
                _add(sfx, _boom(2.0, 275.0, 22.0), st + 0.26, 0.64)
            elif preset == "ai_i2v_ormarr_slam":
                # Búa Tạ + 3 Chiến Dã seismic ice-shattering hammer slam -> heavy Man Lực stun shockwave!
                _add(sfx, _whoosh(0.42, 2960, 1.0), st + 0.06, 0.58, pan=-0.16)
                _add(sfx, _nordic_stun_slam(2.2, 110.0, 2961), st + 0.20, 0.74)
                _add(sfx, _lightning_crack(0.95, 2962), st + 0.24, 0.52, pan=0.0)
                _add(sfx, _boom(2.4, 290.0, 20.0), st + 0.22, 0.70)
                _add(sfx, _shield_clang(1.15, 293.66, 2963), st + 0.36, 0.46, pan=0.22)
            elif preset == "ai_i2v_preyta_breath":
                # Hơi Độc Hại aerial skeletal wyvern screech -> sweeping corrosive emerald toxic breath torrent
                _add(sfx, _wyvern_roar(2.0, 3050), st + 0.06, 0.50, pan=-0.18)
                _add(sfx, _whoosh(0.65, 3051, 0.96), st + 0.16, 0.56)
                _add(sfx, _plague_acid_burst(2.0, 3052), st + 0.22, 0.58, pan=0.16)
                _add(sfx, _boom(1.8, 220.0, 26.0), st + 0.28, 0.54)
            elif preset == "ai_i2v_preyta_bomb":
                # Bom Hoại Tử necrotic sphere detonation -> knockback shockwave + sizzling golden armor corrosion
                _add(sfx, _whoosh(0.42, 3060, 0.96), st + 0.06, 0.54, pan=-0.16)
                _add(sfx, _plague_acid_burst(2.2, 3061), st + 0.18, 0.66)
                _add(sfx, _boom(2.2, 265.0, 22.0), st + 0.20, 0.66)
                _add(sfx, _shield_clang(1.1, 349.23, 3062), st + 0.28, 0.44, pan=0.22)
            elif preset == "ai_i2v_natalya_spirits":
                # Ác Quỷ Tụ Hội: 5 converging demonic emerald spirit shrieks slamming golden Veda shields
                _add(sfx, _nether_beast_hiss(1.8, 3150), st + 0.05, 0.48, pan=-0.18)
                for k, pn in enumerate((-0.36, -0.18, 0.0, 0.18, 0.36)):
                    _add(sfx, _whoosh(0.32, 3151 + k, 0.98), st + 0.14 + k * 0.09, 0.46, pan=pn)
                    _add(sfx, _shield_clang(0.75, 329.63 + k * 28.0, 3156 + k), st + 0.24 + k * 0.09, 0.38, pan=-pn)
                _add(sfx, _plague_acid_burst(1.8, 3162), st + 0.26, 0.52, pan=0.14)
                _add(sfx, _boom(1.9, 235.0, 24.0), st + 0.30, 0.56)
            elif preset == "ai_i2v_natalya_nova":
                # Quả Cầu Hắc Ám swirling dark-emerald stun vortex + seismic implosion & knockback
                _add(sfx, _whoosh(0.55, 3164, 0.98), st + 0.05, 0.54, pan=-0.12)
                _add(sfx, _lightning_crack(1.1, 3165), st + 0.18, 0.54)
                _add(sfx, _plague_acid_burst(2.2, 3166), st + 0.20, 0.64)
                _add(sfx, _boom(2.3, 275.0, 20.0), st + 0.22, 0.68)
                _add(sfx, _shield_clang(1.1, 349.23, 3167), st + 0.32, 0.44, pan=0.20)
            elif preset == "ai_i2v_omen_beckon":
                # Sát Kiếm crimson chain-blade whip lashing & yanking raiders off their boots
                _add(sfx, _whoosh(0.42, 3250, 0.98), st + 0.04, 0.56, pan=-0.22)
                _add(sfx, _demon_chain_lash(2.0, 3251), st + 0.14, 0.66)
                _add(sfx, _shield_clang(0.95, 293.66, 3252), st + 0.28, 0.48, pan=0.22)
                _add(sfx, _boom(1.8, 240.0, 24.0), st + 0.32, 0.56)
            elif preset == "ai_i2v_omen_parry":
                # Sát Niệm dead-calm crimson barrier deflecting & cracking Commander's battle-axe!
                _add(sfx, _shield_clang(1.4, 466.16, 3260), st + 0.10, 0.72)
                _add(sfx, _lightning_crack(0.95, 3261), st + 0.14, 0.56, pan=0.16)
                _add(sfx, _shield_clang(0.90, 587.33, 3262), st + 0.26, 0.52, pan=-0.20)
                _add(sfx, _boom(2.0, 255.0, 22.0), st + 0.16, 0.62)
            elif preset == "ai_i2v_zephys_dash":
                # Đâm Lao piercing lightning spear dash shattering Veda golden shields
                _add(sfx, _whoosh(0.45, 3350, 1.0), st + 0.04, 0.58, pan=-0.24)
                _add(sfx, _doomspear_pierce(1.8, 3351), st + 0.12, 0.68)
                _add(sfx, _shield_clang(1.1, 369.99, 3352), st + 0.22, 0.56, pan=0.20)
                _add(sfx, _boom(1.8, 240.0, 24.0), st + 0.26, 0.58)
            elif preset == "ai_i2v_zephys_flurry":
                # Liên Kích 5 rapid-fire blue-violet spear strikes shattering halberds & armor
                for k, pn in enumerate((-0.34, 0.34, -0.18, 0.18, 0.0)):
                    _add(sfx, _doomspear_pierce(0.55, 3360 + k), st + 0.08 + k * 0.13, 0.52, pan=pn)
                    _add(sfx, _shield_clang(0.65, 392.0 + k * 40.0, 3366 + k), st + 0.14 + k * 0.13, 0.44, pan=-pn)
                _add(sfx, _lightning_crack(0.95, 3372), st + 0.30, 0.48)
                _add(sfx, _boom(1.9, 250.0, 24.0), st + 0.42, 0.58)
            elif preset == "ai_i2v_enzo_hook":
                # Câu Hồn spinning sickle whip -> metallic chain snap locking onto Abyssal Commander armor
                _add(sfx, _whoosh(0.45, 3450, 1.0), st + 0.04, 0.56, pan=-0.22)
                _add(sfx, _chain_sickle_whip(1.9, 3451), st + 0.12, 0.68)
                _add(sfx, _shield_clang(1.05, 440.0, 3452), st + 0.26, 0.54, pan=0.22)
                _add(sfx, _boom(1.8, 235.0, 24.0), st + 0.30, 0.56)
            elif preset == "ai_i2v_enzo_pursuit":
                # Truy Bức high-speed side dash + violent chain yank hurling Commander into his vanguard
                _add(sfx, _whoosh(0.38, 3460, 1.0), st + 0.04, 0.62, pan=0.26)
                _add(sfx, _chain_sickle_whip(1.7, 3461), st + 0.10, 0.66, pan=-0.12)
                for k, pn in enumerate((-0.32, 0.0, 0.32)):
                    _add(sfx, _shield_clang(0.75, 369.99 + k * 48.0, 3462 + k), st + 0.24 + k * 0.14, 0.48, pan=pn)
                _add(sfx, _boom(1.9, 245.0, 24.0), st + 0.34, 0.58)
            elif preset == "ai_i2v_raz_vacuum":
                # Cú Đấm Chân Không blistering fiery vacuum fireball shattering dark shields
                _add(sfx, _whoosh(0.40, 3550, 1.0), st + 0.04, 0.58, pan=-0.22)
                _add(sfx, _flame_fist_whoosh(1.8, 3551), st + 0.10, 0.70)
                _add(sfx, _shield_clang(0.95, 349.23, 3552), st + 0.28, 0.50, pan=0.22)
                _add(sfx, _boom(1.9, 240.0, 24.0), st + 0.26, 0.58)
            elif preset == "ai_i2v_raz_uppercut":
                # Cú Đấm Thăng Hoa explosive rising fire uppercut launching plague captains skyward
                _add(sfx, _whoosh(0.42, 3560, 1.0), st + 0.04, 0.60)
                _add(sfx, _flame_fist_whoosh(1.9, 3561), st + 0.10, 0.72)
                _add(sfx, _fire(1.8), st + 0.16, 0.42)
                _add(sfx, _boom(2.0, 255.0, 22.0), st + 0.20, 0.62)
            elif preset == "ai_i2v_kriknak_larva":
                # Ấu Trùng Quỷ venomous ghost-larvae swarm launch -> chitinous parasite latch & emerald-violet explosion!
                _add(sfx, _insect_wing_swarm(1.6, 3650), st + 0.04, 0.62, pan=-0.18)
                _add(sfx, _plague_acid_burst(1.8, 3651), st + 0.22, 0.64, pan=0.16)
                _add(sfx, _shield_clang(0.90, 329.63, 3652), st + 0.30, 0.48, pan=0.20)
                _add(sfx, _boom(1.8, 240.0, 24.0), st + 0.32, 0.58)
            elif preset == "ai_i2v_kriknak_charge":
                # Bọ Húc high-velocity armored horn rush slicing through knights + life-siphon hiss
                _add(sfx, _whoosh(0.42, 3660, 1.0), st + 0.04, 0.62)
                _add(sfx, _insect_wing_swarm(1.7, 3661), st + 0.08, 0.56)
                for k, pn in enumerate((-0.30, 0.30)):
                    _add(sfx, _shield_clang(0.85, 369.99 + k * 55.0, 3662 + k), st + 0.18 + k * 0.16, 0.52, pan=pn)
                _add(sfx, _boom(1.9, 250.0, 22.0), st + 0.24, 0.60)
            elif preset == "ai_i2v_mganga_toxic":
                # Độc Khí glass poison flask shatter -> rolling green acid mist + Voodoo Tà Thuật mark tick
                _add(sfx, _whoosh(0.38, 3750, 0.94), st + 0.04, 0.54, pan=-0.24)
                _add(sfx, _voodoo_flask_shatter(1.8, 3751), st + 0.16, 0.62, pan=0.18)
                _add(sfx, _plague_acid_burst(1.7, 3752), st + 0.26, 0.58, pan=0.20)
                _add(sfx, _boom(1.6, 220.0, 26.0), st + 0.28, 0.52)
            elif preset == "ai_i2v_mganga_wave":
                # Độc Tố sweeping voodoo wave corroding squad to 5 stacks + shimmering heal swirl around Mganga
                _add(sfx, _whoosh(0.50, 3760, 0.98), st + 0.06, 0.58, pan=-0.20)
                _add(sfx, _voodoo_flask_shatter(1.7, 3761), st + 0.14, 0.56, pan=0.16)
                _add(sfx, _plague_acid_burst(1.9, 3762), st + 0.22, 0.60)
                _add(sfx, _chrono_chime(1.2, 622.25), st + 0.32, 0.38, pan=-0.28)
                _add(sfx, _boom(1.8, 235.0, 24.0), st + 0.26, 0.56)
            elif preset == "ai_i2v_mina_whirl":
                # Vũ Điệu Lưỡi Hái + Lưỡi Hái Phục Hận blazing 360 crimson steel cleave shattering vanguard shields!
                _add(sfx, _scythe_reap_slash(1.7, 3850), st + 0.04, 0.64, pan=-0.16)
                _add(sfx, _whoosh(0.45, 3851, 1.0), st + 0.12, 0.58)
                for k, pn in enumerate((-0.26, 0.28)):
                    _add(sfx, _shield_clang(0.90, 349.23 + k * 48.0, 3852 + k), st + 0.20 + k * 0.14, 0.54, pan=pn)
                _add(sfx, _boom(1.8, 245.0, 22.0), st + 0.26, 0.58)
            elif preset == "ai_i2v_mina_hook":
                # Lưỡi Hái Tử Thần phantom crimson scythe hook yanking fleeing crossbowman & squad straight inward!
                _add(sfx, _whoosh(0.42, 3860, 1.0), st + 0.04, 0.62, pan=0.24)
                _add(sfx, _chain_sickle_whip(1.5, 3861), st + 0.10, 0.62, pan=0.12)
                _add(sfx, _scythe_reap_slash(1.5, 3862), st + 0.22, 0.58, pan=-0.18)
                _add(sfx, _shield_clang(0.85, 392.0, 3863), st + 0.32, 0.48, pan=-0.10)
                _add(sfx, _boom(1.8, 235.0, 24.0), st + 0.28, 0.56)
            elif preset == "ai_i2v_zip_hex":
                # Ác Hận violet-cyan curse orb snap -> chained arcane lightning jolting two Abyssal brutes!
                _add(sfx, _whoosh(0.40, 3950, 1.0), st + 0.04, 0.58, pan=-0.20)
                for k, pn in enumerate((-0.24, 0.26, 0.0)):
                    _add(sfx, _lightning_crack(0.75, 3951 + k), st + 0.16 + k * 0.14, 0.52, pan=pn)
                _add(sfx, _chrono_chime(1.1, 783.99), st + 0.28, 0.36, pan=0.14)
                _add(sfx, _boom(1.7, 230.0, 26.0), st + 0.24, 0.54)
            elif preset == "ai_i2v_zip_gobble":
                # Khí Thôn cyan pocket-dimension suction vortex + Béo Đô Đô elastic puff swallowing Mganga!
                _add(sfx, _zip_gobble_vortex(2.1, 3960), st + 0.04, 0.66)
                _add(sfx, _whoosh(0.55, 3961, 1.0), st + 0.16, 0.56, pan=0.18)
                _add(sfx, _voodoo_flask_shatter(0.85, 3962), st + 0.38, 0.38, pan=-0.16)
                _add(sfx, _boom(1.6, 210.0, 26.0), st + 0.46, 0.52)
            elif preset == "ai_i2v_grakk_quake":
                # Huyết Tế armor retaliation burst -> Càn Quét seismic stomp slamming vanguard knights backward!
                _add(sfx, _shield_clang(0.95, 293.66, 4050), st + 0.04, 0.54, pan=-0.16)
                _add(sfx, _boom(2.2, 275.0, 20.0), st + 0.18, 0.68)
                _add(sfx, _grakk_chain_hook(1.5, 4051), st + 0.24, 0.46, pan=0.14)
                _add(sfx, _plague_acid_burst(1.6, 4052), st + 0.28, 0.42)
            elif preset == "ai_i2v_grakk_hook":
                # Xích Ma Quái whistling rusted iron chain launch across trench -> chestplate snag + violent pull!
                _add(sfx, _whoosh(0.42, 4060, 1.0), st + 0.04, 0.62, pan=-0.22)
                _add(sfx, _grakk_chain_hook(1.9, 4061), st + 0.06, 0.70)
                _add(sfx, _shield_clang(1.0, 369.99, 4062), st + 0.38, 0.56, pan=0.22)
                _add(sfx, _boom(1.8, 235.0, 24.0), st + 0.42, 0.54)
            elif preset == "ai_i2v_telannas_eagle":
                # Sao Trời + Ưng Nhãn long-range elven bow volley piercing demon vanguard shields from treetops!
                _add(sfx, _starlight_bow_volley(1.8, 4150), st + 0.04, 0.62, pan=-0.15)
                for k, pn in enumerate((-0.24, 0.0, 0.26)):
                    _add(sfx, _arrow_snap(0.28, 1.10 + k * 0.08, 4151 + k), st + 0.20 + k * 0.14, 0.46, pan=pn)
                _add(sfx, _shield_clang(0.90, 392.0, 4155), st + 0.44, 0.50, pan=0.18)
                _add(sfx, _boom(1.6, 220.0, 28.0), st + 0.38, 0.50)
            elif preset == "ai_i2v_telannas_penetrate":
                # Ám Tiễn mastered abyssal-starlight 3-arrow piercing barrage locking down vanguard & dark mage!
                _add(sfx, _whoosh(0.48, 4160, 1.0), st + 0.04, 0.60, pan=-0.18)
                _add(sfx, _starlight_bow_volley(1.9, 4161), st + 0.08, 0.64)
                for k, pn in enumerate((-0.30, 0.0, 0.30)):
                    _add(sfx, _lightning_crack(0.68, 4162 + k), st + 0.22 + k * 0.13, 0.46, pan=pn)
                _add(sfx, _boom(1.8, 240.0, 24.0), st + 0.34, 0.54)
            elif preset == "ai_i2v_zill_windshift":
                # EP42 Zill s05: 3 Bão Tố storm marks chiming -> Phong Độn wind-blink teleport dash behind enemy!
                for k, pn in enumerate((-0.28, 0.0, 0.28)):
                    _add(sfx, _note(659.25 + k * 146.83, 0.24, 0.0), st + 0.10 + k * 0.14, 0.24, pan=pn)
                _add(sfx, _wind_blade_gale(1.7, 4250), st + 0.24, 0.62, pan=0.18)
                _add(sfx, _whoosh(0.42, 4251, 1.0), st + 0.46, 0.66, pan=-0.24)
                _add(sfx, _boom(1.6, 215.0, 26.0), st + 0.52, 0.50)
            elif preset == "ai_i2v_zill_elemental":
                # EP42 Zill s06: Elemental wind body dispersing through dark bolts -> twin crescent blades crossing!
                _add(sfx, _whoosh(0.55, 4260, 0.94), st + 0.06, 0.58, pan=-0.24)
                _add(sfx, _wind_blade_gale(1.8, 4261), st + 0.16, 0.60, pan=0.16)
                _add(sfx, _shield_clang(0.75, 587.33, 4262), st + 0.50, 0.44, pan=0.0)
                _add(sfx, _boom(1.5, 200.0, 28.0), st + 0.42, 0.48)
            elif preset == "ai_i2v_lumburr_shatter":
                # EP43 Lumburr s05: Đất Bằng Dậy Sóng granite fist slam erupting jagged magma boulders!
                _add(sfx, _seismic_stone_slam(1.9, 4350), st + 0.08, 0.68)
                _add(sfx, _shield_clang(0.85, 246.94, 4351), st + 0.38, 0.48, pan=0.22)
                _add(sfx, _boom(2.0, 240.0, 20.0), st + 0.18, 0.62)
            elif preset == "ai_i2v_lumburr_rampage":
                # EP43 Lumburr s06: Bất Khả Cản Phá unstoppable mountain charge smashing through dark hellfire!
                _add(sfx, _whoosh(0.52, 4360, 0.88), st + 0.04, 0.56, pan=-0.20)
                _add(sfx, _seismic_stone_slam(1.8, 4361), st + 0.16, 0.66)
                _add(sfx, _shield_clang(0.80, 329.63, 4362), st + 0.42, 0.50, pan=0.18)
                _add(sfx, _boom(1.9, 225.0, 22.0), st + 0.28, 0.58)
            elif preset == "ai_i2v_elandorr_butterfly":
                # EP44 Eland'orr s05: Phi Điệp butterfly release -> luminous teleport swap across moonlit clearing!
                _add(sfx, _spirit_lute_flutter(1.8, 4450), st + 0.06, 0.62, pan=-0.22)
                _add(sfx, _whoosh(0.42, 4451, 0.98), st + 0.32, 0.60, pan=0.24)
                _add(sfx, _chrono_chime(1.2, 783.99), st + 0.44, 0.38, pan=0.18)
                _add(sfx, _boom(1.4, 195.0, 30.0), st + 0.48, 0.42)
            elif preset == "ai_i2v_elandorr_dance":
                # EP44 Eland'orr s06: Điệp Vũ orbiting butterfly ring shattering dark mage orbs mid-air!
                _add(sfx, _spirit_lute_flutter(1.9, 4460), st + 0.04, 0.62)
                for k, pn in enumerate((-0.32, 0.0, 0.32)):
                    _add(sfx, _note(987.77 + k * 146.83, 0.24, 0.0), st + 0.20 + k * 0.16, 0.24, pan=pn)
                _add(sfx, _shield_clang(0.75, 587.33, 4461), st + 0.46, 0.42, pan=0.16)
                _add(sfx, _boom(1.5, 205.0, 28.0), st + 0.42, 0.46)
            elif preset == "ai_i2v_ybneth_rush":
                # EP45 Y'bneth s05: Cây Đổ 5-stack empowered redwood shield charge ramming melee raiders!
                _add(sfx, _verno_vine_whip(1.6, 4550), st + 0.04, 0.64)
                _add(sfx, _boom(1.9, 250.0, 22.0), st + 0.28, 0.62)
                _add(sfx, _shield_clang(0.85, 261.63, 4551), st + 0.42, 0.46, pan=0.22)
            elif preset == "ai_i2v_ybneth_clap":
                # EP45 Y'bneth s06: Thiên Nhiên Vỗ Về colossal twin-branch clap gathering & stunning raiders!
                _add(sfx, _whoosh(0.45, 4560, 0.96), st + 0.06, 0.58, pan=-0.28)
                _add(sfx, _whoosh(0.45, 4561, 0.96), st + 0.06, 0.58, pan=0.28)
                _add(sfx, _verno_vine_whip(1.7, 4562), st + 0.26, 0.66)
                _add(sfx, _boom(2.0, 270.0, 20.0), st + 0.28, 0.66)
            elif preset == "ai_i2v_baldum_toss":
                # EP46 Baldum s05: Vật Tổ Vỗ Tất galloping centaur charge & overhead Cosmic Totem toss!
                _add(sfx, _totem_hoof_stomp(1.6, 4650), st + 0.04, 0.64)
                _add(sfx, _whoosh(0.48, 4651, 0.98), st + 0.32, 0.62, pan=0.24)
                _add(sfx, _boom(1.9, 260.0, 22.0), st + 0.36, 0.64)
            elif preset == "ai_i2v_baldum_stomp":
                # EP46 Baldum s06: Địa Chấn rapid 6-hit seismic centaur hoof shockwaves shattering dark steel!
                _add(sfx, _totem_hoof_stomp(2.0, 4660), st + 0.04, 0.66)
                _add(sfx, _boom(2.0, 280.0, 20.0), st + 0.24, 0.66)
                _add(sfx, _shield_clang(0.85, 293.66, 4661), st + 0.44, 0.46, pan=-0.20)
            elif preset == "ai_i2v_krizzix_stealth":
                # EP47 Krizzix s05: Chiêu 1 Ngụy Trang Đơn Lẻ swift stealth phase & armor-shred shimmer!
                _add(sfx, _chameleon_vanish_shimmer(1.8, 4750), st + 0.04, 0.62, pan=-0.24)
                _add(sfx, _whoosh(0.42, 4751, 0.98), st + 0.26, 0.60, pan=0.26)
                _add(sfx, _shield_clang(0.70, 523.25, 4752), st + 0.48, 0.40, pan=0.18)
            elif preset == "ai_i2v_krizzix_pull":
                # EP47 Krizzix s06: Chiêu 2 Vạn Vật Hấp Dẫn gravity vortex collapse stun & squad shield pop!
                _add(sfx, _riser(0.55, 220.0, 960.0), st + 0.04, 0.46)
                _add(sfx, _chameleon_vanish_shimmer(1.6, 4760), st + 0.16, 0.60)
                _add(sfx, _boom(1.8, 250.0, 24.0), st + 0.42, 0.62)
                _add(sfx, _chrono_chime(1.1, 659.25), st + 0.48, 0.36)
            elif preset in ("ai_i2v_meteor_impact", "ai_i2v_blade_impact", "ai_i2v_silver_impact", "ai_i2v_holy_impact", "ai_i2v_sanctuary_impact", "ai_i2v_excalibur_impact", "ai_i2v_frost_impact", "ai_i2v_floral_impact", "ai_i2v_embertrail_impact", "ai_i2v_scatter_impact", "ai_i2v_dual_impact", "ai_i2v_spear_impact", "ai_i2v_abyss_impact", "ai_i2v_wraith_impact", "ai_i2v_soul_impact", "ai_i2v_cataclysm_impact", "ai_i2v_inferno_impact", "ai_i2v_purgatory_impact", "ai_i2v_prison_impact", "ai_i2v_thunderbird_impact", "ai_i2v_solar_impact", "ai_i2v_chrono_impact", "ai_i2v_archangel_impact", "ai_i2v_xeniel_descent", "ai_i2v_jinna_vortex", "ai_i2v_ignis_purify", "ai_i2v_gildur_kingdom", "ai_i2v_taara_rampage", "ai_i2v_ormarr_frenzy", "ai_i2v_preyta_plague", "ai_i2v_natalya_beam", "ai_i2v_omen_execute", "ai_i2v_zephys_skystrike", "ai_i2v_enzo_execute", "ai_i2v_raz_flurry", "ai_i2v_kriknak_dive", "ai_i2v_mganga_burst", "ai_i2v_mina_reap", "ai_i2v_zip_roll", "ai_i2v_grakk_devour", "ai_i2v_chaos_arrow_impact", "ai_i2v_zill_tornado_impact", "ai_i2v_lumburr_quake_impact", "ai_i2v_elandorr_cocoon_impact", "ai_i2v_ybneth_seeds_impact", "ai_i2v_baldum_prison_impact", "ai_i2v_krizzix_vanish_impact"):
                _add(sfx, _whoosh(1.2, 91, 0.95), max(0.0, st - 0.25), 0.65)
                if preset in ("ai_i2v_silver_impact", "ai_i2v_scatter_impact"):
                    for k in range(6):
                        _add(sfx, _boom(0.32, 340.0 + k * 25.0, 68.0), st + 0.16 + k * 0.085, 0.36, pan=-0.35 + k * 0.14)
                elif preset == "ai_i2v_dual_impact":
                    # Triple colossal sword-wave slashes + divine-abyssal chord
                    for k in range(3):
                        _add(sfx, _whoosh(0.55, 111 + k, 0.95), st + 0.12 + k * 0.24, 0.58, pan=-0.30 + k * 0.30)
                        _add(sfx, _boom(1.8, 260.0 - k * 22.0, 26.0), st + 0.22 + k * 0.24, 0.52, pan=-0.25 + k * 0.25)
                    _add(sfx, _pad([293.66, 440.0, 587.33, 880.0], 2.4, 0.08, 1.5, shimmer=0.20), st + 0.30, 0.34)
                elif preset == "ai_i2v_spear_impact":
                    # 6 converging high-speed holy spear whooshes + metallic chime pings panning inward -> shockwave
                    pans = [-0.45, 0.45, -0.28, 0.28, -0.12, 0.12]
                    for k, pn in enumerate(pans):
                        t_hit = st + 0.08 + k * 0.10
                        _add(sfx, _whoosh(0.38, 121 + k, 0.92), t_hit, 0.50, pan=pn)
                        _add(sfx, _note(1046.50 + (k % 3) * 180.0, 0.24, 0.0), t_hit + 0.05, 0.15, pan=pn)
                    _add(sfx, _boom(2.0, 250.0, 26.0), st + 0.38, 0.62)
                    _add(sfx, _pad([293.66, 440.0, 587.33, 880.0], 2.2, 0.08, 1.4, shimmer=0.22), st + 0.36, 0.34)
                elif preset == "ai_i2v_abyss_impact":
                    # 4 heavy galloping steed hoof-thuds + crimson halberd cleave -> colossal abyssal shockwave
                    for k, off in enumerate((0.06, 0.20, 0.34, 0.46)):
                        _add(sfx, _boom(0.28, 175.0, 42.0), st + off, 0.42, pan=-0.20 + k * 0.13)
                    _add(sfx, _whoosh(0.65, 131, 0.98), st + 0.20, 0.65)
                    _add(sfx, _boom(2.2, 230.0, 24.0), st + 0.38, 0.64)
                    _add(sfx, _pad([146.83, 220.0, 277.18, 440.0], 2.2, 0.08, 1.5, shimmer=0.18), st + 0.38, 0.34)
                elif preset == "ai_i2v_wraith_impact":
                    # 6 swirling eerie swarm whooshes + spectral shimmers -> stone-seal shatter & gothic wraith chord
                    for k in range(6):
                        pn = -0.45 + k * 0.18
                        t_sw = st + 0.06 + k * 0.09
                        _add(sfx, _whoosh(0.36, 141 + k, 0.90), t_sw, 0.48, pan=pn)
                        _add(sfx, _note(880.0 + (k % 3) * 165.0, 0.26, 5.5), t_sw + 0.04, 0.14, pan=pn)
                    _add(sfx, _boom(2.2, 220.0, 26.0), st + 0.36, 0.64)
                    _add(sfx, _pad([146.83, 174.61, 220.0, 293.66], 2.3, 0.08, 1.5, shimmer=0.22), st + 0.36, 0.34)
                elif preset == "ai_i2v_soul_impact":
                    # 6 cascading spectral soul-barrage whooshes + crystalline bell chimes -> shield shatter & choir pad
                    pans = [-0.45, 0.45, -0.30, 0.30, -0.15, 0.15]
                    for k, pn in enumerate(pans):
                        t_sw = st + 0.06 + k * 0.09
                        _add(sfx, _whoosh(0.38, 151 + k, 0.90), t_sw, 0.48, pan=pn)
                        _add(sfx, _note(987.77 + (k % 3) * 196.0, 0.28, 0.0), t_sw + 0.04, 0.15, pan=pn)
                    _add(sfx, _boom(2.2, 235.0, 26.0), st + 0.36, 0.64)
                    _add(sfx, _pad([196.0, 293.66, 392.0, 587.33], 2.3, 0.08, 1.5, shimmer=0.24), st + 0.36, 0.34)
                elif preset == "ai_i2v_cataclysm_impact":
                    # Radiant celestial beam charge + 5 descending golden Cataclysm pillars panning across stereo field -> majestic divine chord
                    pans = [-0.48, 0.48, -0.24, 0.24, 0.0]
                    for k, pn in enumerate(pans):
                        t_hit = st + 0.08 + k * 0.11
                        _add(sfx, _whoosh(0.42, 161 + k, 0.94), t_hit, 0.48, pan=pn)
                        _add(sfx, _note(1174.66 + (k % 3) * 176.0, 0.32, 0.0), t_hit + 0.03, 0.15, pan=pn)
                        _add(sfx, _boom(1.6, 260.0 - k * 15.0, 28.0), t_hit + 0.06, 0.42, pan=pn)
                    _add(sfx, _boom(2.4, 240.0, 24.0), st + 0.34, 0.66)
                    _add(sfx, _pad([293.66, 440.0, 587.33, 880.0, 1174.66], 2.5, 0.08, 1.6, shimmer=0.26), st + 0.32, 0.36)
                elif preset == "ai_i2v_inferno_impact":
                    # 5 cascading Inferno Bat dive-whooshes + blazing crimson-violet blasts panning across stereo field -> dark gothic chord
                    pans = [-0.46, 0.46, -0.24, 0.24, 0.0]
                    for k, pn in enumerate(pans):
                        t_hit = st + 0.07 + k * 0.11
                        _add(sfx, _whoosh(0.36, 171 + k, 0.96), t_hit, 0.50, pan=pn)
                        _add(sfx, _note(932.33 + (k % 3) * 155.0, 0.25, 6.0), t_hit + 0.03, 0.14, pan=pn)
                        _add(sfx, _boom(1.4, 250.0 - k * 14.0, 28.0), t_hit + 0.07, 0.44, pan=pn)
                    _add(sfx, _boom(2.3, 230.0, 24.0), st + 0.40, 0.65)
                    _add(sfx, _pad([155.56, 233.08, 311.13, 466.16], 2.4, 0.08, 1.5, shimmer=0.24), st + 0.38, 0.35)
                elif preset == "ai_i2v_purgatory_impact":
                    # Massive demon-wing dive whoosh -> cataclysmic Purgatory meteor slam + lava shockwave cracks + volcanic fire roar
                    _add(sfx, _whoosh(0.55, 181, 1.0), st + 0.04, 0.72)
                    _add(sfx, _boom(2.6, 220.0, 22.0), st + 0.26, 0.72)
                    pans = [-0.48, 0.48, -0.26, 0.26, 0.0]
                    for k, pn in enumerate(pans):
                        t_cr = st + 0.30 + k * 0.08
                        _add(sfx, _boom(1.3, 195.0 - k * 12.0, 26.0), t_cr, 0.42, pan=pn)
                    _add(sfx, _fire(2.4), st + 0.28, 0.38)
                    _add(sfx, _pad([110.0, 164.81, 220.0, 261.63, 329.63], 2.5, 0.08, 1.6, shimmer=0.20), st + 0.32, 0.38)
                elif preset == "ai_i2v_prison_impact":
                    # High-voltage Magic Prison geometric snap + 4 symmetric electric suppression chain locks -> abyssal bridge collapse shockwave
                    pans = [-0.46, 0.46, -0.22, 0.22]
                    for k, pn in enumerate(pans):
                        t_lk = st + 0.06 + k * 0.085
                        _add(sfx, _whoosh(0.32, 191 + k, 0.96), t_lk, 0.52, pan=pn)
                        _add(sfx, _note(1108.73 + (k % 2) * 210.0, 0.28, 8.5), t_lk + 0.02, 0.16, pan=pn)
                    _add(sfx, _boom(2.4, 240.0, 24.0), st + 0.32, 0.68)
                    _add(sfx, _boom(1.6, 180.0, 28.0), st + 0.58, 0.44, pan=-0.25)
                    _add(sfx, _boom(1.5, 175.0, 28.0), st + 0.72, 0.42, pan=0.25)
                    _add(sfx, _pad([138.59, 207.65, 277.18, 329.63, 415.30], 2.5, 0.08, 1.5, shimmer=0.26), st + 0.30, 0.36)
                elif preset == "ai_i2v_thunderbird_impact":
                    # Cataclysmic supersonic Thunderbird dive -> sky-splitting double thunderclap + 5 violent electric chain strikes
                    _add(sfx, _whoosh(0.45, 201, 1.0), st + 0.02, 0.78)
                    _add(sfx, _lightning_crack(1.1, 202), st + 0.08, 0.68)
                    _add(sfx, _boom(2.6, 310.0, 22.0), st + 0.24, 0.80)
                    _add(sfx, _lightning_crack(1.3, 203), st + 0.28, 0.72)
                    pans = [-0.48, 0.48, -0.26, 0.26, 0.0]
                    for k, pn in enumerate(pans):
                        t_st = st + 0.48 + k * 0.14
                        _add(sfx, _lightning_crack(0.55, 205 + k), t_st, 0.52, pan=pn)
                        _add(sfx, _boom(1.2, 235.0 - k * 14.0, 28.0), t_st + 0.04, 0.44, pan=pn)
                    _add(sfx, _boom(1.8, 220.0, 24.0), st + 1.75, 0.58)
                    _add(sfx, _lightning_crack(0.95, 212), st + 1.78, 0.56)
                    _add(sfx, _pad([220.0, 329.63, 440.0, 659.25, 880.0], 2.6, 0.08, 1.6, shimmer=0.30), st + 0.28, 0.38)
                elif preset == "ai_i2v_solar_impact":
                    # Thunderous bow release -> supersonic flaming Solar Arrow dive -> double solar-nova detonation + radiant golden chord
                    _add(sfx, _arrow_snap(0.48, 0.78, 2171), st + 0.02, 0.74)
                    _add(sfx, _whoosh(0.55, 2172, 1.0), st + 0.05, 0.76)
                    _add(sfx, _boom(2.6, 300.0, 22.0), st + 0.24, 0.80)
                    _add(sfx, _fire(2.2), st + 0.26, 0.42)
                    for k, pn in enumerate((-0.44, 0.44, -0.22, 0.22, 0.0)):
                        _add(sfx, _note(1174.66 + (k % 3) * 196.0, 0.30, 4.0), st + 0.32 + k * 0.11, 0.14, pan=pn)
                    _add(sfx, _boom(1.8, 225.0, 24.0), st + 1.75, 0.56)
                    _add(sfx, _pad([293.66, 440.0, 587.33, 880.0, 1174.66], 2.7, 0.08, 1.6, shimmer=0.30), st + 0.28, 0.40)
                elif preset == "ai_i2v_chrono_impact":
                    # Colossal celestial clock-bell strike -> silencing gravity snap -> double chronomancy vortex detonation + heavenly harmonic shimmer
                    _add(sfx, _chrono_chime(2.2, 392.0), st + 0.03, 0.68)
                    _add(sfx, _whoosh(0.55, 2271, 1.0), st + 0.06, 0.72)
                    _add(sfx, _boom(2.6, 285.0, 22.0), st + 0.24, 0.78)
                    for k, (pn, hz) in enumerate(((-0.45, 783.99), (0.45, 987.77), (-0.22, 1046.50), (0.22, 1318.51))):
                        _add(sfx, _chrono_chime(1.0, hz), st + 0.34 + k * 0.14, 0.38, pan=pn)
                    _add(sfx, _boom(1.8, 220.0, 24.0), st + 1.75, 0.56)
                    _add(sfx, _pad([261.63, 392.0, 523.25, 783.99, 1046.50], 2.7, 0.08, 1.6, shimmer=0.30), st + 0.28, 0.38)
                elif preset == "ai_i2v_archangel_impact":
                    # 1v5 Đại Phán Xét chaining wing-dashes + 4 cascading Trời Phạt true-damage holy blasts + angelic choir chord
                    _add(sfx, _chrono_chime(2.2, 440.0), st + 0.02, 0.56)
                    for k, (pn, hz) in enumerate(((-0.46, 880.0), (0.46, 1108.73), (-0.26, 1318.51), (0.26, 1479.98))):
                        t_d = st + 0.08 + k * 0.22
                        _add(sfx, _whoosh(0.38, 2370 + k, 1.0), t_d, 0.52, pan=pn)
                        _add(sfx, _chrono_chime(1.0, hz), t_d + 0.06, 0.36, pan=pn)
                        _add(sfx, _boom(1.3, 275.0 - k * 14.0, 26.0), t_d + 0.10, 0.44, pan=pn)
                    _add(sfx, _boom(2.6, 300.0, 22.0), st + 0.24, 0.64)
                    _add(sfx, _boom(1.9, 230.0, 24.0), st + 1.78, 0.50)
                    _add(sfx, _pad([293.66, 440.0, 587.33, 880.0, 1174.66], 2.8, 0.08, 1.6, shimmer=0.30), st + 0.26, 0.36)
                elif preset == "ai_i2v_xeniel_descent":
                    # Angelic Splendor sky-splitting descent pillar -> monumental cathedral brass + ground-shattering hammer slam + healing halo choir
                    _add(sfx, _whoosh(0.42, 2470, 1.0), st + 0.02, 0.78)
                    _add(sfx, _celestial_horn(2.5, 146.83), st + 0.06, 0.56, pan=-0.20)
                    _add(sfx, _celestial_horn(2.5, 220.0), st + 0.12, 0.52, pan=0.20)
                    _add(sfx, _boom(2.8, 320.0, 20.0), st + 0.22, 0.82)
                    _add(sfx, _shield_clang(1.6, 392.0, 2471), st + 0.24, 0.64)
                    for k, (pn, hz) in enumerate(((-0.45, 587.33), (0.45, 783.99), (-0.22, 880.0), (0.22, 1174.66))):
                        _add(sfx, _chrono_chime(1.3, hz), st + 0.36 + k * 0.16, 0.36, pan=pn)
                    _add(sfx, _boom(2.0, 235.0, 22.0), st + 1.76, 0.58)
                    _add(sfx, _pad([146.83, 293.66, 440.0, 587.33, 880.0, 1174.66], 2.9, 0.08, 1.6, shimmer=0.30), st + 0.26, 0.40)
                elif preset == "ai_i2v_jinna_vortex":
                    # Kết Giới Xá Lợi thunderous monastery temple bell + 10-wave orbiting relic shockwave barrage + deflected blade clang
                    _add(sfx, _temple_bell(3.0, 130.81), st + 0.02, 0.48)
                    _add(sfx, _shield_clang(1.2, 440.0, 2570), st + 0.14, 0.40, pan=-0.24)
                    _add(sfx, _boom(2.6, 300.0, 20.0), st + 0.24, 0.54)
                    for k in range(10):
                        pn = -0.46 + (k % 5) * 0.23
                        t_w = st + 0.26 + k * 0.22
                        hz = 523.25 + (k % 4) * 130.0
                        _add(sfx, _whoosh(0.28, 2571 + k, 0.92), t_w, 0.32, pan=pn)
                        _add(sfx, _chrono_chime(0.60, hz), t_w + 0.03, 0.22, pan=pn)
                        if k % 2 == 0:
                            _add(sfx, _boom(0.85, 240.0 - k * 8.0, 26.0), t_w + 0.05, 0.28, pan=pn)
                    _add(sfx, _boom(2.0, 230.0, 22.0), st + 1.78, 0.44)
                    _add(sfx, _pad([130.81, 196.0, 261.63, 392.0, 523.25, 783.99], 2.9, 0.08, 1.6, shimmer=0.26), st + 0.24, 0.32)
                elif preset == "ai_i2v_ignis_purify":
                    # Season 2B Finale Hỏa Trận White Holy Flame pillar detonation + purifying fire roar + triumphant cathedral chord
                    _add(sfx, _white_flame_roar(2.8, 2670), st + 0.02, 0.54)
                    _add(sfx, _celestial_horn(2.6, 146.83), st + 0.08, 0.44, pan=-0.20)
                    _add(sfx, _celestial_horn(2.6, 220.0), st + 0.14, 0.40, pan=0.20)
                    _add(sfx, _boom(2.6, 290.0, 22.0), st + 0.24, 0.54)
                    for k, (pn, hz) in enumerate(((-0.42, 659.25), (0.42, 880.0), (-0.20, 1046.50), (0.20, 1318.51))):
                        _add(sfx, _chrono_chime(1.2, hz), st + 0.36 + k * 0.18, 0.28, pan=pn)
                    _add(sfx, _boom(1.9, 225.0, 24.0), st + 1.78, 0.42)
                    _add(sfx, _pad([146.83, 293.66, 440.0, 587.33, 880.0, 1174.66], 2.9, 0.08, 1.6, shimmer=0.28), st + 0.26, 0.34)
                elif preset == "ai_i2v_gildur_kingdom":
                    # Vương Quốc Vàng 6 rhythmic 0.48s cascading golden stun shockwaves + heavy imperial gong + shattering dark armor
                    _add(sfx, _golden_gong(3.0, 164.81, 2770), st + 0.02, 0.52)
                    _add(sfx, _celestial_horn(2.6, 130.81), st + 0.08, 0.42, pan=-0.22)
                    _add(sfx, _boom(2.6, 300.0, 20.0), st + 0.22, 0.56)
                    for k in range(6):
                        pn = -0.44 + (k % 3) * 0.44
                        t_p = st + 0.26 + k * 0.46
                        if t_p < en - 0.12:
                            _add(sfx, _shield_clang(0.75, 392.0 + (k % 3) * 75.0, 2771 + k), t_p, 0.34, pan=pn)
                            _add(sfx, _chrono_chime(0.85, 659.25 + (k % 3) * 140.0), t_p + 0.02, 0.24, pan=-pn)
                            _add(sfx, _boom(1.0, 250.0 - k * 10.0, 24.0), t_p + 0.04, 0.36, pan=pn)
                    _add(sfx, _pad([130.81, 196.0, 261.63, 392.0, 523.25, 783.99], 2.9, 0.08, 1.6, shimmer=0.28), st + 0.24, 0.34)
                elif preset == "ai_i2v_taara_rampage":
                    # Thân Thể Thép unstoppable molten juggernaut: splintering golden spears + cataclysmic black-steel hammer smash shattering golden outpost gates!
                    _add(sfx, _molten_steel_roar(2.8, 2870), st + 0.02, 0.56)
                    _add(sfx, _shield_clang(0.95, 440.0, 2871), st + 0.08, 0.46, pan=-0.32)
                    _add(sfx, _shield_clang(0.95, 523.25, 2872), st + 0.14, 0.46, pan=0.32)
                    _add(sfx, _forge_hammer_slam(2.6, 98.0, 2873), st + 0.22, 0.78)
                    _add(sfx, _boom(2.8, 320.0, 20.0), st + 0.24, 0.76)
                    for k, pn in enumerate((-0.46, 0.46, -0.24, 0.24)):
                        t_g = st + 0.36 + k * 0.14
                        _add(sfx, _shield_clang(0.90, 293.66 + k * 48.0, 2874 + k), t_g, 0.36, pan=pn)
                        _add(sfx, _boom(1.2, 230.0 - k * 15.0, 24.0), t_g + 0.04, 0.38, pan=pn)
                    _add(sfx, _forge_hammer_slam(1.8, 110.0, 2879), st + 1.76, 0.52)
                    _add(sfx, _fire(2.4), st + 0.28, 0.36)
                    _add(sfx, _pad([110.0, 164.81, 220.0, 261.63, 329.63, 440.0], 2.9, 0.08, 1.6, shimmer=0.24), st + 0.24, 0.38)
                elif preset == "ai_i2v_ormarr_frenzy":
                    # Hiên Ngang 360° dual-weapon Viking cyclone: 6 rapid hammer-sword sweeping arcs + Man Lực stun strikes + triumphant Nordic warhorn!
                    _add(sfx, _viking_warhorn(2.8, 98.0, 2970), st + 0.02, 0.50, pan=-0.18)
                    _add(sfx, _nordic_stun_slam(2.4, 110.0, 2971), st + 0.18, 0.74)
                    _add(sfx, _boom(2.8, 305.0, 20.0), st + 0.22, 0.72)
                    for k in range(6):
                        pn = -0.45 if k % 2 == 0 else 0.45
                        t_sw = st + 0.14 + k * 0.42
                        if t_sw < en - 0.15:
                            _add(sfx, _whoosh(0.32, 2972 + k, 0.98), t_sw, 0.48, pan=pn)
                            _add(sfx, _shield_clang(0.75, 329.63 + (k % 3) * 65.0, 2978 + k), t_sw + 0.06, 0.42, pan=-pn)
                            if k % 2 == 0:
                                _add(sfx, _lightning_crack(0.45, 2985 + k), t_sw + 0.08, 0.34, pan=pn)
                    _add(sfx, _nordic_stun_slam(1.8, 130.81, 2992), st + 1.78, 0.54)
                    _add(sfx, _pad([98.0, 146.83, 196.0, 293.66, 392.0, 587.33], 2.9, 0.08, 1.6, shimmer=0.26), st + 0.24, 0.36)
                elif preset == "ai_i2v_preyta_plague":
                    # Siêu Khuẩn aerial plague plasma barrage: wyvern scream + 6 rapid explosive emerald bolts + shattering Veda holy barriers!
                    _add(sfx, _wyvern_roar(2.8, 3070), st + 0.02, 0.54)
                    _add(sfx, _plague_acid_burst(2.6, 3071), st + 0.16, 0.66)
                    _add(sfx, _boom(2.6, 285.0, 20.0), st + 0.20, 0.68)
                    for k in range(6):
                        pn = -0.46 + (k % 3) * 0.46
                        t_b = st + 0.22 + k * 0.44
                        if t_b < en - 0.15:
                            _add(sfx, _whoosh(0.30, 3072 + k, 0.96), t_b, 0.44, pan=pn)
                            _add(sfx, _plague_acid_burst(0.95, 3080 + k), t_b + 0.05, 0.42, pan=-pn)
                            _add(sfx, _boom(1.0, 240.0 - k * 10.0, 24.0), t_b + 0.06, 0.36, pan=pn)
                    _add(sfx, _temple_bell(2.6, 116.54), st + 0.24, 0.32)
                    _add(sfx, _pad([116.54, 174.61, 207.65, 293.66, 349.23, 466.16], 2.9, 0.08, 1.6, shimmer=0.24), st + 0.24, 0.36)
                elif preset == "ai_i2v_natalya_beam":
                    # Tia Sáng Tử Vong colossal roaring emerald death laser sweeping stone pillars & blasting Veda prison guards!
                    _add(sfx, _nether_beast_hiss(2.2, 3170), st + 0.02, 0.54)
                    _add(sfx, _death_laser_beam(min(3.5, dur - 0.15), 3171), st + 0.06, 0.72)
                    _add(sfx, _boom(2.8, 295.0, 18.0), st + 0.18, 0.70)
                    for k in range(4):
                        pn = -0.38 + k * 0.25
                        t_b = st + 0.32 + k * 0.65
                        if t_b < en - 0.15:
                            _add(sfx, _lightning_crack(0.75, 3175 + k), t_b, 0.48, pan=pn)
                            _add(sfx, _shield_clang(0.85, 311.13 + k * 35.0, 3180 + k), t_b + 0.06, 0.40, pan=-pn)
                    _add(sfx, _pad([123.47, 185.0, 246.94, 311.13, 369.99, 493.88], 2.9, 0.08, 1.6, shimmer=0.28), st + 0.20, 0.36)
                elif preset == "ai_i2v_omen_execute":
                    # Sát Vực blazing twin scythe-blade flurry + shattering iron shields + crimson chains rattle!
                    _add(sfx, _demon_chain_lash(1.8, 3270), st + 0.02, 0.56)
                    _add(sfx, _abyssal_blade_flurry(min(3.4, dur - 0.15), 3271), st + 0.08, 0.72)
                    _add(sfx, _boom(2.8, 290.0, 18.0), st + 0.18, 0.70)
                    for k in range(6):
                        pn = -0.45 + (k % 3) * 0.45
                        t_b = st + 0.20 + k * 0.46
                        if t_b < en - 0.15:
                            _add(sfx, _whoosh(0.28, 3272 + k, 1.0), t_b, 0.48, pan=pn)
                            _add(sfx, _shield_clang(0.70, 329.63 + k * 42.0, 3280 + k), t_b + 0.04, 0.44, pan=-pn)
                    _add(sfx, _pad([92.50, 138.59, 185.0, 220.0, 277.18, 369.99], 2.9, 0.08, 1.6, shimmer=0.24), st + 0.22, 0.36)
                elif preset == "ai_i2v_zephys_skystrike":
                    # Không Kích meteoric sky dive + Doomspear thunder crater detonation + launching golden knights!
                    _add(sfx, _whoosh(0.55, 3370, 1.0), st + 0.02, 0.42)
                    _add(sfx, _skystrike_thunder_slam(min(3.4, dur - 0.15), 3371), st + 0.14, 0.50)
                    _add(sfx, _boom(2.8, 295.0, 18.0), st + 0.16, 0.44)
                    for k in range(4):
                        pn = -0.38 + k * 0.25
                        t_b = st + 0.28 + k * 0.58
                        if t_b < en - 0.15:
                            _add(sfx, _lightning_crack(0.85, 3375 + k), t_b, 0.34, pan=pn)
                            _add(sfx, _shield_clang(0.80, 349.23 + k * 38.0, 3380 + k), t_b + 0.05, 0.30, pan=-pn)
                    _add(sfx, _pad([110.0, 164.81, 220.0, 246.94, 329.63, 440.0], 2.9, 0.08, 1.6, shimmer=0.26), st + 0.22, 0.28)
                elif preset == "ai_i2v_enzo_execute":
                    # Hành Quyết phantom zip along chain -> twin golden-crimson crescent sickle cleave -> obsidian armor shatter!
                    _add(sfx, _chain_sickle_whip(1.5, 3470), st + 0.02, 0.48)
                    _add(sfx, _whoosh(0.45, 3471, 1.0), st + 0.08, 0.48)
                    _add(sfx, _execution_slash_burst(min(3.4, dur - 0.15), 3472), st + 0.14, 0.54)
                    _add(sfx, _boom(2.7, 290.0, 18.0), st + 0.18, 0.46)
                    for k, (pn, hz) in enumerate(((-0.42, 587.33), (0.42, 783.99), (-0.22, 880.0), (0.22, 1174.66))):
                        t_b = st + 0.26 + k * 0.52
                        if t_b < en - 0.15:
                            _add(sfx, _shield_clang(0.75, 392.0 + k * 42.0, 3475 + k), t_b, 0.34, pan=pn)
                            _add(sfx, _chrono_chime(1.1, hz), t_b + 0.04, 0.28, pan=-pn)
                    _add(sfx, _pad([146.83, 220.0, 293.66, 349.23, 440.0, 587.33], 2.9, 0.08, 1.6, shimmer=0.28), st + 0.22, 0.30)
                elif preset == "ai_i2v_raz_flurry":
                    # Season 2C Finale Tả Xung Hữu Đột blazing twin-fist charge -> inferno blast + triumphant Norman brass chord!
                    _add(sfx, _whoosh(0.48, 3570, 1.0), st + 0.02, 0.50)
                    _add(sfx, _inferno_flurry_impact(min(3.4, dur - 0.15), 3571), st + 0.12, 0.56)
                    _add(sfx, _fire(min(3.2, dur - 0.2)), st + 0.16, 0.36)
                    _add(sfx, _boom(2.8, 300.0, 18.0), st + 0.18, 0.48)
                    for k, pn in enumerate((-0.44, 0.44, -0.22, 0.22)):
                        t_b = st + 0.26 + k * 0.52
                        if t_b < en - 0.15:
                            _add(sfx, _shield_clang(0.75, 329.63 + k * 45.0, 3575 + k), t_b, 0.34, pan=pn)
                    _add(sfx, _celestial_horn(2.6, 130.81), st + 0.20, 0.38, pan=-0.16)
                    _add(sfx, _celestial_horn(2.6, 196.0), st + 0.26, 0.34, pan=0.16)
                    _add(sfx, _pad([130.81, 196.0, 261.63, 329.63, 392.0, 523.25], 2.9, 0.08, 1.6, shimmer=0.28), st + 0.22, 0.32)
                elif preset == "ai_i2v_kriknak_dive":
                    # Hiểm Họa Không Trung meteoric beetle dive slam -> tectonic crypt crater + emerald-violet venom explosion!
                    _add(sfx, _insect_wing_swarm(0.65, 3670), st + 0.02, 0.52)
                    _add(sfx, _whoosh(0.45, 3671, 1.0), st + 0.06, 0.54)
                    _add(sfx, _drone_dive_impact(min(3.4, dur - 0.15), 3672), st + 0.12, 0.60)
                    _add(sfx, _plague_acid_burst(min(2.6, dur - 0.2), 3673), st + 0.18, 0.40)
                    _add(sfx, _boom(2.8, 310.0, 18.0), st + 0.16, 0.50)
                    for k, pn in enumerate((-0.44, 0.44, -0.24, 0.24)):
                        t_b = st + 0.24 + k * 0.50
                        if t_b < en - 0.15:
                            _add(sfx, _shield_clang(0.75, 293.66 + k * 42.0, 3675 + k), t_b, 0.34, pan=pn)
                    _add(sfx, _pad([73.42, 110.0, 146.83, 185.0, 220.0, 293.66], 2.9, 0.08, 1.6, shimmer=0.26), st + 0.22, 0.30)
                elif preset == "ai_i2v_mganga_burst":
                    # Độc Dược finger-snap -> colossal 5-stack emerald-violet voodoo detonation across Dead Jungle!
                    _add(sfx, _voodoo_flask_shatter(0.85, 3770), st + 0.02, 0.56)
                    _add(sfx, _whoosh(0.42, 3771, 1.0), st + 0.08, 0.52)
                    _add(sfx, _voodoo_detonation_blast(min(3.4, dur - 0.15), 3772), st + 0.14, 0.62)
                    _add(sfx, _plague_acid_burst(min(2.6, dur - 0.2), 3773), st + 0.20, 0.44)
                    _add(sfx, _boom(2.8, 305.0, 18.0), st + 0.18, 0.52)
                    for k, pn in enumerate((-0.42, 0.42, 0.0)):
                        t_b = st + 0.28 + k * 0.55
                        if t_b < en - 0.15:
                            _add(sfx, _lightning_crack(0.85, 3775 + k), t_b, 0.38, pan=pn)
                    _add(sfx, _pad([77.78, 110.0, 155.56, 185.0, 233.08, 311.13], 2.9, 0.08, 1.6, shimmer=0.26), st + 0.24, 0.30)
                elif preset == "ai_i2v_mina_reap":
                    # Ma Lực Bóng Tối + 10-stack Lưỡi Hái Phục Hận cataclysmic golden-crimson scythe vortex cleave!
                    _add(sfx, _scythe_reap_slash(1.2, 3870), st + 0.02, 0.60)
                    _add(sfx, _whoosh(0.45, 3871, 1.0), st + 0.08, 0.56)
                    _add(sfx, _dark_dominion_taunt(min(3.4, dur - 0.15), 3872), st + 0.14, 0.62)
                    _add(sfx, _boom(2.8, 315.0, 18.0), st + 0.16, 0.54)
                    for k, pn in enumerate((-0.42, 0.42, 0.0)):
                        t_b = st + 0.24 + k * 0.52
                        if t_b < en - 0.15:
                            _add(sfx, _shield_clang(0.80, 311.13 + k * 45.0, 3875 + k), t_b, 0.38, pan=pn)
                    _add(sfx, _pad([73.42, 110.0, 146.83, 174.61, 220.0, 293.66], 2.9, 0.08, 1.6, shimmer=0.26), st + 0.22, 0.30)
                elif preset == "ai_i2v_zip_roll":
                    # Lăn Long Lóc supersonic golden-cyan orb cannonball -> obsidian wall-bounce crash + airborne brutes!
                    _add(sfx, _whoosh(0.45, 3970, 1.0), st + 0.02, 0.62)
                    _add(sfx, _zip_roll_bounce_boom(min(3.4, dur - 0.12), 3971), st + 0.06, 0.66)
                    _add(sfx, _boom(2.6, 305.0, 18.0), st + 0.20, 0.54)
                    for k, pn in enumerate((-0.44, 0.44, 0.0)):
                        t_b = st + 0.26 + k * 0.55
                        if t_b < en - 0.15:
                            _add(sfx, _lightning_crack(0.75, 3975 + k), t_b, 0.38, pan=pn)
                    _add(sfx, _pad([98.0, 146.83, 196.0, 246.94, 293.66, 392.0], 2.9, 0.08, 1.6, shimmer=0.28), st + 0.22, 0.30)
                elif preset == "ai_i2v_grakk_devour":
                    # Season 2D Finale Nuốt Chửng abyssal soul-vacuum tornado swallowing entire raid squad!
                    _add(sfx, _grakk_chain_hook(1.1, 4070), st + 0.02, 0.56)
                    _add(sfx, _grakk_devour_vortex(min(3.5, dur - 0.10), 4071), st + 0.08, 0.68)
                    _add(sfx, _boom(2.8, 310.0, 18.0), st + 0.16, 0.56)
                    for k, pn in enumerate((-0.44, 0.44, 0.0)):
                        t_b = st + 0.32 + k * 0.58
                        if t_b < en - 0.15:
                            _add(sfx, _shield_clang(0.80, 261.63 + k * 42.0, 4075 + k), t_b, 0.38, pan=pn)
                    _add(sfx, _pad([61.74, 92.50, 123.47, 155.56, 185.0, 246.94], 2.9, 0.08, 1.6, shimmer=0.28), st + 0.22, 0.34)
                elif preset == "ai_i2v_chaos_arrow_impact":
                    # Hỗn Mang Tiễn piercing starlight-chaos shockwave obliterating Maloch's vanguard!
                    _add(sfx, _starlight_bow_volley(1.0, 4170), st + 0.02, 0.62)
                    _add(sfx, _chaos_arrow_detonation(min(3.0, dur - 0.08), 4171), st + 0.06, 0.72)
                    _add(sfx, _boom(2.6, 290.0, 20.0), st + 0.18, 0.58)
                    for k, pn in enumerate((-0.40, 0.40, 0.0)):
                        t_b = st + 0.26 + k * 0.46
                        if t_b < en - 0.15:
                            _add(sfx, _shield_clang(0.78, 329.63 + k * 55.0, 4175 + k), t_b, 0.38, pan=pn)
                    _add(sfx, _pad([146.83, 220.0, 293.66, 440.0, 587.33], 2.6, 0.08, 1.5, shimmer=0.30), st + 0.20, 0.32)
                elif preset == "ai_i2v_zill_tornado_impact":
                    # EP42 Zill s07b: Untargetable Phong Ba cyclone shredding winged demons & dark mage in rapid slashes!
                    _add(sfx, _wind_blade_gale(1.0, 4270), st + 0.02, 0.64)
                    _add(sfx, _tempest_hurricane_slash(min(3.0, dur - 0.08), 4271), st + 0.06, 0.74)
                    _add(sfx, _boom(2.5, 275.0, 22.0), st + 0.18, 0.56)
                    for k, pn in enumerate((-0.45, 0.45, -0.25, 0.25, 0.0)):
                        t_b = st + 0.18 + k * 0.44
                        if t_b < en - 0.15:
                            _add(sfx, _shield_clang(0.62, 392.0 + k * 48.0, 4275 + k), t_b, 0.36, pan=pn)
                    _add(sfx, _pad([130.81, 196.0, 261.63, 392.0, 587.33], 2.6, 0.08, 1.5, shimmer=0.30), st + 0.20, 0.32)
                elif preset == "ai_i2v_lumburr_quake_impact":
                    # EP43 Lumburr s07b: Long Trời Lở Đất massive tectonic magma fissure tearing canyon floor!
                    _add(sfx, _seismic_stone_slam(1.1, 4370), st + 0.02, 0.68)
                    _add(sfx, _earth_splitter_quake(min(3.0, dur - 0.08), 4371), st + 0.06, 0.76)
                    _add(sfx, _boom(2.8, 305.0, 18.0), st + 0.16, 0.62)
                    for k, pn in enumerate((-0.42, 0.42, 0.0)):
                        t_b = st + 0.26 + k * 0.48
                        if t_b < en - 0.15:
                            _add(sfx, _shield_clang(0.76, 220.0 + k * 44.0, 4375 + k), t_b, 0.40, pan=pn)
                    _add(sfx, _pad([73.42, 110.0, 146.83, 220.0, 293.66], 2.6, 0.08, 1.5, shimmer=0.26), st + 0.20, 0.34)
                elif preset == "ai_i2v_elandorr_cocoon_impact":
                    # EP44 Eland'orr s07b: Phá Kén crystalline butterfly swarm shockwave sweeping back shadow raiders!
                    _add(sfx, _spirit_lute_flutter(1.1, 4470), st + 0.02, 0.64)
                    _add(sfx, _cocoon_break_swarm(min(3.0, dur - 0.08), 4471), st + 0.06, 0.74)
                    _add(sfx, _boom(2.4, 240.0, 24.0), st + 0.18, 0.54)
                    for k, pn in enumerate((-0.40, 0.40, 0.0)):
                        t_b = st + 0.24 + k * 0.45
                        if t_b < en - 0.15:
                            _add(sfx, _chrono_chime(0.85, 659.25 + k * 130.81), t_b, 0.34, pan=pn)
                    _add(sfx, _pad([130.81, 196.0, 261.63, 392.0, 523.25], 2.6, 0.08, 1.5, shimmer=0.32), st + 0.20, 0.34)
                elif preset == "ai_i2v_ybneth_seeds_impact":
                    # EP45 Y'bneth s07b: Hạt Giống Sinh Mệnh 20-seed meteor barrage shattering flame raiders across Verno!
                    _add(sfx, _verno_vine_whip(1.0, 4570), st + 0.02, 0.62)
                    _add(sfx, _seed_realm_barrage(min(3.0, dur - 0.08), 4571), st + 0.05, 0.76)
                    _add(sfx, _boom(2.6, 285.0, 20.0), st + 0.18, 0.60)
                    for k, pn in enumerate((-0.42, 0.42, 0.0)):
                        t_b = st + 0.28 + k * 0.48
                        if t_b < en - 0.15:
                            _add(sfx, _shield_clang(0.70, 261.63 + k * 55.0, 4575 + k), t_b, 0.38, pan=pn)
                    _add(sfx, _pad([98.0, 146.83, 196.0, 293.66, 392.0], 2.6, 0.08, 1.5, shimmer=0.28), st + 0.20, 0.34)
                elif preset == "ai_i2v_baldum_prison_impact":
                    # EP46 Baldum s07b: Địa Giam subterranean earth prison collapse & Andura time-shatter eruption!
                    _add(sfx, _totem_hoof_stomp(1.0, 4670), st + 0.02, 0.64)
                    _add(sfx, _wild_prison_collapse(min(3.0, dur - 0.08), 4671), st + 0.05, 0.78)
                    _add(sfx, _boom(2.8, 305.0, 18.0), st + 0.22, 0.62)
                    for k, pn in enumerate((-0.40, 0.40, 0.0)):
                        t_b = st + 0.30 + k * 0.50
                        if t_b < en - 0.15:
                            _add(sfx, _chrono_chime(0.80, 523.25 + k * 110.0), t_b, 0.34, pan=pn)
                    _add(sfx, _pad([82.41, 123.47, 164.81, 246.94, 329.63], 2.6, 0.08, 1.5, shimmer=0.30), st + 0.20, 0.34)
                elif preset == "ai_i2v_krizzix_vanish_impact":
                    # EP47 Krizzix s07b: Màn Khói Ẩn Thân emerald-cyan stealth veil burst & phantom squad slip-out!
                    _add(sfx, _chameleon_vanish_shimmer(1.1, 4770), st + 0.02, 0.64)
                    _add(sfx, _gravity_pull_smoke_burst(min(3.0, dur - 0.08), 4771), st + 0.05, 0.76)
                    _add(sfx, _boom(2.2, 225.0, 26.0), st + 0.18, 0.52)
                    for k, pn in enumerate((-0.38, 0.38, 0.0)):
                        t_b = st + 0.28 + k * 0.46
                        if t_b < en - 0.15:
                            _add(sfx, _whoosh(0.45, 4775 + k, 0.96), t_b, 0.50, pan=pn)
                    _add(sfx, _pad([146.83, 220.0, 293.66, 440.0, 587.33], 2.6, 0.08, 1.5, shimmer=0.30), st + 0.20, 0.34)
                elif preset == "ai_i2v_floral_impact":
                    for k in range(5):
                        _add(sfx, _note(987.77 + k * 140.0, 0.28, 0.0), st + 0.14 + k * 0.10, 0.16, pan=-0.40 + k * 0.20)
                    _add(sfx, _boom(2.2, 220.0, 30.0), st + 0.28, 0.56)
                    _add(sfx, _pad([329.63, 493.88, 659.25, 987.77], 2.0, 0.08, 1.3, shimmer=0.18), st + 0.30, 0.30)
                elif preset in ("ai_i2v_holy_impact", "ai_i2v_sanctuary_impact", "ai_i2v_excalibur_impact", "ai_i2v_frost_impact", "ai_i2v_embertrail_impact"):
                    _add(sfx, _boom(2.4, 240.0, 26.0), st + 0.26, 0.62)
                    _add(sfx, _pad([293.66, 440.0, 587.33, 880.0], 2.2, 0.08, 1.4, shimmer=0.16), st + 0.28, 0.32)
                _add(sfx, _boom(2.0, 210.0, 28.0), st + 0.32, 0.55)
            elif preset in ("battlefield_epic_zoomout", "battlefield_breakout_zoomout", "thunder_aftermath_zoomout", "solar_aftermath_zoomout", "chrono_aftermath_zoomout", "archangel_aftermath_zoomout", "xeniel_aftermath_zoomout", "jinna_aftermath_zoomout", "ignis_aftermath_zoomout", "gildur_aftermath_zoomout", "taara_aftermath_zoomout", "ormarr_aftermath_zoomout", "preyta_aftermath_zoomout", "natalya_aftermath_zoomout", "omen_aftermath_zoomout", "zephys_aftermath_zoomout", "enzo_aftermath_zoomout", "raz_aftermath_zoomout", "kriknak_aftermath_zoomout", "mganga_aftermath_zoomout", "mina_aftermath_zoomout", "zip_aftermath_zoomout", "grakk_aftermath_zoomout", "telannas_aftermath_zoomout", "zill_aftermath_zoomout", "lumburr_aftermath_zoomout", "elandorr_aftermath_zoomout", "verno_aftermath_zoomout", "baldum_aftermath_zoomout", "krizzix_aftermath_zoomout"):
                for off in [0.25, 0.95, 1.65, 2.25]:
                    if st + off < en:
                        _add(sfx, _boom(1.4, 165.0, 32.0), st + off, 0.36)
                if preset == "thunder_aftermath_zoomout":
                    _add(sfx, _lightning_crack(1.1, 2080), st + 0.30, 0.42, pan=-0.25)
                    _add(sfx, _lightning_crack(1.0, 2081), st + 2.10, 0.38, pan=0.25)
                elif preset == "solar_aftermath_zoomout":
                    _add(sfx, _pad([293.66, 440.0, 587.33, 880.0], min(3.4, dur), 0.35, 1.4, shimmer=0.20), st + 0.20, 0.26)
                elif preset == "chrono_aftermath_zoomout":
                    _add(sfx, _chrono_chime(2.2, 523.25), st + 0.25, 0.34)
                    _add(sfx, _pad([261.63, 392.0, 523.25, 783.99], min(3.4, dur), 0.35, 1.4, shimmer=0.22), st + 0.20, 0.26)
                elif preset == "archangel_aftermath_zoomout":
                    _add(sfx, _chrono_chime(2.4, 587.33), st + 0.22, 0.38)
                    _add(sfx, _pad([293.66, 440.0, 587.33, 880.0], min(3.6, dur), 0.35, 1.5, shimmer=0.24), st + 0.18, 0.28)
                elif preset == "xeniel_aftermath_zoomout":
                    _add(sfx, _celestial_horn(2.6, 146.83), st + 0.20, 0.36)
                    _add(sfx, _chrono_chime(2.4, 587.33), st + 0.35, 0.34)
                    _add(sfx, _pad([146.83, 293.66, 440.0, 587.33, 880.0], min(3.8, dur), 0.35, 1.5, shimmer=0.24), st + 0.18, 0.28)
                elif preset == "jinna_aftermath_zoomout":
                    _add(sfx, _temple_bell(3.0, 130.81), st + 0.18, 0.44)
                    _add(sfx, _chrono_chime(2.2, 523.25), st + 0.42, 0.32)
                    _add(sfx, _pad([130.81, 196.0, 261.63, 392.0, 523.25], min(3.8, dur), 0.35, 1.5, shimmer=0.22), st + 0.20, 0.28)
                elif preset == "ignis_aftermath_zoomout":
                    _add(sfx, _celestial_horn(2.8, 146.83), st + 0.18, 0.38)
                    _add(sfx, _white_flame_roar(2.4, 2680), st + 0.22, 0.32)
                    _add(sfx, _pad([146.83, 293.66, 440.0, 587.33, 880.0], min(3.8, dur), 0.35, 1.5, shimmer=0.26), st + 0.18, 0.30)
                elif preset == "gildur_aftermath_zoomout":
                    _add(sfx, _golden_gong(3.0, 164.81, 2780), st + 0.18, 0.44)
                    _add(sfx, _celestial_horn(2.6, 130.81), st + 0.26, 0.34)
                    _add(sfx, _pad([130.81, 196.0, 261.63, 392.0, 523.25], min(3.8, dur), 0.35, 1.5, shimmer=0.24), st + 0.18, 0.28)
                elif preset == "taara_aftermath_zoomout":
                    _add(sfx, _forge_hammer_slam(2.6, 110.0, 2880), st + 0.16, 0.48)
                    _add(sfx, _molten_steel_roar(2.4, 2881), st + 0.24, 0.32)
                    _add(sfx, _pad([110.0, 164.81, 220.0, 261.63, 329.63], min(3.8, dur), 0.35, 1.5, shimmer=0.20), st + 0.18, 0.30)
                elif preset == "ormarr_aftermath_zoomout":
                    _add(sfx, _viking_warhorn(3.0, 98.0, 2995), st + 0.16, 0.46)
                    _add(sfx, _celestial_horn(2.6, 146.83), st + 0.30, 0.34, pan=0.18)
                    _add(sfx, _pad([98.0, 146.83, 196.0, 293.66, 392.0], min(3.8, dur), 0.35, 1.5, shimmer=0.24), st + 0.18, 0.30)
                elif preset == "preyta_aftermath_zoomout":
                    _add(sfx, _wyvern_roar(2.8, 3095), st + 0.16, 0.38)
                    _add(sfx, _temple_bell(3.0, 116.54), st + 0.26, 0.36, pan=-0.16)
                    _add(sfx, _pad([116.54, 174.61, 207.65, 293.66, 349.23], min(3.8, dur), 0.35, 1.5, shimmer=0.22), st + 0.18, 0.30)
                elif preset == "natalya_aftermath_zoomout":
                    _add(sfx, _nether_beast_hiss(2.4, 3195), st + 0.16, 0.36)
                    _add(sfx, _plague_acid_burst(2.0, 3196), st + 0.28, 0.30, pan=0.16)
                    _add(sfx, _pad([123.47, 185.0, 246.94, 311.13, 369.99], min(3.8, dur), 0.35, 1.5, shimmer=0.24), st + 0.18, 0.30)
                elif preset == "omen_aftermath_zoomout":
                    _add(sfx, _demon_chain_lash(2.2, 3295), st + 0.18, 0.34, pan=-0.14)
                    _add(sfx, _temple_bell(3.0, 92.50), st + 0.28, 0.34, pan=0.16)
                    _add(sfx, _pad([92.50, 138.59, 185.0, 220.0, 277.18], min(3.8, dur), 0.35, 1.5, shimmer=0.20), st + 0.18, 0.30)
                elif preset == "zephys_aftermath_zoomout":
                    _add(sfx, _lightning_crack(1.4, 3395), st + 0.20, 0.36, pan=-0.18)
                    _add(sfx, _temple_bell(2.8, 110.0), st + 0.30, 0.32, pan=0.16)
                    _add(sfx, _pad([110.0, 164.81, 220.0, 246.94, 329.63], min(3.8, dur), 0.35, 1.5, shimmer=0.22), st + 0.18, 0.30)
                elif preset == "enzo_aftermath_zoomout":
                    _add(sfx, _chain_sickle_whip(1.5, 3495), st + 0.18, 0.32, pan=-0.18)
                    _add(sfx, _chrono_chime(2.6, 587.33), st + 0.28, 0.34, pan=0.16)
                    _add(sfx, _pad([146.83, 220.0, 293.66, 349.23, 440.0], min(3.8, dur), 0.35, 1.5, shimmer=0.24), st + 0.18, 0.30)
                elif preset == "raz_aftermath_zoomout":
                    _add(sfx, _celestial_horn(2.8, 130.81), st + 0.18, 0.40, pan=-0.16)
                    _add(sfx, _fire(2.4), st + 0.22, 0.28)
                    _add(sfx, _pad([130.81, 196.0, 261.63, 329.63, 392.0], min(3.8, dur), 0.35, 1.5, shimmer=0.26), st + 0.18, 0.32)
                elif preset == "kriknak_aftermath_zoomout":
                    _add(sfx, _insect_wing_swarm(2.2, 3695), st + 0.16, 0.34, pan=-0.16)
                    _add(sfx, _temple_bell(3.0, 110.0), st + 0.24, 0.36, pan=0.14)
                    _add(sfx, _pad([73.42, 110.0, 146.83, 185.0, 220.0], min(3.8, dur), 0.35, 1.5, shimmer=0.24), st + 0.18, 0.30)
                elif preset == "mganga_aftermath_zoomout":
                    _add(sfx, _voodoo_flask_shatter(1.8, 3795), st + 0.16, 0.34, pan=-0.16)
                    _add(sfx, _temple_bell(3.0, 116.54), st + 0.26, 0.34, pan=0.16)
                    _add(sfx, _pad([77.78, 110.0, 155.56, 185.0, 233.08], min(3.8, dur), 0.35, 1.5, shimmer=0.24), st + 0.18, 0.30)
                elif preset == "mina_aftermath_zoomout":
                    _add(sfx, _scythe_reap_slash(1.6, 3895), st + 0.16, 0.32, pan=-0.14)
                    _add(sfx, _temple_bell(3.0, 110.0), st + 0.26, 0.36, pan=0.16)
                    _add(sfx, _pad([73.42, 110.0, 146.83, 174.61, 220.0], min(3.8, dur), 0.35, 1.5, shimmer=0.24), st + 0.18, 0.30)
                elif preset == "zip_aftermath_zoomout":
                    _add(sfx, _whoosh(1.2, 3995, 0.72), st + 0.12, 0.42, pan=-0.16)
                    _add(sfx, _scythe_reap_slash(1.4, 3996), st + 0.26, 0.34, pan=0.14)
                    _add(sfx, _pad([98.0, 146.83, 196.0, 246.94, 293.66], min(3.8, dur), 0.35, 1.5, shimmer=0.24), st + 0.18, 0.30)
                elif preset == "grakk_aftermath_zoomout":
                    _add(sfx, _grakk_chain_hook(1.6, 4095), st + 0.14, 0.36, pan=-0.14)
                    _add(sfx, _temple_bell(3.0, 92.50), st + 0.26, 0.36, pan=0.16)
                    _add(sfx, _pad([61.74, 92.50, 123.47, 155.56, 185.0], min(3.8, dur), 0.35, 1.5, shimmer=0.24), st + 0.18, 0.32)
                elif preset == "telannas_aftermath_zoomout":
                    _add(sfx, _chrono_chime(2.4, 587.33), st + 0.18, 0.36, pan=-0.16)
                    _add(sfx, _celestial_horn(2.6, 146.83), st + 0.26, 0.32, pan=0.16)
                    _add(sfx, _pad([146.83, 220.0, 293.66, 369.99, 587.33], min(3.8, dur), 0.35, 1.5, shimmer=0.28), st + 0.18, 0.30)
                elif preset == "zill_aftermath_zoomout":
                    _add(sfx, _wind_blade_gale(2.2, 4295), st + 0.14, 0.38, pan=-0.18)
                    _add(sfx, _chrono_chime(2.2, 659.25), st + 0.28, 0.32, pan=0.18)
                    _add(sfx, _pad([130.81, 196.0, 261.63, 392.0, 523.25], min(3.8, dur), 0.35, 1.5, shimmer=0.28), st + 0.18, 0.30)
                elif preset == "lumburr_aftermath_zoomout":
                    _add(sfx, _celestial_horn(2.8, 98.0), st + 0.16, 0.42, pan=-0.16)
                    _add(sfx, _seismic_stone_slam(1.8, 4395), st + 0.26, 0.30, pan=0.16)
                    _add(sfx, _pad([73.42, 110.0, 146.83, 220.0, 293.66], min(3.8, dur), 0.35, 1.5, shimmer=0.24), st + 0.18, 0.30)
                elif preset == "elandorr_aftermath_zoomout":
                    _add(sfx, _spirit_lute_flutter(2.4, 4495), st + 0.16, 0.44, pan=-0.16)
                    _add(sfx, _chrono_chime(2.4, 659.25), st + 0.32, 0.34, pan=0.18)
                    _add(sfx, _pad([130.81, 196.0, 261.63, 392.0, 523.25], min(3.8, dur), 0.35, 1.5, shimmer=0.30), st + 0.18, 0.30)
                _add(sfx, _whoosh(min(2.8, dur), 92, 0.60), st + 0.1, 0.55)
            elif sc["id"] == "s08":
                _add(sfx, _boom(1.8, 150.0, 34.0), st + 0.05, 0.45)
                _add(sfx, _whoosh(min(4.3, dur), 88, 0.85), st + 0.05, 0.65)
        elif bt == "aftermath":
            _add(bgm, _pad([73.42, 110.0, 146.83, 174.61], dur, 0.8, 1.6, shimmer=0.02), st, 0.25)
            _add(sfx, _whoosh(min(4.5, dur), 20, 0.12), st + 0.2, 0.5)
        elif bt == "anomaly":  # Cliffhanger with hard cut to silence!
            _add(bgm, _pad([65.41, 130.81, 155.56], max(0.5, dur - 0.05), 0.7, 0.08), st, 0.14)
            _add(sfx, _boom(1.8, 92.0, 32.0), st + 0.45, 0.34)
            bgm[int(en * SR) :] = 0.0
        elif bt == "ending":
            _add(bgm, _pad([73.42, 146.83, 220.0], max(0.5, dur - 0.35), 0.6, 1.2), st + 0.35, 0.14)

        # Layer configured royalty-free Mixkit SFX for scene
        if sc.get("sfx"):
            clip = get_sfx(sc["sfx"])
            gain = float(sc.get("sfx_gain", 0.26 if bt == "climax" else 0.18))
            offset = float(sc.get("sfx_offset", 0.30 if bt == "climax" else 0.15))
            _add(sfx, clip, st + offset, gain)

    # Save standalone procedural BGM into approved assets/audio dir
    bgm_out_path = ep.resolve_path(ep.data.get("bgm", "assets/audio/bgm_cinema.wav"))
    bgm_out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(bgm_out_path), np.clip(bgm, -0.95, 0.95), SR, subtype="PCM_16")

    # Place voice WAVs + smooth auto-ducking
    duck_gain = float(ep.channel["audio"].get("duck_bgm_gain", 0.36))
    duck_mask = np.ones(n_total, dtype=np.float32)
    for sc in ep.data["scenes"]:
        for ln in sc.get("lines", []):
            wav_p = ep.tts_dir / f"{ln['id']}.wav"
            v_data, _ = sf.read(str(wav_p), dtype="float32")
            if v_data.ndim > 1:
                v_data = v_data.mean(axis=1)
            rms = float(np.sqrt(np.mean(v_data ** 2))) + 1e-8
            target_rms = 0.130 if ln.get("cast_key") == "tel_annas" else 0.155
            v_norm = np.clip(v_data * (target_rms / rms), -0.92, 0.92)
            t_start = float(ln["start"])
            _add(voice, v_norm, t_start, 1.0)
            i0 = max(0, int((t_start - 0.18) * SR))
            i1 = min(n_total, int((t_start + len(v_norm) / SR + 0.22) * SR))
            duck_mask[i0:i1] = np.minimum(duck_mask[i0:i1], duck_gain)

    win = int(0.16 * SR)
    duck_smooth = np.clip(np.convolve(duck_mask, np.ones(win, dtype=np.float32) / win, mode="same"), duck_gain, 1.0)
    mix = bgm * duck_smooth[:, None] + sfx * (0.62 + 0.38 * duck_smooth[:, None]) + voice
    peak = float(np.max(np.abs(mix)))
    if peak > 0.72:
        mix = np.tanh(mix / 0.72) * 0.72
    cur_rms = float(np.sqrt(np.mean(mix ** 2))) + 1e-9
    if 20.0 * np.log10(cur_rms) < -20.8:
        gain_up = min(1.38, (10.0 ** (-20.0 / 20.0)) / cur_rms)
        mix = np.tanh((mix * gain_up) / 0.72) * 0.72

    fi, fo = int(0.15 * SR), int(0.60 * SR)
    mix[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)[:, None]
    mix[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)[:, None]

    sf.write(str(ep.master_audio), mix.astype(np.float32), SR, subtype="PCM_16")
    rms_db = 20.0 * np.log10(float(np.sqrt(np.mean(mix ** 2))) + 1e-9)
    peak_db = 20.0 * np.log10(float(np.max(np.abs(mix))) + 1e-9)
    print(f"[Gate 3 OK] {ep.master_audio} | dur={total_dur:.2f}s | RMS={rms_db:.1f} dBFS | Peak={peak_db:.1f} dBFS")
    return ep.master_audio
