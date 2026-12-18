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
            is_high = preset in ("starfall_summon_1080p", "blade_storm_1080p", "bullet_storm_1080p", "holy_judgment_1080p", "sanctuary_bloom_1080p", "excalibur_summon_1080p", "frost_axe_1080p", "floral_blade_1080p", "embertrail_sweep_1080p", "scatter_bolt_1080p", "dual_balance_1080p", "holy_spear_convergence_1080p", "immortal_steed_1080p", "shadow_swarm_1080p", "soul_legion_1080p", "cataclysm_array_1080p", "inferno_bats_1080p", "purgatory_leap_1080p", "magic_prison_1080p", "thunderbird_summon_1080p", "ai_i2v_thunder_cone", "ai_i2v_thunder_blink", "ai_i2v_meteor_impact", "ai_i2v_blade_impact", "ai_i2v_silver_impact", "ai_i2v_holy_impact", "ai_i2v_sanctuary_impact", "ai_i2v_excalibur_impact", "ai_i2v_frost_impact", "ai_i2v_floral_impact", "ai_i2v_embertrail_impact", "ai_i2v_scatter_impact", "ai_i2v_dual_impact", "ai_i2v_spear_impact", "ai_i2v_abyss_impact", "ai_i2v_wraith_impact", "ai_i2v_soul_impact", "ai_i2v_cataclysm_impact", "ai_i2v_inferno_impact", "ai_i2v_purgatory_impact", "ai_i2v_prison_impact", "ai_i2v_thunderbird_impact", "battlefield_epic_zoomout", "battlefield_breakout_zoomout", "thunder_aftermath_zoomout")
            ch = [98.0, 196.0, 293.66, 392.0, 587.33] if is_high else [73.42, 146.83, 220.0, 293.66, 349.23]
            _add(bgm, _pad(ch, dur + 0.15, 0.15, 0.35, shimmer=0.12 if is_high else 0.08), st, 0.45 if is_high else 0.40)
            for ts in np.arange(st + 0.1, en - 0.2, 0.625):
                _add(bgm, drum, ts, 0.30)
            arp = [587.33, 698.46, 880.0, 1174.66, 880.0, 698.46]
            for k, ts in enumerate(np.arange(st + 0.15, en - 0.2, 0.3125)):
                _add(bgm, _note(arp[k % len(arp)], 0.32, 0.0), ts, 0.05, pan=0.25 if k % 2 else -0.25)
            if preset in ("starfall_summon_1080p", "blade_storm_1080p", "bullet_storm_1080p", "holy_judgment_1080p", "sanctuary_bloom_1080p", "excalibur_summon_1080p", "frost_axe_1080p", "floral_blade_1080p", "embertrail_sweep_1080p", "scatter_bolt_1080p", "dual_balance_1080p", "holy_spear_convergence_1080p", "immortal_steed_1080p", "shadow_swarm_1080p", "soul_legion_1080p", "cataclysm_array_1080p", "inferno_bats_1080p", "purgatory_leap_1080p", "magic_prison_1080p", "thunderbird_summon_1080p"):
                _add(sfx, _riser(max(2.0, dur - 0.6), 120.0, 760.0), st + 0.5, 0.28)
                if preset == "thunderbird_summon_1080p":
                    _add(sfx, _lightning_crack(1.2, 2070), st + 0.25, 0.48, pan=-0.20)
                    _add(sfx, _lightning_crack(1.4, 2071), st + max(1.2, dur - 1.8), 0.54, pan=0.22)
                    _add(sfx, _boom(1.8, 170.0, 30.0), st + 0.35, 0.42)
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
            elif preset in ("ai_i2v_meteor_impact", "ai_i2v_blade_impact", "ai_i2v_silver_impact", "ai_i2v_holy_impact", "ai_i2v_sanctuary_impact", "ai_i2v_excalibur_impact", "ai_i2v_frost_impact", "ai_i2v_floral_impact", "ai_i2v_embertrail_impact", "ai_i2v_scatter_impact", "ai_i2v_dual_impact", "ai_i2v_spear_impact", "ai_i2v_abyss_impact", "ai_i2v_wraith_impact", "ai_i2v_soul_impact", "ai_i2v_cataclysm_impact", "ai_i2v_inferno_impact", "ai_i2v_purgatory_impact", "ai_i2v_prison_impact", "ai_i2v_thunderbird_impact"):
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
                elif preset == "ai_i2v_floral_impact":
                    for k in range(5):
                        _add(sfx, _note(987.77 + k * 140.0, 0.28, 0.0), st + 0.14 + k * 0.10, 0.16, pan=-0.40 + k * 0.20)
                    _add(sfx, _boom(2.2, 220.0, 30.0), st + 0.28, 0.56)
                    _add(sfx, _pad([329.63, 493.88, 659.25, 987.77], 2.0, 0.08, 1.3, shimmer=0.18), st + 0.30, 0.30)
                elif preset in ("ai_i2v_holy_impact", "ai_i2v_sanctuary_impact", "ai_i2v_excalibur_impact", "ai_i2v_frost_impact", "ai_i2v_embertrail_impact"):
                    _add(sfx, _boom(2.4, 240.0, 26.0), st + 0.26, 0.62)
                    _add(sfx, _pad([293.66, 440.0, 587.33, 880.0], 2.2, 0.08, 1.4, shimmer=0.16), st + 0.28, 0.32)
                _add(sfx, _boom(2.0, 210.0, 28.0), st + 0.32, 0.55)
            elif preset in ("battlefield_epic_zoomout", "battlefield_breakout_zoomout", "thunder_aftermath_zoomout"):
                for off in [0.25, 0.95, 1.65, 2.25]:
                    if st + off < en:
                        _add(sfx, _boom(1.4, 165.0, 32.0), st + off, 0.38)
                if preset == "thunder_aftermath_zoomout":
                    _add(sfx, _lightning_crack(1.1, 2080), st + 0.30, 0.42, pan=-0.25)
                    _add(sfx, _lightning_crack(1.0, 2081), st + 2.10, 0.38, pan=0.25)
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
            target_rms = 0.130 if ln.get("speaker") == "Tel'Annas" else 0.155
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
    if peak > 0.88:
        mix = np.tanh(mix / 0.88) * 0.88
    cur_rms = float(np.sqrt(np.mean(mix ** 2))) + 1e-9
    if 20.0 * np.log10(cur_rms) < -20.8:
        gain_up = min(1.38, (10.0 ** (-20.0 / 20.0)) / cur_rms)
        mix = np.tanh((mix * gain_up) / 0.88) * 0.88

    fi, fo = int(0.15 * SR), int(0.60 * SR)
    mix[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)[:, None]
    mix[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)[:, None]

    sf.write(str(ep.master_audio), mix.astype(np.float32), SR, subtype="PCM_16")
    rms_db = 20.0 * np.log10(float(np.sqrt(np.mean(mix ** 2))) + 1e-9)
    peak_db = 20.0 * np.log10(float(np.max(np.abs(mix))) + 1e-9)
    print(f"[Gate 3 OK] {ep.master_audio} | dur={total_dur:.2f}s | RMS={rms_db:.1f} dBFS | Peak={peak_db:.1f} dBFS")
    return ep.master_audio
