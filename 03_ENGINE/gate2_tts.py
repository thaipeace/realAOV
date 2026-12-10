"""Gate 2 — Gemini TTS Service (`03_ENGINE/gate2_tts.py`, single-model lock, round-robin keys, NO asetrate/atempo)."""
from __future__ import annotations

import base64
import json
import os
import re
import subprocess
import time
import urllib.error
import urllib.request
import wave
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from core import CAST_PATH, FFMPEG, PROJECT_ROOT, Episode, GateError, load_json, save_json

DEFAULT_AF = "highpass=f=75,equalizer=f=180:width_type=o:width=1.2:g=1.8,acompressor=threshold=-18dB:ratio=2.5:attack=8:release=110:makeup=2dB,alimiter=limit=0.92"
AF_ALIASES = {
    "default": DEFAULT_AF,
    "memory": "highpass=f=160,lowpass=f=6800,aecho=0.8:0.7:58|118:0.32|0.18,acompressor=threshold=-18dB:ratio=2.5:attack=10:release=120:makeup=2dB,alimiter=limit=0.90",
}


def resolve_af(af: str) -> str:
    chain = AF_ALIASES.get(af, af) if af else DEFAULT_AF
    if "asetrate" in chain or "atempo" in chain:
        raise GateError(f"FORBIDDEN pitch/speed warp filter in AF: {chain}")
    return chain


def load_api_keys(ep: Episode) -> list[str]:
    env_var = ep.channel["tts"].get("env_var", "GEMINI_API_KEY")
    keys: list[str] = []
    if os.environ.get(env_var, "").strip():
        keys.append(os.environ[env_var].strip())
    for env_path in (
        PROJECT_ROOT / ".env.local",
        PROJECT_ROOT / ".env",
        PROJECT_ROOT.parent / "socialScamStories" / ".env.local",
    ):
        if env_path.is_file():
            txt = env_path.read_text(encoding="utf-8", errors="ignore")
            for m in re.findall(r"((?:AIzaSy[A-Za-z0-9_\-]{33})|(?:AQ\.[A-Za-z0-9_\-]{30,}))", txt):
                if m not in keys:
                    keys.append(m)
    if not keys:
        raise GateError("No GEMINI_API_KEY found in environment or .env.local")
    return keys


def _extract_audio_b64(resp: dict[str, Any]) -> tuple[str, str]:
    found = None
    for step in resp.get("steps", []) or []:
        for c in step.get("content", []) or []:
            if c.get("type") == "audio" and c.get("data"):
                found = (c["data"], c.get("mime_type", "audio/wav"))
    if not found and resp.get("output_audio"):
        oa = resp["output_audio"]
        found = (oa["data"], oa.get("mime_type", "audio/wav"))
    if not found:
        raise RuntimeError(f"No audio payload returned: {json.dumps(resp)[:260]}")
    return found


def synthesize_line(endpoint: str, model: str, text: str, voice: str, style: str, keys: list[str], cursor: int, out_raw: Path) -> int:
    content = {"type": "text", "text": text, "annotations": [{"type": "speech_metadata", "style": style}]}
    payload = {
        "model": model,
        "input": [{"type": "user_input", "content": [content]}],
        "response_format": {"type": "audio"},
        "generation_config": {"speech_config": [{"voice": voice}]},
    }
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    n = len(keys)
    last_err = None
    for rnd in range(6):
        for off in range(n):
            kidx = (cursor + off) % n
            req = urllib.request.Request(endpoint, data=body, headers={"Content-Type": "application/json", "x-goog-api-key": keys[kidx]})
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    resp = json.loads(r.read().decode("utf-8"))
                b64, mime = _extract_audio_b64(resp)
                raw = base64.b64decode(b64)
                if "l16" in mime.lower() or "pcm" in mime.lower():
                    rate = 24000
                    for part in mime.split(";"):
                        if part.strip().startswith("rate="):
                            rate = int(part.split("=")[1])
                    with wave.open(str(out_raw), "wb") as wf:
                        wf.setnchannels(1)
                        wf.setsampwidth(2)
                        wf.setframerate(rate)
                        wf.writeframes(raw)
                else:
                    out_raw.write_bytes(raw)
                return (kidx + 1) % n
            except urllib.error.HTTPError as e:
                msg = e.read().decode("utf-8", "replace")[:180]
                last_err = RuntimeError(f"Key#{kidx} HTTP {e.code}: {msg}")
                if e.code == 429:
                    continue
                time.sleep(1.5)
            except Exception as e:
                last_err = e
                time.sleep(1.5)
        print(f"    [all {n} keys busy round {rnd+1}, waiting 12s...]", flush=True)
        time.sleep(12.0)
    raise last_err or GateError("TTS synthesis failed")


def run_gate2(ep: Episode, force: bool = False) -> list[dict[str, Any]]:
    cast_db = load_json(CAST_PATH)["speakers"]
    tts_dir = ep.tts_dir
    tts_dir.mkdir(parents=True, exist_ok=True)
    endpoint = ep.channel["tts"]["endpoint"]
    default_model = ep.channel["tts"]["model"]
    keys = load_api_keys(ep)
    cursor = 0
    manifest: list[dict[str, Any]] = []

    print(f"[Gate 2] Synthesizing TTS for {ep.ep_id} ({len(keys)} key(s), model={default_model})...", flush=True)
    for sc in ep.data["scenes"]:
        for ln in sc.get("lines", []):
            lid = ln["id"]
            cast_key = ln.get("cast_key")
            c_cfg = cast_db.get(cast_key, {}) if cast_key else {}
            voice = ln.get("voice") or c_cfg.get("voice", "Charon")
            model = c_cfg.get("model", default_model)
            af = resolve_af(ln.get("af") or c_cfg.get("af", "default"))
            base_style = c_cfg.get("style", "Giọng miền Nam tự nhiên giàu cảm xúc.")
            mood = ln.get("mood", "")
            full_style = f"{base_style} Sắc thái câu này: {mood}".strip() if mood else base_style

            clean_wav = tts_dir / f"{lid}.wav"
            if clean_wav.exists() and clean_wav.stat().st_size > 16_000 and not force:
                info = sf.info(str(clean_wav))
                dur = round(info.duration, 3)
                print(f"  [KEEP] {lid} ({voice}) -> {dur:.2f}s", flush=True)
            else:
                raw_wav = tts_dir / f"{lid}_raw.wav"
                cursor = synthesize_line(endpoint, model, ln["text"], voice, full_style, keys, cursor, raw_wav)
                subprocess.run([FFMPEG, "-y", "-v", "error", "-i", str(raw_wav), "-af", af, "-ar", "48000", "-ac", "1", str(clean_wav)], check=True)
                raw_wav.unlink(missing_ok=True)
                info = sf.info(str(clean_wav))
                dur = round(info.duration, 3)
                print(f"  [NEW ] {lid} ({voice}) -> {dur:.2f}s | {ln['text']}", flush=True)
                time.sleep(0.25)

            manifest.append({"id": lid, "scene": sc["id"], "speaker": ln["speaker"], "voice": voice, "model": model, "text": ln["text"], "duration_s": dur})

    save_json(tts_dir / "tts_manifest.json", manifest)
    print(f"[Gate 2 OK] {len(manifest)} lines ready -> {tts_dir}")
    return manifest
