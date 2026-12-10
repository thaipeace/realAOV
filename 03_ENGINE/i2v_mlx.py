"""Local Apple Silicon MLX Wan2.2-TI2V-5B I2V Runner (`03_ENGINE/i2v_mlx.py`)."""
from __future__ import annotations

import subprocess
import time
from pathlib import Path

from core import FFMPEG, PROJECT_ROOT, PYTHON_MLX, Episode


def run_i2v_batch(ep: Episode, only_scene: str | None = None, force: bool = False) -> None:
    cfg = ep.channel["i2v_local"]
    model_dir = str(PROJECT_ROOT / cfg["model_dir"])
    out_dir = ep.draft_dir / "assets" / "i2v"
    out_dir.mkdir(parents=True, exist_ok=True)

    jobs = []
    for sc in ep.data["scenes"]:
        if sc.get("motion_level") != "D":
            continue
        if only_scene and sc["id"] != only_scene:
            continue
        if not sc.get("i2v_prompt"):
            continue
        jobs.append(sc)

    if not jobs:
        print(f"[I2V] No Level D scenes with i2v_prompt to render for {ep.ep_id}.")
        return

    t_all = time.time()
    for idx, sc in enumerate(jobs, 1):
        sid = sc["id"]
        out_mp4 = out_dir / f"{sid}.mp4"
        if out_mp4.exists() and out_mp4.stat().st_size > 500_000 and not force:
            print(f"[{idx}/{len(jobs)}] SKIP {sid} (exists: {out_mp4.stat().st_size // 1024} KB)")
            continue
        img_path = ep.resolve_path(sc["image"])
        w = int(sc.get("i2v_width", cfg["default_width"]))
        h = int(sc.get("i2v_height", cfg["default_height"]))
        frames = int(sc.get("i2v_frames", cfg["default_frames"]))
        steps = int(sc.get("i2v_steps", cfg["default_steps"]))
        seed = int(sc.get("i2v_seed", 100 + idx))
        print(f"\n=== [{idx}/{len(jobs)}] Wan2.2 MLX I2V {sid} ({w}x{h}, {frames}f, {steps} steps) ===", flush=True)
        t0 = time.time()
        subprocess.run([
            "caffeinate", "-i", "-s", PYTHON_MLX, "-m", "mlx_video.models.wan_2.generate",
            "--model-dir", model_dir,
            "--image", str(img_path),
            "--prompt", sc["i2v_prompt"],
            "--width", str(w), "--height", str(h),
            "--num-frames", str(frames), "--steps", str(steps),
            "--guide-scale", str(cfg["guide_scale"]),
            "--shift", str(cfg["shift"]),
            "--scheduler", cfg["scheduler"],
            "--tiling", "auto",
            "--seed", str(seed),
            "--output-path", str(out_mp4),
        ], check=True)
        qc_scale = "272:480" if h > w else "480:272"
        qc_png = out_dir / f"{sid}_qc3.png"
        subprocess.run([
            FFMPEG, "-y", "-v", "error", "-i", str(out_mp4),
            "-vf", f"select='eq(n,0)+eq(n,{frames//2})+eq(n,{frames-1})',scale={qc_scale},tile=3x1",
            "-frames:v", "1", "-update", "1", str(qc_png),
        ], check=True)
        print(f"[{idx}/{len(jobs)}] DONE {sid} in {(time.time()-t0)/60:.1f} min -> {out_mp4}", flush=True)

    print(f"\n[I2V DONE] Finished {len(jobs)} job(s) in {(time.time()-t_all)/60:.1f} min.")
