"""
Composite cinematic VFX for Murad Attack animation:
1. Golden Temporal Blade Trail (Vệt kiếm khí hoàng kim Tàn Ảnh Đao)
2. Motion blur & speed lines on high velocity slashes
3. Hit-stop impact frame with camera shake
4. Glowing sand sparks and cinematic color grading
5. Synced SFX from game sound/
"""

import json
import random
import subprocess
from pathlib import Path

import cv2
import numpy as np

VFX_DIR = Path("c:/projects/aovfilmfactory/episodes/test_vfx")
FRAMES_IN = VFX_DIR / "frames"
FRAMES_OUT = VFX_DIR / "vfx_frames"
FRAMES_OUT.mkdir(parents=True, exist_ok=True)

# Load blade tracking data
trail_data = json.loads((VFX_DIR / "blade_trail.json").read_text(encoding="utf-8"))
trail_dict = {item["frame"]: item for item in trail_data}

total_frames = 36
slash_start = 8
slash_end = 22

print(f"Applying cinematic VFX across {total_frames} frames...")

# We will collect processed frames (with potential hit-stop duplication)
output_frame_list = []
history_tips = []
history_hilts = []

# Fixed random seed for reproducible spark positions
random.seed(42)

for f in range(1, total_frames + 1):
    frame_path = FRAMES_IN / f"frame_{f:03d}.png"
    img = cv2.imread(str(frame_path))
    if img is None:
        continue
    h, w = img.shape[:2]

    # Tracking data for this frame
    cur_track = trail_dict.get(f, {})
    tip = cur_track.get("tip")
    hilt = cur_track.get("hilt")

    # 1. MOTION BLUR during fast sword swing (frames 9-15)
    if slash_start <= f <= 16:
        prev_f = max(1, f - 1)
        prev_img = cv2.imread(str(FRAMES_IN / f"frame_{prev_f:03d}.png"))
        if prev_img is not None:
            # Subtle directional motion blend
            img = cv2.addWeighted(img, 0.72, prev_img, 0.28, 0)

    # 2. BLADE TRAIL (Vệt kiếm khí hoàng kim)
    trail_overlay = np.zeros_like(img)
    core_overlay = np.zeros_like(img)

    if tip and hilt:
        history_tips.append(tuple(map(int, tip)))
        history_hilts.append(tuple(map(int, hilt)))
        if len(history_tips) > 6:
            history_tips.pop(0)
            history_hilts.pop(0)

    # Draw trailing ribbon during slash
    if slash_start <= f <= slash_end and len(history_tips) >= 2:
        for i in range(1, len(history_tips)):
            alpha_seg = (i / len(history_tips)) ** 1.5
            
            p1 = history_tips[i - 1]
            p2 = history_tips[i]
            p3 = history_hilts[i]
            p4 = history_hilts[i - 1]
            
            pts = np.array([p1, p2, p3, p4], dtype=np.int32)
            
            # Outer golden glow (amber-orange)
            color_outer = (int(30 * alpha_seg), int(170 * alpha_seg), int(255 * alpha_seg))
            cv2.fillPoly(trail_overlay, [pts], color_outer)
            
            # Inner white-yellow hot core along blade tip arc
            color_core = (int(160 * alpha_seg), int(230 * alpha_seg), int(255 * alpha_seg))
            cv2.line(core_overlay, p1, p2, color_core, thickness=max(2, int(6 * alpha_seg)))

        # Bloom the outer glow
        trail_glow = cv2.GaussianBlur(trail_overlay, (35, 35), 0)
        trail_glow = cv2.add(trail_glow, cv2.GaussianBlur(trail_overlay, (15, 15), 0))
        
        # Add trail glow to base image
        img = cv2.add(img, trail_glow)
        img = cv2.add(img, core_overlay)

        # 3. TEMPORAL SAND SPARKS (Hạt cát thời gian phát sáng quanh vệt kiếm)
        cur_tip = history_tips[-1]
        for _ in range(8):
            sp_x = cur_tip[0] + random.randint(-40, 50)
            sp_y = cur_tip[1] + random.randint(-30, 40)
            sp_r = random.randint(1, 3)
            sp_bright = random.randint(180, 255)
            if 0 <= sp_x < w and 0 <= sp_y < h:
                cv2.circle(img, (sp_x, sp_y), sp_r, (int(sp_bright*0.4), sp_bright, 255), -1)

    # 4. CINEMATIC DESERT GRADING (Warm amber highlights + rich contrast)
    img_float = img.astype(np.float32) / 255.0
    img_graded = np.clip(1.12 * np.maximum(0.0, img_float - 0.03) ** 1.04, 0.0, 1.0)
    # Warm amber tint on midtones
    img_graded[:, :, 0] *= 0.94  # slightly lower blue
    img_graded[:, :, 1] *= 1.02  # slight warm green
    img_graded[:, :, 2] *= 1.06  # warm desert amber-red
    img = (np.clip(img_graded, 0.0, 1.0) * 255.0).astype(np.uint8)

    # 5. CINEMATIC 2.39:1 LETTERBOX (Anamorphic widescreen bar)
    bar_h = 36
    img[:bar_h, :] = 0
    img[h - bar_h:, :] = 0

    # 6. HIT-STOP & CAMERA SHAKE AT FRAME 14 (Apex slash impact)
    if f == 14:
        # Save impact frame with 3-pixel shake
        M_shake1 = np.float32([[1, 0, 4], [0, 1, -2]])
        shaken1 = cv2.warpAffine(img, M_shake1, (w, h))
        output_frame_list.append(shaken1)

        M_shake2 = np.float32([[1, 0, -3], [0, 1, 2]])
        shaken2 = cv2.warpAffine(img, M_shake2, (w, h))
        output_frame_list.append(shaken2)

        output_frame_list.append(img)
    else:
        output_frame_list.append(img)

# Save final VFX frames
out_idx = 1
for out_img in output_frame_list:
    cv2.imwrite(str(FRAMES_OUT / f"vfx_{out_idx:03d}.png"), out_img)
    out_idx += 1

print(f"Composited {out_idx - 1} frames with VFX into {FRAMES_OUT}")

# 7. ASSEMBLE MP4 VIDEO: REAL-TIME (24fps) + CINEMATIC SLOW-MOTION (0.4x)
out_video = VFX_DIR / "murad_attack_vfx_demo.mp4"
sfx_slash = Path("c:/projects/aovfilmfactory/game sound/mixkit-magic-glitter-shot-2353.wav")
sfx_impact = Path("c:/projects/aovfilmfactory/game sound/mixkit-martial-arts-fast-punch-2047.wav")

cmd = [
    "ffmpeg", "-y",
    "-framerate", "24",
    "-i", str(FRAMES_OUT / "vfx_%03d.png"),
    "-i", str(sfx_slash),
    "-i", str(sfx_impact),
    "-filter_complex",
    # Part 1: Real-time speed
    "[0:v]split=2[v_real][v_for_slow];"
    # Part 2: Slow-motion replay (2.5x slower = 0.4x speed)
    "[v_for_slow]setpts=2.5*PTS[v_slow];"
    # Concatenate real-time + slow-mo
    "[v_real][v_slow]concat=n=2:v=1:a=0[v_out];"
    # Audio for real-time:
    "[1:a]adelay=250|250,volume=1.2[a_slash1];"
    "[2:a]adelay=580|580,volume=1.4[a_hit1];"
    # Audio for slow-mo replay:
    "[1:a]adelay=2100|2100,volume=1.3,asetrate=44100*0.7,aresample=44100[a_slash2];"
    "[2:a]adelay=2900|2900,volume=1.6,asetrate=44100*0.65,aresample=44100[a_hit2];"
    "[a_slash1][a_hit1][a_slash2][a_hit2]amix=inputs=4:duration=first[a_mix]",
    "-map", "[v_out]",
    "-map", "[a_mix]",
    "-c:v", "libx264",
    "-pix_fmt", "yuv420p",
    "-crf", "18",
    "-c:a", "aac",
    "-b:a", "192k",
    "-shortest",
    str(out_video)
]

print("Encoding video with Real-time + Slow-Motion Replay...")
res = subprocess.run(cmd, capture_output=True, text=True)
if res.returncode == 0:
    print(f"SUCCESS: Video rendered to {out_video} ({out_video.stat().st_size} bytes)")
else:
    print("FFmpeg error:", res.stderr)

