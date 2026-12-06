"""
Assemble the 90 Full HD 1920x1080 Cycles PNG frames + cinematic frame-synced
combat audio (verified royalty-free Mixkit whoosh/glitter stems from `game sound/`
layered with original procedural sub-bass impacts & metallic blade ring).

Strict compliance:
  - Uses ONLY verified royalty-free Mixkit audio from `game sound/` + original FFmpeg synthesis
  - No official game OSTs, no official logos
  - Fan-made non-commercial metadata tags embedded in MP4 container
"""

import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
FFMPEG = REPO_ROOT / "tools" / "bin" / "ffmpeg"

FRAMES_DIR = REPO_ROOT / "episodes" / "murad_vs_nakroth_3s" / "frames"
SOUND_DIR = REPO_ROOT / "game sound"
OUT_VIDEO = REPO_ROOT / "output" / "murad_vs_nakroth_3s_fanmade.mp4"
OUT_VIDEO.parent.mkdir(parents=True, exist_ok=True)


def assemble():
    frames = sorted(FRAMES_DIR.glob("frame_*.png"))
    if len(frames) < 90:
        raise RuntimeError(f"Expected 90 rendered frames in {FRAMES_DIR}, found {len(frames)}")

    # Clean non-vocal royalty-free Mixkit SFX from `game sound/`
    sfx_whoosh = SOUND_DIR / "mixkit-martial-arts-fast-punch-2047.wav"
    sfx_glitter = SOUND_DIR / "mixkit-magic-glitter-shot-2353.wav"
    sfx_hit = SOUND_DIR / "mixkit-small-hit-in-a-game-2072.wav"

    # Frame-exact Hollywood action sound design (30 fps):
    #   0.00-1.00s: Deep dark cinematic tension drone + desert wind + chase air-rush whooshes
    #   1.05s (f32): Heavy predator leap wind-slice
    #   1.35s (f41): Murad Tàn Ảnh crystalline time-sand warp shimmer
    #   1.47s (f45): Nakroth Abyssal Scythe thunderous sub-bass ground slam + dark metallic screech
    #   1.90-2.32s (f58,62,66,70): Vô Ảnh Đao 4 razor-sharp metallic blade slashes escalating in pitch!
    #   2.43s (f74): FINAL X-SLASH HITSTOP CINEMATIC SUB-DROP BOOM + steel ring-out tail!
    filter_complex = ";".join([
        # Subtle cinema vignette + crisp punchy color grade
        "[0:v]vignette=angle=PI/5.2:eval=init,eq=contrast=1.04:saturation=1.08[vout]",

        # 1. Dark atmospheric sub-drone & desert wind bed (0-3.0s)
        "aevalsrc='0.14*sin(2*PI*55*t)+0.09*sin(2*PI*82.4*t)+0.05*sin(2*PI*110*t)*(0.6+0.4*sin(2*PI*3*t))':s=44100:d=3.0,"
        "lowpass=f=240,afade=t=in:st=0:d=0.18,afade=t=out:st=2.65:d=0.35[a_drone]",

        # 2. Chase sprint wind rushes (clean trimmed whoosh transient 0.0-0.28s)
        "[1:a]atrim=0:0.28,asetpts=PTS-STARTPTS,asetrate=44100*0.80,aresample=44100,bandpass=f=900:width_type=q:w=1.2,volume=0.85,adelay=160|160[a_w1]",
        "[1:a]atrim=0:0.28,asetpts=PTS-STARTPTS,asetrate=44100*0.92,aresample=44100,bandpass=f=1100:width_type=q:w=1.2,volume=0.95,adelay=600|600[a_w2]",
        # Nakroth leap rush (f32 = 1040ms)
        "[1:a]atrim=0:0.32,asetpts=PTS-STARTPTS,asetrate=44100*0.65,aresample=44100,lowpass=f=1400,volume=1.10,adelay=1020|1020[a_leap]",

        # 3. Murad Tàn Ảnh crystalline warp shimmer (f41 = 1350ms)
        "[2:a]atrim=0:0.55,asetpts=PTS-STARTPTS,asetrate=44100*1.35,aresample=44100,highpass=f=1400,volume=0.65,afade=t=out:st=0.25:d=0.30,adelay=1340|1340[a_dodge]",

        # 4. Nakroth Abyssal Scythe ground slam (f45 = 1460ms): deep 110Hz->32Hz sub-drop + dark crack
        "aevalsrc='0.90*exp(-6.5*t)*sin(2*PI*(34+85*exp(-14*t))*t)+0.22*exp(-12*t)*sin(2*PI*1420*t)*sin(2*PI*380*t)':s=44100:d=0.65,"
        "lowpass=f=2600,volume=1.05,adelay=1450|1450[a_cleave_sub]",
        "[3:a]atrim=0:0.24,asetpts=PTS-STARTPTS,asetrate=44100*0.72,aresample=44100,bass=g=8,volume=1.0,adelay=1450|1450[a_cleave_hit]",

        # 5. Vô Ảnh Đao — 4 rapid escalating razor blade slices (f58, f62, f66, f70)!
        # Combine crisp trimmed whoosh + sharp steel metallic zing harmonics!
        "[1:a]atrim=0:0.22,asetpts=PTS-STARTPTS,asetrate=44100*1.25,aresample=44100,highpass=f=700,volume=1.05,adelay=1880|1880[a_s1w]",
        "aevalsrc='0.35*exp(-16*t)*(sin(2*PI*2400*t)+0.7*sin(2*PI*3710*t)+0.4*sin(2*PI*5120*t))':s=44100:d=0.22,adelay=1890|1890[a_s1m]",

        "[1:a]atrim=0:0.22,asetpts=PTS-STARTPTS,asetrate=44100*1.38,aresample=44100,highpass=f=850,volume=1.10,adelay=2020|2020[a_s2w]",
        "aevalsrc='0.38*exp(-16*t)*(sin(2*PI*2780*t)+0.7*sin(2*PI*4220*t)+0.4*sin(2*PI*5800*t))':s=44100:d=0.22,adelay=2030|2030[a_s2m]",

        "[1:a]atrim=0:0.22,asetpts=PTS-STARTPTS,asetrate=44100*1.48,aresample=44100,highpass=f=900,volume=1.15,adelay=2160|2160[a_s3w]",
        "aevalsrc='0.40*exp(-15*t)*(sin(2*PI*3050*t)+0.7*sin(2*PI*4680*t)+0.4*sin(2*PI*6300*t))':s=44100:d=0.22,adelay=2170|2170[a_s3m]",

        "[1:a]atrim=0:0.22,asetpts=PTS-STARTPTS,asetrate=44100*1.60,aresample=44100,highpass=f=1000,volume=1.15,adelay=2290|2290[a_s4w]",
        "aevalsrc='0.42*exp(-14*t)*(sin(2*PI*3400*t)+0.7*sin(2*PI*5150*t)+0.4*sin(2*PI*6900*t))':s=44100:d=0.24,adelay=2300|2300[a_s4m]",

        # Golden time-sand resonance bed during Vô Ảnh Đao (f57..87)
        "[2:a]atrim=0:1.10,asetpts=PTS-STARTPTS,asetrate=44100*1.12,aresample=44100,highpass=f=1100,volume=0.42,afade=t=in:st=0:d=0.08,afade=t=out:st=0.60:d=0.50,adelay=1870|1870[a_aura]",

        # 6. FINAL X-SLASH HITSTOP CLIMAX (f74 = 2430ms): huge cinematic sub-drop boom + shimmering blade ring-out!
        "aevalsrc='0.98*exp(-4.5*t)*sin(2*PI*(30+110*exp(-12*t))*t)+0.32*exp(-7.5*t)*(sin(2*PI*2200*t)+0.65*sin(2*PI*3580*t)+0.45*sin(2*PI*4910*t))':s=44100:d=0.60,"
        "volume=1.20,adelay=2420|2420[a_fin_boom]",
        "[3:a]atrim=0:0.25,asetpts=PTS-STARTPTS,asetrate=44100*0.82,aresample=44100,bass=g=9,volume=1.15,adelay=2420|2420[a_fin_hit]",

        # Mix all 17 clean stereo stems with soft limiting
        "[a_drone][a_w1][a_w2][a_leap][a_dodge][a_cleave_sub][a_cleave_hit]"
        "[a_s1w][a_s1m][a_s2w][a_s2m][a_s3w][a_s3m][a_s4w][a_s4m][a_aura][a_fin_boom][a_fin_hit]"
        "amix=inputs=18:duration=longest:dropout_transition=0:normalize=0,"
        "atrim=0:3.0,afade=t=out:st=2.84:d=0.16,alimiter=limit=0.92[aout]",
    ])

    cmd = [
        str(FFMPEG), "-y",
        "-framerate", "30",
        "-i", str(FRAMES_DIR / "frame_%03d.png"),
        "-i", str(sfx_whoosh),
        "-i", str(sfx_glitter),
        "-i", str(sfx_hit),
        "-filter_complex", filter_complex,
        "-map", "[vout]",
        "-map", "[aout]",
        "-c:v", "libx264",
        "-profile:v", "high",
        "-crf", "16",
        "-preset", "slow",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-b:a", "192k",
        "-ar", "44100",
        "-ac", "2",
        "-movflags", "+faststart",
        "-metadata", "title=[AOV Fan-Made] Murad vs Nakroth - Vo Anh Dao 3D Action",
        "-metadata", "comment=Non-commercial AOV Fan-Made 3D Mocap Action Demo",
        "-t", "3.0",
        str(OUT_VIDEO),
    ]
    print("[Assemble] Re-encoding 1920x1080 @ 30fps MP4 with clean cinematic sword/sub-bass SFX...")
    subprocess.run(cmd, check=True)
    size_mb = OUT_VIDEO.stat().st_size / (1024 * 1024)
    print(f"[Assemble] SUCCESS -> {OUT_VIDEO} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    assemble()
