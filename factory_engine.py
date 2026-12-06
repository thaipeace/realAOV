"""
AOV Film Factory Engine
Automates the production of cinematic AOV Live-Action video clips using HaizFlow's runtime & assets.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import subprocess
from pathlib import Path
import edge_tts

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s: %(message)s")
logger = logging.getLogger("AOVFilmFactory")

WORKSPACE_DIR = Path("c:/projects/aovfilmfactory")
HAIZFLOW_DIR = Path("c:/projects/HaizFlow-main")
FFMPEG_BIN = HAIZFLOW_DIR / "runtime" / "bin" / "ffmpeg.exe"
FFPROBE_BIN = HAIZFLOW_DIR / "runtime" / "bin" / "ffprobe.exe"


def get_audio_duration(file_path: Path) -> float:
    """Return duration of audio file in seconds via ffprobe."""
    cmd = [
        str(FFPROBE_BIN),
        "-i", str(file_path),
        "-show_entries", "format=duration",
        "-v", "quiet",
        "-of", "csv=p=0"
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return float(res.stdout.strip())


def _sanitize_offset(val: str, unit: str) -> str:
    val = str(val).strip()
    if not val:
        return f"+0{unit}"
    if not val.startswith(("+", "-")):
        val = f"+{val}"
    if not val.endswith(unit):
        val = f"{val}{unit}"
    return val


async def synthesize_speech(text: str, voice: str, rate: str, pitch: str, output_path: Path):
    """Generate audio via Edge-TTS."""
    clean_rate = _sanitize_offset(rate, "%")
    clean_pitch = _sanitize_offset(pitch, "Hz")
    communicate = edge_tts.Communicate(text, voice, rate=clean_rate, pitch=clean_pitch)
    await communicate.save(str(output_path))
    logger.info(f"Generated speech: {output_path.name} -> '{text[:30]}...'")


def render_scene_clip(
    image_path: Path | None,
    video_path: Path | None,
    audio_path: Path,
    sfx_path: Path | None,
    sfx_delay_ms: int,
    motion: str,
    duration: float,
    output_clip_path: Path,
    fps: int = 30,
    width: int = 1920,
    height: int = 1080
):
    """Render a single scene clip with either real action video or Ken Burns motion."""
    # If real video action clip is provided, use it directly!
    if video_path and video_path.exists():
        vf = f"scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height}"
        cmd = [
            str(FFMPEG_BIN), "-y",
            "-stream_loop", "-1", "-i", str(video_path),
            "-i", str(audio_path),
        ]
        has_sfx = sfx_path and sfx_path.exists()
        if has_sfx:
            cmd.extend(["-i", str(sfx_path)])
            filter_complex = (
                f"[0:v]{vf}[v];"
                f"[2:a]adelay={int(sfx_delay_ms)}|{int(sfx_delay_ms)},volume=0.85[sfx];"
                f"[1:a][sfx]amix=inputs=2:duration=first:dropout_transition=2[a]"
            )
            cmd.extend([
                "-filter_complex", filter_complex,
                "-map", "[v]",
                "-map", "[a]",
            ])
        else:
            cmd.extend([
                "-vf", vf,
                "-map", "0:v",
                "-map", "1:a",
            ])
        cmd.extend([
            "-t", f"{duration:.3f}",
            "-c:v", "libx264",
            "-preset", "faster",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac",
            "-b:a", "192k",
            str(output_clip_path)
        ])
        logger.info(f"Rendering ACTION VIDEO clip {output_clip_path.name} from {video_path.name} (duration: {duration:.2f}s)...")
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        return

    # Fallback to Ken Burns on static image
    total_frames = int(duration * fps)
    if motion == "zoom_in":
        vf = (
            f"scale=8000x4500,"
            f"zoompan=z='min(zoom+0.0012,1.2)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
            f"d={total_frames}:s={width}x{height}:fps={fps}"
        )
    elif motion == "zoom_out":
        vf = (
            f"scale=8000x4500,"
            f"zoompan=z='if(lte(zoom,1.0),1.2,max(1.001,zoom-0.0012))':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
            f"d={total_frames}:s={width}x{height}:fps={fps}"
        )
    elif motion == "zoom_in_fast":
        vf = (
            f"scale=8000x4500,"
            f"zoompan=z='min(zoom+0.0025,1.25)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
            f"d={total_frames}:s={width}x{height}:fps={fps}"
        )
    else:  # pan_left_to_right
        vf = (
            f"scale=8000x4500,"
            f"zoompan=z=1.15:x='if(lte(on,-1),(iw-iw/zoom)/2,x+2)':y='ih/2-(ih/zoom/2)':"
            f"d={total_frames}:s={width}x{height}:fps={fps}"
        )

    cmd = [
        str(FFMPEG_BIN), "-y",
        "-loop", "1", "-i", str(image_path),
        "-i", str(audio_path),
    ]

    has_sfx = sfx_path and sfx_path.exists()
    if has_sfx:
        cmd.extend(["-i", str(sfx_path)])
        filter_complex = (
            f"[0:v]{vf}[v];"
            f"[2:a]adelay={int(sfx_delay_ms)}|{int(sfx_delay_ms)},volume=0.85[sfx];"
            f"[1:a][sfx]amix=inputs=2:duration=first:dropout_transition=2[a]"
        )
        cmd.extend([
            "-filter_complex", filter_complex,
            "-map", "[v]",
            "-map", "[a]",
        ])
    else:
        cmd.extend([
            "-vf", vf,
            "-map", "0:v",
            "-map", "1:a",
        ])

    cmd.extend([
        "-t", f"{duration:.3f}",
        "-c:v", "libx264",
        "-preset", "faster",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-b:a", "192k",
        str(output_clip_path)
    ])

    logger.info(f"Rendering Ken Burns clip {output_clip_path.name} (duration: {duration:.2f}s)...")
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def assemble_final_video(
    scene_clips: list[Path],
    bgm_path: Path,
    bgm_volume: float,
    output_video_path: Path
):
    """Concatenate scene clips and mix background music with end fadeout."""
    # Write concat list
    concat_list_file = output_video_path.parent / "concat_list.txt"
    with open(concat_list_file, "w", encoding="utf-8") as f:
        for clip in scene_clips:
            # Escape path for ffmpeg concat
            norm_path = str(clip.resolve()).replace("\\", "/")
            f.write(f"file '{norm_path}'\n")

    # Get total video duration
    total_duration = sum(get_audio_duration(c) for c in scene_clips)
    fade_start = max(0.0, total_duration - 2.5)

    cmd = [
        str(FFMPEG_BIN), "-y",
        "-f", "concat", "-safe", "0", "-i", str(concat_list_file),
        "-stream_loop", "-1", "-i", str(bgm_path),
        "-filter_complex",
        f"[1:a]volume={bgm_volume},afade=t=out:st={fade_start:.2f}:d=2.5[bgm];"
        f"[0:a][bgm]amix=inputs=2:duration=first:dropout_transition=2[a]",
        "-map", "0:v",
        "-map", "[a]",
        "-t", f"{total_duration:.2f}",
        "-c:v", "copy",
        "-c:a", "aac",
        "-b:a", "256k",
        str(output_video_path)
    ]

    logger.info(f"Assembling final movie: {output_video_path} (Total: {total_duration:.2f}s)...")
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    if concat_list_file.exists():
        concat_list_file.unlink()


async def run_factory(episode_path: Path):
    # Enforce copyright and safety compliance check
    import sys
    compliance_script_dir = WORKSPACE_DIR / ".agents" / "skills" / "aov-copyright-guard" / "scripts"
    if str(compliance_script_dir) not in sys.path:
        sys.path.insert(0, str(compliance_script_dir))
    try:
        from verify_compliance import check_episode
        report = check_episode(episode_path)
        if report["status"] == "FAIL":
            logger.error(f"❌ Copyright Compliance Check FAILED: {report['errors']}")
            raise RuntimeError(f"Episode failed copyright constraints: {report['errors']}")
        logger.info("🛡️ Copyright & safety constraints PASSED. Proceeding to render.")
    except ImportError:
        logger.warning("Could not load verify_compliance module. Skipping pre-flight check.")

    with open(episode_path, "r", encoding="utf-8") as f:
        ep_data = json.load(f)

    ep_dir = episode_path.parent
    temp_dir = ep_dir / "temp_render"
    temp_dir.mkdir(exist_ok=True)
    out_dir = WORKSPACE_DIR / "output"
    out_dir.mkdir(exist_ok=True)

    bgm_file = WORKSPACE_DIR / ep_data.get("bgm", "")
    bgm_volume = float(ep_data.get("bgm_volume", 0.2))

    scene_clips = []

    for scene in ep_data["scenes"]:
        idx = scene["index"]
        text = scene["text"]
        voice_id = scene.get("voice_id", "vi-VN-NamMinhNeural")
        rate = scene.get("rate", "+0%")
        pitch = scene.get("pitch", "+0Hz")
        motion = scene.get("motion", "zoom_in")

        img_file = WORKSPACE_DIR / scene["image"] if scene.get("image") else None
        vid_file = WORKSPACE_DIR / scene["video"] if scene.get("video") else None
        sfx_file = WORKSPACE_DIR / scene.get("sfx", "") if scene.get("sfx") else None
        sfx_delay = int(scene.get("sfx_delay_ms", 300))

        # 1. Synthesize audio
        speech_audio_file = temp_dir / f"scene_{idx:02d}_speech.mp3"
        await synthesize_speech(text, voice_id, rate, pitch, speech_audio_file)

        # 2. Get duration + padding
        speech_duration = get_audio_duration(speech_audio_file)
        scene_duration = max(speech_duration + 1.2, 4.0)

        # 3. Render scene clip
        clip_file = temp_dir / f"scene_{idx:02d}_clip.mp4"
        render_scene_clip(
            image_path=img_file,
            video_path=vid_file,
            audio_path=speech_audio_file,
            sfx_path=sfx_file,
            sfx_delay_ms=sfx_delay,
            motion=motion,
            duration=scene_duration,
            output_clip_path=clip_file
        )
        scene_clips.append(clip_file)

    # 4. Assemble final video
    final_video_name = f"{ep_data['episode_id']}_final.mp4"
    final_video_path = out_dir / final_video_name
    assemble_final_video(scene_clips, bgm_file, bgm_volume, final_video_path)

    logger.info(f"🎉 SUCCESFULLY PRODUCED AOV FILM: {final_video_path}")
    return final_video_path


if __name__ == "__main__":
    ep_file = WORKSPACE_DIR / "episodes" / "pilot_murad_vs_nakroth" / "episode.json"
    asyncio.run(run_factory(ep_file))
