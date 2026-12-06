"""
Automated batch video generator for AOV Film Factory scenes using Hugging Face ZeroGPU
"""

from gradio_client import Client, handle_file
from pathlib import Path
import shutil
import time

EPISODE_DIR = Path("c:/projects/aovfilmfactory/episodes/pilot_murad_vs_nakroth")

TASKS = [
    {
        "input_image": EPISODE_DIR / "scene_02_murad.jpg",
        "output_video": EPISODE_DIR / "action_02_murad.mp4",
        "prompt": "Murad grips his glowing golden sand blade, his amber eyes narrowing with intense battle focus, sandstorm wind whipping his hood and scarf, sand particles swirling, realistic cinematic action.",
    },
    {
        "input_image": EPISODE_DIR / "scene_03_nakroth.jpg",
        "output_video": EPISODE_DIR / "action_03_nakroth.mp4",
        "prompt": "Nakroth raises his menacing curved soul scythe, glowing purple violet lightning crackling along the blade, ominous dark mist billowing, head turning aggressively, movie villain combat stance.",
    }
]

print("Connecting to Hugging Face LTX-Video API...")
client = Client("Lightricks/ltx-video-distilled")

for task in TASKS:
    img_path = task["input_image"]
    out_path = task["output_video"]
    if out_path.exists():
        print(f"Skipping {out_path.name} (already exists)")
        continue

    print(f"Generating action video for {img_path.name}...")
    res = client.predict(
        prompt=task["prompt"],
        negative_prompt="worst quality, inconsistent motion, blurry, jittery, distorted",
        input_image_filepath=handle_file(str(img_path)),
        input_video_filepath=None,
        height_ui=512,
        width_ui=704,
        mode="image-to-video",
        duration_ui=2.5,
        ui_frames_to_use=9,
        seed_ui=42,
        randomize_seed=True,
        ui_guidance_scale=1.0,
        improve_texture_flag=True,
        api_name="/image_to_video"
    )

    temp_video = res[0]["video"] if isinstance(res[0], dict) else res[0]
    shutil.copy(temp_video, str(out_path))
    print(f"Saved: {out_path.name} ({out_path.stat().st_size} bytes)")
    time.sleep(2)

print("All action video clips successfully generated!")
