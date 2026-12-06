"""
Generate Nakroth action video using authenticated Hugging Face ZeroGPU
"""

import os
from pathlib import Path
import shutil
from gradio_client import Client, handle_file
from dotenv import load_dotenv

load_dotenv("c:/projects/aovfilmfactory/.env")
hf_token = os.getenv("HF_TOKEN")

img_path = Path("c:/projects/aovfilmfactory/episodes/pilot_murad_vs_nakroth/scene_03_nakroth.jpg")
out_path = Path("c:/projects/aovfilmfactory/episodes/pilot_murad_vs_nakroth/action_03_nakroth.mp4")

print(f"Connecting to Hugging Face LTX-Video API with token ({hf_token[:8]}...)...")
client = Client("Lightricks/ltx-video-distilled", token=hf_token)

prompt = "Nakroth raises his menacing curved soul scythe, glowing purple violet lightning crackling along the blade, ominous dark mist billowing, head turning aggressively, movie villain combat stance, 4k cinematic."
negative_prompt = "worst quality, inconsistent motion, blurry, jittery, distorted"

print(f"Generating action video for {img_path.name}...")
res = client.predict(
    prompt=prompt,
    negative_prompt=negative_prompt,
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
print(f"Successfully generated Nakroth action video: {out_path.name} ({out_path.stat().st_size} bytes)")
