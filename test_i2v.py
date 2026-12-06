"""
Test script for automated Image-to-Video generation using Hugging Face ZeroGPU (100% Free)
"""

from gradio_client import Client, handle_file
from pathlib import Path

image_path = Path("c:/projects/aovfilmfactory/episodes/pilot_murad_vs_nakroth/scene_01_clash.jpg")

print("Connecting to Hugging Face LTX-Video Space...")
client = Client("Lightricks/ltx-video-distilled")

prompt = "Epic cinematic fight scene. The two fantasy warriors clash their glowing blades aggressively, violent sparks flying, cloaks billowing in the desert wind, realistic action movie combat."
negative_prompt = "worst quality, inconsistent motion, blurry, jittery, distorted, morphing"

print(f"Submitting image-to-video job for: {image_path.name}...")
result = client.predict(
    prompt=prompt,
    negative_prompt=negative_prompt,
    input_image_filepath=handle_file(str(image_path)),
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

print("Result received:", result)
video_file = result[0]["video"] if isinstance(result[0], dict) else result[0]
print(f"Generated action video at: {video_file}")
