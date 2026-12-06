"""
Generate Nakroth action video via CogVideoX Space
"""

from gradio_client import Client, handle_file
from pathlib import Path
import shutil

img_path = Path("c:/projects/aovfilmfactory/episodes/pilot_murad_vs_nakroth/scene_03_nakroth.jpg")
out_path = Path("c:/projects/aovfilmfactory/episodes/pilot_murad_vs_nakroth/action_03_nakroth.mp4")

print("Connecting to CogVideoX Space...")
client = Client("zai-org/CogVideoX-5B-Space")

prompt = "Nakroth raises his menacing curved soul scythe, glowing purple violet lightning crackling along the blade, ominous dark mist billowing, head turning aggressively, movie villain combat stance, 4k cinematic."

print(f"Generating video for {img_path.name}...")
result = client.predict(
    prompt=prompt,
    image_input=handle_file(str(img_path)),
    video_input=None,
    video_strength=0.8,
    seed_value=-1,
    scale_status=False,
    rife_status=False,
    api_name="/generate"
)

print("Result:", result)
generated_video = result[0]["video"] if isinstance(result[0], dict) else result[0]
shutil.copy(generated_video, str(out_path))
print(f"Saved Nakroth video to: {out_path} ({out_path.stat().st_size} bytes)")
