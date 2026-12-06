"""
Generate 3D .GLB models for Murad and Nakroth using Stability AI Stable Fast 3D
"""

import os
from pathlib import Path
import shutil
from gradio_client import Client, handle_file
from dotenv import load_dotenv

load_dotenv("c:/projects/aovfilmfactory/.env")
hf_token = os.getenv("HF_TOKEN")

CHARS_DIR = Path("c:/projects/aovfilmfactory/characters")

MODELS = [
    {
        "name": "Murad",
        "input_image": CHARS_DIR / "murad_fullbody.jpg",
        "output_glb": CHARS_DIR / "murad.glb"
    },
    {
        "name": "Nakroth",
        "input_image": CHARS_DIR / "nakroth_fullbody.jpg",
        "output_glb": CHARS_DIR / "nakroth.glb"
    }
]

print("Connecting to Stability AI Stable Fast 3D Space...")
client = Client("stabilityai/stable-fast-3d", token=hf_token)

for item in MODELS:
    name = item["name"]
    img_path = item["input_image"]
    out_glb = item["output_glb"]

    print(f"\n--- Generating 3D GLB for {name} ---")
    print(f"Input image: {img_path.name}")

    # Call /run_button endpoint
    result = client.predict(
        input_image=handle_file(str(img_path)),
        foreground_ratio=0.88,
        remesh_option="None",
        vertex_count=-1,
        texture_size=1024,
        api_name="/run_button"
    )

    # Result returns (preview_bg_remove, 3d_model_glb_path)
    preview_img, glb_path = result
    print(f"3D Model generated at: {glb_path}")

    # Copy to characters directory
    shutil.copy(glb_path, str(out_glb))
    print(f"✅ Successfully saved: {out_glb.name} ({out_glb.stat().st_size} bytes)")

print("\n🎉 ALL 3D GLB MODELS GENERATED SUCCESSFULLY!")
