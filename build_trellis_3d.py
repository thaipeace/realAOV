"""
Microsoft TRELLIS.2 Image-to-3D Generator for AOV Film Factory
Converts 2D Full-body character concepts into authentic, high-resolution 3D polygonal meshes (.glb).
Features:
- Full 360-degree organic geometry (no 2.5D planar boxes)
- PBR material and texture baking (1024x1024 to 2048x2048)
- Up to 100,000 - 300,000 polygon decimation for smooth rendering and physics simulation
"""

import os
import sys
import shutil
import glob
from pathlib import Path
from gradio_client import Client, handle_file

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

WORKSPACE = Path("c:/projects/aovfilmfactory")
CHARS_DIR = WORKSPACE / "characters"

# Load Hugging Face tokens from .env (supports HF_TOKEN, HF_TOKEN_2, etc.)
def get_hf_tokens() -> list[str]:
    tokens = []
    for k in ["HF_TOKEN", "HF_TOKEN_1", "HF_TOKEN_2"]:
        val = os.getenv(k)
        if val and val not in tokens:
            tokens.append(val)
    env_path = WORKSPACE / ".env"
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k, v = k.strip(), v.strip()
            if k in ["HF_TOKEN", "HF_TOKEN_1", "HF_TOKEN_2"] and v:
                if v not in tokens:
                    tokens.append(v)
    return tokens


def generate_real_3d_model(char_id: str, decimation_target: int = 100000, texture_size: int = 1024):
    char_dir = CHARS_DIR / char_id
    img_path = char_dir / "fullbody.jpg"
    out_glb_path = char_dir / f"{char_id}.glb"

    if not img_path.exists():
        raise FileNotFoundError(f"Input image not found: {img_path}")

    tokens = get_hf_tokens()
    if not tokens:
        raise SystemExit("No HF_TOKEN found in .env or environment")

    print(f"\n========================================================")
    print(f"🚀 Generating Real 3D Mesh for: {char_id.upper()}")
    print(f"Input: {img_path}")
    print(f"Target Polygons: {decimation_target} | Texture: {texture_size}x{texture_size}")
    print(f"Available Tokens: {len(tokens)}")
    print(f"========================================================")

    last_err = None
    for idx, token in enumerate(tokens, 1):
        print(f"\n[Duo-Runner: Using Token #{idx} ({token[:10]}...)]")
        try:
            print("Connecting to Microsoft TRELLIS.2 Space on ZeroGPU...")
            client = Client("microsoft/TRELLIS.2", token=token)

            print("1/3 Preprocessing image (background removal & centering)...")
            prep_img = client.predict(input=handle_file(str(img_path)), api_name="/preprocess_image")

            print("2/3 Generating 3D volumetric latent representation (image_to_3d)...")
            client.predict(
                image=handle_file(prep_img),
                seed=42,
                resolution="1024",
                ss_guidance_strength=7.5,
                ss_guidance_rescale=0.7,
                ss_sampling_steps=12,
                ss_rescale_t=5.0,
                shape_slat_guidance_strength=7.5,
                shape_slat_guidance_rescale=0.5,
                shape_slat_sampling_steps=12,
                shape_slat_rescale_t=3.0,
                tex_slat_guidance_strength=1.0,
                tex_slat_guidance_rescale=0.0,
                tex_slat_sampling_steps=12,
                tex_slat_rescale_t=3.0,
                api_name="/image_to_3d"
            )

            print("3/3 Extracting and baking full 3D polygonal GLB mesh...")
            glb_result = client.predict(
                decimation_target=decimation_target,
                texture_size=texture_size,
                api_name="/extract_glb"
            )

            extracted_glb, download_glb = glb_result
            result_file = download_glb or extracted_glb

            shutil.copy(result_file, out_glb_path)
            file_size = out_glb_path.stat().st_size
            print(f"SUCCESS: Real 3D GLB saved to {out_glb_path} ({file_size} bytes)")
            return out_glb_path

        except Exception as e:
            err_msg = str(e)
            print(f"❌ Error with Token #{idx}: {err_msg[:250]}")
            if "quota" in err_msg.lower() or "exceeded" in err_msg.lower():
                print(f"⚠️ Token #{idx} is out of ZeroGPU quota. Failing over to next token...")
                last_err = e
                continue
            else:
                raise e

    if last_err:
        raise last_err


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "murad"
    generate_real_3d_model(target)

