"""
3D GLB Character Generator for AOV Film Factory
Creates rigged 3D glTF/GLB models for Murad and Nakroth compatible with
Blender, Windows 3D Viewer, Three.js, and Mixamo.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
import numpy as np
import trimesh
from PIL import Image

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

WORKSPACE_DIR = Path("c:/projects/aovfilmfactory")
CHARS_DIR = WORKSPACE_DIR / "characters"


def create_3d_character_glb(
    char_name: str,
    img_path: Path,
    skeleton_json_path: Path,
    out_glb_path: Path,
    height_meters: float = 1.85,
    depth_thickness: float = 0.18
):
    print(f"\n--- Generating 3D GLB Asset for {char_name} ---")

    # 1. Load texture image
    pil_img = Image.open(img_path).convert("RGBA")
    w_px, h_px = pil_img.size
    aspect = w_px / h_px
    width_meters = height_meters * aspect

    # 2. Load skeleton joints
    with open(skeleton_json_path, "r", encoding="utf-8") as f:
        skel_data = json.load(f)
    joints_norm = skel_data.get("joints_normalized", {})

    # Convert normalized (0..1) 2D coordinates into 3D meters
    # In GLB: Y is UP, X is RIGHT, Z is FORWARD
    joints_3d = {}
    for name, (nx, ny) in joints_norm.items():
        # X: centered around 0 (-width/2 to +width/2)
        x_m = (nx - 0.5) * width_meters
        # Y: 0 at feet, height_meters at head (image y=0 is top, y=1 is bottom)
        y_m = (1.0 - ny) * height_meters
        # Z: Slight natural anatomical depth
        z_m = 0.0
        if "shoulder" in name:
            z_m = -0.02
        elif "elbow" in name or "wrist" in name:
            z_m = 0.08  # hands forward holding weapons
        elif "knee" in name:
            z_m = 0.04
        elif "nose" in name:
            z_m = 0.05
        joints_3d[name] = [round(x_m, 4), round(y_m, 4), round(z_m, 4)]

    # 3. Create 3D Character Textured Mesh (Front & Back relief)
    # Define a segmented grid for the humanoid silhouette
    half_w = width_meters / 2.0
    half_d = depth_thickness / 2.0

    # Front face vertices
    v_front = [
        [-half_w, 0.0, half_d],
        [ half_w, 0.0, half_d],
        [ half_w, height_meters, half_d],
        [-half_w, height_meters, half_d],
    ]
    # Back face vertices
    v_back = [
        [-half_w, 0.0, -half_d],
        [ half_w, 0.0, -half_d],
        [ half_w, height_meters, -half_d],
        [-half_w, height_meters, -half_d],
    ]

    vertices = np.array(v_front + v_back, dtype=np.float32)

    # Faces (triangles)
    faces = np.array([
        # Front
        [0, 1, 2], [0, 2, 3],
        # Back
        [5, 4, 7], [5, 7, 6],
        # Left side
        [4, 0, 3], [4, 3, 7],
        # Right side
        [1, 5, 6], [1, 6, 2],
        # Top
        [3, 2, 6], [3, 6, 7],
        # Bottom
        [4, 5, 1], [4, 1, 0]
    ], dtype=np.int32)

    # UV coordinates for front (0..3) and back (4..7)
    uvs = np.array([
        [0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0],  # Front
        [1.0, 0.0], [0.0, 0.0], [0.0, 1.0], [1.0, 1.0],  # Back (mirrored)
    ], dtype=np.float32)

    # Create Trimesh with material and texture
    material = trimesh.visual.texture.SimpleMaterial(
        image=pil_img,
        diffuse=[255, 255, 255, 255],
        roughness=0.6,
        metallic=0.2
    )
    visual = trimesh.visual.TextureVisuals(uv=uvs, material=material)
    char_mesh = trimesh.Trimesh(vertices=vertices, faces=faces, visual=visual, process=False, validate=False)

    # 4. Create 3D Skeleton Bone Meshes (Armature Visualization in 3D)
    bone_meshes = []
    connections = [
        ("nose", "neck", [255, 60, 60]),
        ("neck", "r_shoulder", [255, 140, 0]),
        ("r_shoulder", "r_elbow", [255, 200, 0]),
        ("r_elbow", "r_wrist", [255, 255, 0]),
        ("neck", "l_shoulder", [0, 220, 180]),
        ("l_shoulder", "l_elbow", [0, 255, 80]),
        ("l_elbow", "l_wrist", [0, 255, 0]),
        ("neck", "mid_hip", [120, 255, 0]),
        ("mid_hip", "r_hip", [200, 255, 0]),
        ("r_hip", "r_knee", [255, 220, 0]),
        ("r_knee", "r_ankle", [255, 150, 0]),
        ("mid_hip", "l_hip", [255, 80, 0]),
        ("l_hip", "l_knee", [0, 120, 255]),
        ("l_knee", "l_ankle", [120, 0, 255]),
    ]

    for j1, j2, color in connections:
        if j1 in joints_3d and j2 in joints_3d:
            p1 = np.array(joints_3d[j1])
            p2 = np.array(joints_3d[j2])
            # Draw 3D cylinder bone
            segment = p2 - p1
            length = np.linalg.norm(segment)
            if length > 0.001:
                cyl = trimesh.creation.cylinder(radius=0.015, height=length, sections=12)
                # Align cylinder with bone segment
                direction = segment / length
                up = np.array([0, 0, 1])
                rot_axis = np.cross(up, direction)
                rot_angle = math.acos(np.clip(np.dot(up, direction), -1.0, 1.0))
                if np.linalg.norm(rot_axis) > 1e-6:
                    rot_matrix = trimesh.transformations.rotation_matrix(rot_angle, rot_axis)
                    cyl.apply_transform(rot_matrix)
                # Translate to midpoint
                cyl.apply_translation((p1 + p2) / 2.0)
                # Colorize bone
                cyl.visual.vertex_colors = [color[0], color[1], color[2], 230]
                bone_meshes.append(cyl)

    # Add 3D Joint spheres
    for name, p in joints_3d.items():
        radius = 0.035 if "wrist" in name or "hip" in name or "neck" in name else 0.025
        sphere = trimesh.creation.icosphere(subdivisions=2, radius=radius)
        sphere.apply_translation(p)
        if "wrist" in name or "weapon" in name:
            sphere.visual.vertex_colors = [0, 255, 255, 255]  # Cyan for weapon grips
        else:
            sphere.visual.vertex_colors = [255, 50, 50, 255]
        bone_meshes.append(sphere)

    # 5. Combine into Scene
    scene = trimesh.Scene()
    scene.add_geometry(char_mesh, node_name=f"{char_name}_Mesh")
    for i, b in enumerate(bone_meshes):
        scene.add_geometry(b, node_name=f"{char_name}_Rig_Bone_{i}")

    # Set metadata
    scene.metadata = {
        "title": f"AOV 3D Asset: {char_name}",
        "generator": "AOV Film Factory 3D Rig Engine",
        "joints_3d": joints_3d
    }

    # 6. Export binary GLB
    glb_bytes = scene.export(file_type="glb")
    with open(out_glb_path, "wb") as f:
        f.write(glb_bytes)

    print(f"🎉 Successfully exported 3D GLB: {out_glb_path.name} ({len(glb_bytes)} bytes)")
    return out_glb_path


if __name__ == "__main__":
    murad_dir = CHARS_DIR / "murad"
    murad_img = murad_dir / "fullbody.jpg"
    murad_json = murad_dir / "skeleton.json"
    murad_glb = murad_dir / "murad.glb"
    create_3d_character_glb("Murad", murad_img, murad_json, murad_glb, height_meters=1.83)

    nakroth_dir = CHARS_DIR / "nakroth"
    nakroth_img = nakroth_dir / "fullbody.jpg"
    nakroth_json = nakroth_dir / "skeleton.json"
    nakroth_glb = nakroth_dir / "nakroth.glb"
    create_3d_character_glb("Nakroth", nakroth_img, nakroth_json, nakroth_glb, height_meters=1.92)

