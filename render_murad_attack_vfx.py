"""
Render Murad Attack sequence with blade tip tracking and dynamic camera in Blender.
Outputs frames and blade trail coordinate data for cinematic VFX compositing.
"""

import json
import math
import sys
from pathlib import Path

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector

OUT_DIR = Path("c:/projects/aovfilmfactory/episodes/test_vfx")
FRAMES_DIR = OUT_DIR / "frames"
FRAMES_DIR.mkdir(parents=True, exist_ok=True)

# 1. Reset scene and import rigged Murad
bpy.ops.wm.read_factory_settings(use_empty=True)
glb_path = "c:/projects/aovfilmfactory/characters/murad/murad_rigged.glb"
bpy.ops.import_scene.gltf(filepath=glb_path)

arm = next(o for o in bpy.context.scene.objects if o.type == "ARMATURE")
mesh_obj = next(o for o in bpy.context.scene.objects if o.type == "MESH")

# Find Attack action
act = next(a for a in bpy.data.actions if "Attack" in a.name)
arm.animation_data_create()
arm.animation_data.action = act

# 2. Render settings (Workbench fast crisp render)
scene = bpy.context.scene
scene.render.engine = "BLENDER_WORKBENCH"
scene.display.shading.light = "STUDIO"
scene.display.shading.color_type = "TEXTURE"
scene.render.resolution_x = 1280
scene.render.resolution_y = 720
scene.render.film_transparent = False

# Cinematic desert dark ambient
bpy.data.worlds.new("w")
scene.world = bpy.data.worlds["w"]
scene.world.color = (0.06, 0.05, 0.05)

# 3. Add ground shadow plane for physical grounding
bpy.ops.mesh.primitive_plane_add(size=10, location=(0, 0, -0.5))
ground = bpy.context.active_object
ground.name = "DesertGround"

# 4. Cinematic low-angle action camera
cam_data = bpy.data.cameras.new("ActionCam")
cam_data.lens = 45.0  # cinematic focal length
cam = bpy.data.objects.new("ActionCam", cam_data)
scene.collection.objects.link(cam)
scene.camera = cam

# Camera position: dynamic 65-degree three-quarter profile showing full body, legs, and forward lunge
cam.location = Vector((2.7, -0.9, 0.15))
target = Vector((0.0, -0.25, -0.15))
direction = target - cam.location
cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()

# 5. Render frames 1 to 36 and track blade tip
trail_points = []
total_frames = 36

print(f"Rendering {total_frames} frames of Murad Attack with blade tracking...")

for f in range(1, total_frames + 1):
    scene.frame_set(f)
    bpy.context.view_layer.update()
    
    # Track blade tip and hilt in 3D world space
    tip_world = None
    hilt_world = None
    if "Weapon.R" in arm.pose.bones:
        wb = arm.pose.bones["Weapon.R"]
        tip_world = arm.matrix_world @ wb.tail
        hilt_world = arm.matrix_world @ wb.head
    elif "Hand.R" in arm.pose.bones:
        wb = arm.pose.bones["Hand.R"]
        tip_world = arm.matrix_world @ wb.tail
        hilt_world = arm.matrix_world @ wb.head
        
    tip_screen = None
    hilt_screen = None
    if tip_world and hilt_world:
        coord_tip = world_to_camera_view(scene, cam, tip_world)
        coord_hilt = world_to_camera_view(scene, cam, hilt_world)
        tip_screen = [round(coord_tip.x * 1280, 1), round((1.0 - coord_tip.y) * 720, 1)]
        hilt_screen = [round(coord_hilt.x * 1280, 1), round((1.0 - coord_hilt.y) * 720, 1)]

    trail_points.append({
        "frame": f,
        "tip": tip_screen,
        "hilt": hilt_screen
    })
    
    scene.render.filepath = str(FRAMES_DIR / f"frame_{f:03d}.png")
    bpy.ops.render.render(write_still=True)
    if f % 9 == 0 or f == total_frames:
        print(f"  Frame {f}/{total_frames} rendered.")

# Save tracking data
(OUT_DIR / "blade_trail.json").write_text(json.dumps(trail_points, indent=2), encoding="utf-8")
print("Blender rendering complete! Data saved to blade_trail.json")
