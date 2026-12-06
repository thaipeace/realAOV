"""Render preview stills from a rigged GLB to verify skinning/animation.
Usage: blender --background --python preview_rigged.py -- <char_id>
"""
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
char = argv[0]
d = Path("c:/projects/aovfilmfactory/characters") / char
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=str(d / f"{char}_rigged.glb"))
arm = next(o for o in bpy.context.scene.objects if o.type == "ARMATURE")
print("ACTIONS:", [a.name for a in bpy.data.actions], [(a.name, tuple(a.frame_range)) for a in bpy.data.actions])

scene = bpy.context.scene
scene.render.engine = "BLENDER_WORKBENCH"
scene.display.shading.light = "STUDIO"
scene.display.shading.color_type = "TEXTURE"
scene.render.resolution_x, scene.render.resolution_y = 600, 800
scene.render.film_transparent = False
bpy.data.worlds.new("w")
scene.world = bpy.data.worlds["w"]
scene.world.color = (0.12, 0.12, 0.15)

cam_data = bpy.data.cameras.new("cam")
cam = bpy.data.objects.new("cam", cam_data)
scene.collection.objects.link(cam)
scene.camera = cam


def shot(action, frame, azim_deg, name):
    act = next(a for a in bpy.data.actions if a.name.startswith(action))
    arm.animation_data_create()
    arm.animation_data.action = act
    scene.frame_set(frame)
    a = math.radians(azim_deg)
    cam.location = Vector((math.sin(a) * 2.2, -math.cos(a) * 2.2, 0.0))
    direction = Vector((0, 0, 0)) - cam.location
    cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    scene.render.filepath = str(d / f"preview_{name}.png")
    bpy.ops.render.render(write_still=True)


shot("Idle", 1, 0, "front_rest")
shot("Run", 1, 0, "run_passing")
shot("Run", 7, 0, "run_front")
shot("Run", 7, 45, "run_threequarter")
shot("Run", 7, 90, "run_side1")
shot("Run", 19, 90, "run_side2")
shot("Attack", 14, 45, "attack_slash")
shot("Attack", 14, 90, "attack_side")

