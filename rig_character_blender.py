"""
Blender auto-rigging + animation for AOV Film Factory characters.

Run headless:
  blender --background --python rig_character_blender.py -- <char_id>

Pipeline:
  1. Import characters/<id>/<id>.glb (TRELLIS mesh, static).
  2. Map 2D joints from skeleton.json into the mesh's 3D space using the
     foreground bbox of the source image (characters/<id>/fg_bbox.json).
  3. Build a humanoid armature (hips/spine/neck/head/arms/legs).
  4. Skin with our own nearest-bone-segment weights (robust on dirty AI meshes,
     where Blender's automatic bone-heat usually fails).
  5. Generate actions via AnimationHarness (Idle, Run, Attack) with automatic
     leg adduction to prevent bowlegged splaying ("dạng háng").
  6. Export characters/<id>/<id>_rigged.glb with skin + animations.
"""

import json
import math
import sys
from pathlib import Path

# Add tools directory to path for reusable harness
TOOLS_DIR = Path("c:/projects/aovfilmfactory/tools")
if str(TOOLS_DIR) not in sys.path:
    sys.path.append(str(TOOLS_DIR))
from animation_harness import AnimationHarness

import bpy
import bmesh
import numpy as np
from mathutils import Matrix, Quaternion, Vector

ROOT = Path("c:/projects/aovfilmfactory/characters")
argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
CHAR = argv[0] if argv else "murad"
CHAR_DIR = ROOT / CHAR

# ---------------------------------------------------------------- scene setup
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=str(CHAR_DIR / f"{CHAR}.glb"))

mesh_obj = next(o for o in bpy.context.scene.objects if o.type == "MESH")
# bake any parent/import transforms into the mesh so vertex coords == world coords
bpy.context.view_layer.objects.active = mesh_obj
mesh_obj.select_set(True)
if mesh_obj.parent:
    mw = mesh_obj.matrix_world.copy()
    mesh_obj.parent = None
    mesh_obj.matrix_world = mw
bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
mesh_obj.name = f"{CHAR}_Mesh"

mesh = mesh_obj.data
n = len(mesh.vertices)
co = np.empty(n * 3, dtype=np.float32)
mesh.vertices.foreach_get("co", co)
co = co.reshape(n, 3)
mn, mx = co.min(axis=0), co.max(axis=0)
print("MESH bbox (blender space)", mn, mx)
mesh_h = mx[2] - mn[2]
mesh_cx = (mn[0] + mx[0]) / 2

# --------------------------------------------------------- 2D -> 3D joint map
skel = json.loads((CHAR_DIR / "skeleton.json").read_text(encoding="utf-8"))
jn = skel["joints_normalized"]
img_w, img_h = skel["image_size"]["width"], skel["image_size"]["height"]
bbox = json.loads((CHAR_DIR / "fg_bbox.json").read_text(encoding="utf-8"))
# bbox in normalized image coords of the ORIGINAL fullbody image
bx0, by0, bx1, by1 = bbox["x0"], bbox["y0"], bbox["x1"], bbox["y1"]
bbox_h_px = (by1 - by0) * img_h
bbox_cx = (bx0 + bx1) / 2


def joint3d(name):
    nx, ny = jn[name]
    x = mesh_cx + (nx - bbox_cx) * img_w / bbox_h_px * mesh_h
    z = mn[2] + (by1 - ny) * img_h / bbox_h_px * mesh_h
    band = np.abs(co[:, 2] - z) < mesh_h * 0.02
    y = float(co[band, 1].mean()) if band.any() else float((mn[1] + mx[1]) / 2)
    return Vector((x, y, z))


J = {k: joint3d(k) for k in jn}
# optional blade tips (normalized image coords) -> weapon bones so swords stay rigid
for _k, _v in skel.get("weapon_tips", {}).items():
    jn[_k] = _v
    J[_k] = joint3d(_k)
print("JOINTS", {k: tuple(round(c, 3) for c in v) for k, v in J.items()})

# symmetric-ish helpers
mid_hip = J["mid_hip"]
neck = J["neck"]
spine_mid = (mid_hip + neck) / 2
head_top = Vector((neck.x, neck.y, mx[2]))
down = Vector((0, 0, -1))


def extend(a, b, f):
    return b + (b - a) * f


# bone table: name -> (head, tail, parent)
BONES = {
    "Hips": (mid_hip, spine_mid, None),
    "Spine": (spine_mid, neck, "Hips"),
    "Neck": (neck, J["nose"], "Spine"),
    "Head": (J["nose"], head_top, "Neck"),
}
for side, S in (("R", "r"), ("L", "l")):
    BONES[f"UpperArm.{side}"] = (J[f"{S}_shoulder"], J[f"{S}_elbow"], "Spine")
    BONES[f"LowerArm.{side}"] = (J[f"{S}_elbow"], J[f"{S}_wrist"], f"UpperArm.{side}")
    BONES[f"Hand.{side}"] = (J[f"{S}_wrist"], extend(J[f"{S}_elbow"], J[f"{S}_wrist"], 0.45), f"LowerArm.{side}")
    BONES[f"UpperLeg.{side}"] = (J[f"{S}_hip"], J[f"{S}_knee"], "Hips")
    BONES[f"LowerLeg.{side}"] = (J[f"{S}_knee"], J[f"{S}_ankle"], f"UpperLeg.{side}")
    foot_tip = J[f"{S}_ankle"] + Vector((0, -mesh_h * 0.06, 0))
    foot_tip.z = mn[2] + mesh_h * 0.01
    BONES[f"Foot.{side}"] = (J[f"{S}_ankle"], foot_tip, f"LowerLeg.{side}")
for side, S in (("R", "r"), ("L", "l")):
    if f"{S}_blade_tip" in J:
        BONES[f"Weapon.{side}"] = (J[f"{S}_wrist"], J[f"{S}_blade_tip"], f"Hand.{side}")
# parent shoulder bones start at the neck so the shoulder girdle is covered
BONES["Clav.R"] = (neck, J["r_shoulder"], "Spine")
BONES["Clav.L"] = (neck, J["l_shoulder"], "Spine")
BONES["UpperArm.R"] = (BONES["UpperArm.R"][0], BONES["UpperArm.R"][1], "Clav.R")
BONES["UpperArm.L"] = (BONES["UpperArm.L"][0], BONES["UpperArm.L"][1], "Clav.L")

# ---------------------------------------------------------------- armature
bpy.ops.object.mode_set(mode="OBJECT")
arm_data = bpy.data.armatures.new(f"{CHAR}_Armature")
arm_obj = bpy.data.objects.new(f"{CHAR}_Rig", arm_data)
bpy.context.scene.collection.objects.link(arm_obj)
bpy.context.view_layer.objects.active = arm_obj
arm_obj.select_set(True)
bpy.ops.object.mode_set(mode="EDIT")
ebones = {}
order = ["Hips", "Spine", "Neck", "Head", "Clav.R", "Clav.L"]
order += [b for b in BONES if b not in order]
for name in order:
    h, t, parent = BONES[name]
    eb = arm_data.edit_bones.new(name)
    eb.head, eb.tail = h, t
    if (t - h).length < 1e-4:
        eb.tail = h + Vector((0, 0, 0.02))
    ebones[name] = eb
for name in order:
    p = BONES[name][2]
    if p:
        ebones[name].parent = ebones[p]
bpy.ops.object.mode_set(mode="OBJECT")

# ------------------------------------------------------- custom skin weights
seg = {name: (np.array(BONES[name][0]), np.array(BONES[name][1])) for name in BONES}
names = list(seg)
dist = np.empty((n, len(names)), dtype=np.float32)
for i, nm in enumerate(names):
    a, b = seg[nm]
    ab = b - a
    t = np.clip(((co - a) @ ab) / max(float(ab @ ab), 1e-9), 0.0, 1.0)
    closest = a + t[:, None] * ab
    dist[:, i] = np.linalg.norm(co - closest, axis=1)

# clavicles/hips carry little skin so the shoulders and pelvis don't pop
dist[:, names.index("Clav.R")] *= 1.8
dist[:, names.index("Clav.L")] *= 1.8
for _w in ("Weapon.R", "Weapon.L"):
    if _w in names:
        _i = names.index(_w)
        dist[dist[:, _i] > 0.035, _i] = 1e3  # only true blade vertices follow the weapon bone
W = 1.0 / (dist + 0.004) ** 4
keep = 3
idx_sorted = np.argsort(-W, axis=1)[:, :keep]
mask = np.zeros_like(W)
np.put_along_axis(mask, idx_sorted, 1.0, axis=1)
W *= mask
W /= W.sum(axis=1, keepdims=True)

for nm in names:
    mesh_obj.vertex_groups.new(name=nm)
groups = [mesh_obj.vertex_groups[nm] for nm in names]
for vi in range(n):
    for k in idx_sorted[vi]:
        w = float(W[vi, k])
        if w > 0.01:
            groups[k].add([vi], w, "REPLACE")

mesh_obj.parent = arm_obj
mod = mesh_obj.modifiers.new("Armature", "ARMATURE")
mod.object = arm_obj

# --------------------------------------------------------------- animations (via AnimationHarness)
bpy.context.view_layer.objects.active = arm_obj
bpy.ops.object.mode_set(mode="POSE")
for p in arm_obj.pose.bones:
    p.rotation_mode = "QUATERNION"

harness = AnimationHarness(arm_obj, mesh_h, joints_3d=J)
harness.build_idle_action(bpy.data, name="Idle")
harness.build_run_action(bpy.data, name="Run", has_weapons=True)
harness.build_attack_action(bpy.data, name="Attack")
harness.push_to_nla_and_finalize(bpy.ops, bpy.context)

# ------------------------------------------------------------------- export
out = CHAR_DIR / f"{CHAR}_rigged.glb"
bpy.ops.export_scene.gltf(
    filepath=str(out),
    export_format="GLB",
    export_animations=True,
    export_animation_mode="NLA_TRACKS",
    export_skins=True,
    export_apply=False,
    export_yup=True,
)
print("EXPORTED", out, out.stat().st_size, "bytes")
