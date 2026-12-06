"""
AOV Film Factory - World-Space 3D Mocap Retargeter & Upgraded Character Rig Loader
-----------------------------------------------------------------------------------
Cross-platform (macOS/Windows/Linux) Blender 4.2+/4.5+ module for:
  1. Loading raw TRELLIS GLB character meshes (Murad, Nakroth, etc.) and building
     a clean, real-world scaled (meters, soles at Z=0) humanoid rig with:
     - 100% rigid weapon skinning (zero stretching/tearing on curved blades/scythes)
     - Strict lateral limb isolation (no inner-thigh cross-pulling)
     - Upgraded metallic/roughness/bump & emissive weapon-edge Cycles/EEVEE shaders
  2. World-space anatomical BVH retargeting from Bandai Namco Research Motion Dataset
     (30 fps studio mocap) with:
     - Exact standing-pose calibration (eliminates A-pose leg splay / "dạng háng")
     - Seamless multi-clip timeline stitching with SLERP cross-fades
     - Speed scaling / slow-mo / hitstop frame mapping
     - Automatic floor contact clamping (no foot sinking)
     - Dual-wield arm clearance & weapon orientation control
"""

import json
import math
from pathlib import Path
import numpy as np
import bpy
import bmesh
from mathutils import Euler, Matrix, Quaternion, Vector

REPO_ROOT = Path(__file__).resolve().parent.parent
CALIB_BVH = REPO_ROOT / "mocap" / "bandai" / "dataset-1_bow_normal_001.bvh"

# Verified world-space bone mapping:
# Both Bandai BVH and AOV character rigs face -Y with +Z up.
# In AOV rigs, +X side is named ".R" and -X side is named ".L".
# In Bandai BVH, +X side is "_L" and -X side is "_R".
BONE_MAP = {
    "Hips": "Hips",
    "Spine": "Chest",       # Captures full torso pitch + combat twist
    "Neck": "Neck",
    "Head": "Head",
    "Clav.R": "Shoulder_L",
    "UpperArm.R": "UpperArm_L",
    "LowerArm.R": "LowerArm_L",
    "Hand.R": "Hand_L",
    "Clav.L": "Shoulder_R",
    "UpperArm.L": "UpperArm_R",
    "LowerArm.L": "LowerArm_R",
    "Hand.L": "Hand_R",
    "UpperLeg.R": "UpperLeg_L",
    "LowerLeg.R": "LowerLeg_L",
    "Foot.R": "Foot_L",
    "UpperLeg.L": "UpperLeg_R",
    "LowerLeg.L": "LowerLeg_R",
    "Foot.L": "Foot_R",
}

HIERARCHY_ORDER = [
    "Hips", "Spine", "Neck", "Head",
    "Clav.R", "UpperArm.R", "LowerArm.R", "Hand.R",
    "Clav.L", "UpperArm.L", "LowerArm.L", "Hand.L",
    "UpperLeg.R", "LowerLeg.R", "Foot.R",
    "UpperLeg.L", "LowerLeg.L", "Foot.L",
]


def _select_only(obj):
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj


def build_upgraded_character(
    char_id: str,
    target_height: float = 1.78,
    name_prefix: str = None,
    weapon_glow_color=(1.0, 0.65, 0.12, 1.0),
    weapon_glow_strength: float = 9.0,
    armor_metallic_boost: float = 0.25,
    armor_roughness_scale: float = 0.72,
):
    """
    Imports characters/<char_id>/<char_id>.glb, fixes weapon skinning to 100% rigid,
    isolates left/right limbs cleanly, scales to target_height (meters) with soles
    at Z=0, and upgrades materials + glowing weapon edges.

    Returns dict:
      arm_obj, mesh_obj, scale, rest_height, bone_rest_world, weapon_verts_r, weapon_verts_l
    """
    prefix = name_prefix or char_id.capitalize()
    char_dir = REPO_ROOT / "characters" / char_id
    glb_path = char_dir / f"{char_id}.glb"

    existing = set(bpy.context.scene.objects)
    bpy.ops.import_scene.gltf(filepath=str(glb_path))
    imported = [o for o in bpy.context.scene.objects if o not in existing]
    mesh_obj = next(o for o in imported if o.type == "MESH")

    # Detach and apply import transforms so vertex coords == raw mesh space
    _select_only(mesh_obj)
    if mesh_obj.parent:
        mw = mesh_obj.matrix_world.copy()
        mesh_obj.parent = None
        mesh_obj.matrix_world = mw
    for o in imported:
        if o != mesh_obj:
            bpy.data.objects.remove(o, do_unlink=True)
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    mesh_obj.name = f"{prefix}_Mesh"

    # Read raw vertices
    mesh = mesh_obj.data
    n = len(mesh.vertices)
    co = np.empty(n * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", co)
    co = co.reshape(n, 3)

    # Normalize scale to target_height (meters) and place soles at Z = 0.0
    mn = co.min(axis=0)
    mx = co.max(axis=0)
    raw_h = float(mx[2] - mn[2])
    raw_cx = float((mn[0] + mx[0]) * 0.5)
    raw_cy = float((mn[1] + mx[1]) * 0.5)

    # Compute exact joint positions in raw mesh space BEFORE scaling
    skel = json.loads((char_dir / "skeleton.json").read_text(encoding="utf-8"))
    jn = skel["joints_normalized"]
    img_w, img_h = skel["image_size"]["width"], skel["image_size"]["height"]
    bbox = json.loads((char_dir / "fg_bbox.json").read_text(encoding="utf-8"))
    bx0, by0, bx1, by1 = bbox["x0"], bbox["y0"], bbox["x1"], bbox["y1"]
    bbox_h_px = (by1 - by0) * img_h
    bbox_cx = (bx0 + bx1) * 0.5

    def joint_raw(jname):
        nx, ny = jn[jname]
        x = raw_cx + (nx - bbox_cx) * img_w / bbox_h_px * raw_h
        z = mn[2] + (by1 - ny) * img_h / bbox_h_px * raw_h
        band = np.abs(co[:, 2] - z) < raw_h * 0.02
        y = float(co[band, 1].mean()) if band.any() else raw_cy
        return Vector((x, y, z))

    J_raw = {k: joint_raw(k) for k in jn}
    for _k, _v in skel.get("weapon_tips", {}).items():
        jn[_k] = _v
        J_raw[_k] = joint_raw(_k)

    # Actual human body height (head top to soles), ignoring weapon tips protruding above head!
    head_mask = np.abs(co[:, 0] - raw_cx) < 0.14
    body_top_z = float(co[head_mask, 2].max())
    body_bot_z = float(mn[2])
    body_raw_h = body_top_z - body_bot_z
    scale = target_height / body_raw_h

    # Transform mesh vertices directly into real-world meters with soles at Z=0, centered X/Y
    def to_meters_vec(v):
        return Vector((
            (v.x - raw_cx) * scale,
            (v.y - raw_cy) * scale,
            (v.z - body_bot_z) * scale,
        ))

    co_m = np.empty_like(co)
    co_m[:, 0] = (co[:, 0] - raw_cx) * scale
    co_m[:, 1] = (co[:, 1] - raw_cy) * scale
    co_m[:, 2] = (co[:, 2] - body_bot_z) * scale
    mesh.vertices.foreach_set("co", co_m.ravel())
    mesh.update()

    J = {k: to_meters_vec(v) for k, v in J_raw.items()}

    # Identify exact 100% rigid weapon vertices using measured arm-bar Z bounds
    # and the verified physical air gap between torso (|x|<0.19) and blades!
    if char_id == "nakroth":
        x_gap, x_pom, z_top, z_bot = 0.215, 0.305, 0.228, 0.098
    else:
        x_gap, x_pom, z_top, z_bot = 0.265, 0.285, 0.208, 0.112

    # Blade strictly above gauntlet cuff + pommel strictly below fist (never touching boots)
    is_weap_r = (
        ((co[:, 0] > x_gap) & (co[:, 2] > z_top))
        | ((co[:, 0] > x_pom) & (co[:, 2] < z_bot) & (co[:, 2] > 0.02))
    )
    is_weap_l = (
        ((co[:, 0] < -x_gap) & (co[:, 2] > z_top))
        | ((co[:, 0] < -x_pom) & (co[:, 2] < z_bot) & (co[:, 2] > 0.02))
    )

    # Measure actual weapon tip in meters from the true weapon vertices!
    weap_r_pts = co_m[is_weap_r]
    weap_l_pts = co_m[is_weap_l]
    if len(weap_r_pts) > 10:
        # Highest point of the weapon blade
        r_tip_idx = int(np.argmax(weap_r_pts[:, 2]))
        tip_r = Vector(weap_r_pts[r_tip_idx].tolist())
    else:
        tip_r = J["r_wrist"] + Vector((0.0, 0.0, 0.60))
    if len(weap_l_pts) > 10:
        l_tip_idx = int(np.argmax(weap_l_pts[:, 2]))
        tip_l = Vector(weap_l_pts[l_tip_idx].tolist())
    else:
        tip_l = J["l_wrist"] + Vector((0.0, 0.0, 0.60))

    # Build clean humanoid armature in meters
    mid_hip = J["mid_hip"]
    neck = J["neck"]
    spine_mid = (mid_hip + neck) * 0.5
    head_top = Vector((neck.x, neck.y, target_height))

    def extend(a, b, f):
        return b + (b - a) * f

    BONES = {
        "Hips": (mid_hip, spine_mid, None),
        "Spine": (spine_mid, neck, "Hips"),
        "Neck": (neck, J["nose"], "Spine"),
        "Head": (J["nose"], head_top, "Neck"),
        "Clav.R": (neck, J["r_shoulder"], "Spine"),
        "Clav.L": (neck, J["l_shoulder"], "Spine"),
    }
    for side, S in (("R", "r"), ("L", "l")):
        BONES[f"UpperArm.{side}"] = (J[f"{S}_shoulder"], J[f"{S}_elbow"], f"Clav.{side}")
        BONES[f"LowerArm.{side}"] = (J[f"{S}_elbow"], J[f"{S}_wrist"], f"UpperArm.{side}")
        BONES[f"Hand.{side}"] = (J[f"{S}_wrist"], extend(J[f"{S}_elbow"], J[f"{S}_wrist"], 0.42), f"LowerArm.{side}")
        BONES[f"UpperLeg.{side}"] = (J[f"{S}_hip"], J[f"{S}_knee"], "Hips")
        BONES[f"LowerLeg.{side}"] = (J[f"{S}_knee"], J[f"{S}_ankle"], f"UpperLeg.{side}")
        foot_tip = J[f"{S}_ankle"] + Vector((0.0, -target_height * 0.09, 0.0))
        foot_tip.z = 0.025
        BONES[f"Foot.{side}"] = (J[f"{S}_ankle"], foot_tip, f"LowerLeg.{side}")

    BONES["Weapon.R"] = (J["r_wrist"], tip_r, "Hand.R")
    BONES["Weapon.L"] = (J["l_wrist"], tip_l, "Hand.L")

    arm_data = bpy.data.armatures.new(f"{prefix}_Armature")
    arm_obj = bpy.data.objects.new(f"{prefix}_Rig", arm_data)
    bpy.context.scene.collection.objects.link(arm_obj)
    _select_only(arm_obj)
    bpy.ops.object.mode_set(mode="EDIT")

    order = HIERARCHY_ORDER + ["Weapon.R", "Weapon.L"]
    ebones = {}
    for bname in order:
        h, t, parent = BONES[bname]
        eb = arm_data.edit_bones.new(bname)
        eb.head, eb.tail = h, t
        if (t - h).length < 1e-4:
            eb.tail = h + Vector((0.0, 0.0, 0.04))
        ebones[bname] = eb
    for bname in order:
        p = BONES[bname][2]
        if p:
            ebones[bname].parent = ebones[p]
    bpy.ops.object.mode_set(mode="OBJECT")

    # ---- Upgraded Skinning Weights ----
    # 1. Body vertices: distance-based with strict left/right limb side isolation
    # 2. Weapon vertices: 100% rigid (1.0) to Weapon.R / Weapon.L (ZERO tearing!)
    seg = {nm: (np.array(BONES[nm][0], dtype=np.float64), np.array(BONES[nm][1], dtype=np.float64)) for nm in order}
    body_bone_names = [nm for nm in order if not nm.startswith("Weapon.")]
    co64 = co_m.astype(np.float64)
    dist = np.empty((n, len(body_bone_names)), dtype=np.float64)

    for i, nm in enumerate(body_bone_names):
        a, b = seg[nm]
        ab = b - a
        t = np.clip(np.einsum("ij,j->i", co64 - a, ab) / max(float(ab @ ab), 1e-9), 0.0, 1.0)
        closest = a + t[:, None] * ab
        dist[:, i] = np.linalg.norm(co64 - closest, axis=1)

    # Prevent clavicles from dominating torso/chest
    dist[:, body_bone_names.index("Clav.R")] *= 1.9
    dist[:, body_bone_names.index("Clav.L")] *= 1.9

    # Strict lateral limb isolation: prevent left thigh pulling right thigh or left arm pulling right arm
    x_pos = co_m[:, 0] > 0.015
    x_neg = co_m[:, 0] < -0.015
    for i, nm in enumerate(body_bone_names):
        if nm.endswith(".L"):
            dist[x_pos, i] += 5.0
        elif nm.endswith(".R"):
            dist[x_neg, i] += 5.0

    # Prevent arms from pulling torso/hips when close
    below_arm = co_m[:, 2] < (J["r_shoulder"].z - 0.35)
    for i, nm in enumerate(body_bone_names):
        if "Arm" in nm or "Hand" in nm:
            dist[below_arm, i] += 3.0

    W = 1.0 / (dist + 0.008) ** 4
    keep = 3
    idx_sorted = np.argsort(-W, axis=1)[:, :keep]
    mask = np.zeros_like(W)
    np.put_along_axis(mask, idx_sorted, 1.0, axis=1)
    W *= mask
    W /= np.maximum(W.sum(axis=1, keepdims=True), 1e-9)

    for nm in order:
        mesh_obj.vertex_groups.new(name=nm)
    vg_body = [mesh_obj.vertex_groups[nm] for nm in body_bone_names]
    vg_wr = mesh_obj.vertex_groups["Weapon.R"]
    vg_wl = mesh_obj.vertex_groups["Weapon.L"]

    wr_indices = np.where(is_weap_r)[0].tolist()
    wl_indices = np.where(is_weap_l)[0].tolist()
    if wr_indices:
        vg_wr.add(wr_indices, 1.0, "REPLACE")
    if wl_indices:
        vg_wl.add(wl_indices, 1.0, "REPLACE")

    is_body = ~(is_weap_r | is_weap_l)
    body_verts = np.where(is_body)[0]
    for vi in body_verts:
        vi_int = int(vi)
        for k in idx_sorted[vi_int]:
            w = float(W[vi_int, k])
            if w > 0.01:
                vg_body[k].add([vi_int], w, "REPLACE")

    mesh_obj.parent = arm_obj
    mod = mesh_obj.modifiers.new("Armature", "ARMATURE")
    mod.object = arm_obj
    mod.use_deform_preserve_volume = True  # Dual-quaternion skinning prevents shoulder/knee candy-wrapper collapse!

    # Smooth shading on mesh for clean Cycles lighting
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))

    # ---- Upgrade Materials (Armor PBR boost + Glowing Weapon Energy Edges) ----
    _upgrade_character_materials(
        mesh_obj,
        is_weap_r | is_weap_l,
        prefix,
        weapon_glow_color,
        weapon_glow_strength,
        armor_metallic_boost,
        armor_roughness_scale,
    )

    # Set pose bone rotation modes to QUATERNION
    _select_only(arm_obj)
    bpy.ops.object.mode_set(mode="POSE")
    for pb in arm_obj.pose.bones:
        pb.rotation_mode = "QUATERNION"
    bpy.ops.object.mode_set(mode="OBJECT")

    print(
        f"[Character] Built {prefix}: height={target_height:.2f}m (scale={scale:.2f}), "
        f"rigid weapon verts R={len(wr_indices)}, L={len(wl_indices)}"
    )
    return {
        "arm_obj": arm_obj,
        "mesh_obj": mesh_obj,
        "scale": scale,
        "height": target_height,
        "joints": J,
        "weapon_tip_r": tip_r,
        "weapon_tip_l": tip_l,
    }


def _upgrade_character_materials(
    mesh_obj,
    is_weapon_vert: np.ndarray,
    prefix: str,
    glow_color,
    glow_strength: float,
    metallic_boost: float,
    roughness_scale: float,
):
    """Boosts metallic specular response + micro-bump on armor, and assigns a glowing forged-metal shader to weapons."""
    if not mesh_obj.data.materials:
        return
    base_mat = mesh_obj.data.materials[0]
    base_mat.name = f"{prefix}_ArmorMat"
    if base_mat.use_nodes:
        nt = base_mat.node_tree
        bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf:
            # Add subtle micro-bump from albedo texture for crisp rim lighting in Cycles
            tex_nodes = [n for n in nt.nodes if n.type == "TEX_IMAGE"]
            if tex_nodes:
                albedo_tex = None
                for lnk in nt.links:
                    if lnk.to_node == bsdf and lnk.to_socket.name == "Base Color":
                        albedo_tex = lnk.from_node
                        break
                if albedo_tex:
                    bump = nt.nodes.new("ShaderNodeBump")
                    bump.inputs["Strength"].default_value = 0.16
                    bump.inputs["Distance"].default_value = 0.005
                    nt.links.new(albedo_tex.outputs["Color"], bump.inputs["Height"])
                    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

            # Slightly sharpen roughness & boost specular/metallic for dark cinematic armor
            if bsdf.inputs["Roughness"].is_linked:
                orig_link = bsdf.inputs["Roughness"].links[0]
                src_sock = orig_link.from_socket
                nt.links.remove(orig_link)
                math_n = nt.nodes.new("ShaderNodeMath")
                math_n.operation = "MULTIPLY"
                math_n.use_clamp = True
                math_n.inputs[1].default_value = roughness_scale
                nt.links.new(src_sock, math_n.inputs[0])
                nt.links.new(math_n.outputs["Value"], bsdf.inputs["Roughness"])
            else:
                bsdf.inputs["Roughness"].default_value *= roughness_scale

            if not bsdf.inputs["Metallic"].is_linked:
                bsdf.inputs["Metallic"].default_value = min(1.0, bsdf.inputs["Metallic"].default_value + metallic_boost)
            else:
                orig_link = bsdf.inputs["Metallic"].links[0]
                src_sock = orig_link.from_socket
                nt.links.remove(orig_link)
                add_n = nt.nodes.new("ShaderNodeMath")
                add_n.operation = "ADD"
                add_n.use_clamp = True
                add_n.inputs[1].default_value = metallic_boost
                nt.links.new(src_sock, add_n.inputs[0])
                nt.links.new(add_n.outputs["Value"], bsdf.inputs["Metallic"])

            if "Coat Weight" in bsdf.inputs:
                bsdf.inputs["Coat Weight"].default_value = 0.25
                bsdf.inputs["Coat Roughness"].default_value = 0.22

    # Create forged dark-steel weapon material with razor-sharp glowing Fresnel energy edge!
    wmat = bpy.data.materials.new(f"{prefix}_WeaponMat")
    wmat.use_nodes = True
    nt = wmat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (
        0.06 + glow_color[0] * 0.10,
        0.06 + glow_color[1] * 0.10,
        0.07 + glow_color[2] * 0.10,
        1.0,
    )
    bsdf.inputs["Metallic"].default_value = 0.98
    bsdf.inputs["Roughness"].default_value = 0.14

    # Sharp Fresnel rim: blade faces remain dark reflective steel, ONLY grazing edges blaze!
    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.32
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.42
    ramp.color_ramp.elements[0].color = (0.02, 0.02, 0.02, 1.0)
    ramp.color_ramp.elements[1].position = 0.84
    ramp.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
    mul = nt.nodes.new("ShaderNodeMath")
    mul.operation = "MULTIPLY"
    mul.inputs[1].default_value = glow_strength

    nt.links.new(lw.outputs["Facing"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], mul.inputs[0])
    bsdf.inputs["Emission Color"].default_value = glow_color
    nt.links.new(mul.outputs["Value"], bsdf.inputs["Emission Strength"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    mesh_obj.data.materials.append(wmat)
    wmat_idx = len(mesh_obj.data.materials) - 1

    # Assign weapon material to polygons where all vertices are in the weapon mask
    for poly in mesh_obj.data.polygons:
        if all(is_weapon_vert[vi] for vi in poly.vertices):
            poly.material_index = wmat_idx


def create_phantom_clone(
    src_char_info: dict,
    name: str,
    color=(1.0, 0.72, 0.15, 1.0),
    emission_strength: float = 12.0,
    alpha: float = 0.48,
):
    """
    Duplicates a rigged character (armature + mesh) with a translucent glowing
    time-sand hologram/afterimage Cycles shader for Murad's Vô Ảnh Đao clones!
    """
    src_arm = src_char_info["arm_obj"]
    src_mesh = src_char_info["mesh_obj"]

    arm_copy = src_arm.copy()
    arm_copy.data = src_arm.data.copy()
    arm_copy.name = f"{name}_Rig"
    bpy.context.scene.collection.objects.link(arm_copy)

    mesh_copy = src_mesh.copy()
    mesh_copy.data = src_mesh.data.copy()
    mesh_copy.name = f"{name}_Mesh"
    bpy.context.scene.collection.objects.link(mesh_copy)

    mesh_copy.parent = arm_copy
    for mod in mesh_copy.modifiers:
        if mod.type == "ARMATURE":
            mod.object = arm_copy

    # Translucent Fresnel golden-cyan energy phantom shader (shows crisp 3D folds without whiteout!)
    pmat = bpy.data.materials.new(f"{name}_PhantomMat")
    pmat.use_nodes = True
    nt = pmat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    mix = nt.nodes.new("ShaderNodeMixShader")
    trans = nt.nodes.new("ShaderNodeBsdfTransparent")
    emis = nt.nodes.new("ShaderNodeEmission")
    emis.inputs["Color"].default_value = color
    emis.inputs["Strength"].default_value = emission_strength

    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.42
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.15
    ramp.color_ramp.elements[0].color = (alpha * 0.14, alpha * 0.14, alpha * 0.14, 1.0)
    ramp.color_ramp.elements[1].position = 0.85
    ramp.color_ramp.elements[1].color = (min(0.92, alpha * 1.45), min(0.92, alpha * 1.45), min(0.92, alpha * 1.45), 1.0)

    nt.links.new(lw.outputs["Facing"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], mix.inputs["Fac"])
    nt.links.new(trans.outputs["BSDF"], mix.inputs[1])
    nt.links.new(emis.outputs["Emission"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])

    mesh_copy.data.materials.clear()
    mesh_copy.data.materials.append(pmat)
    # Phantom clones should not cast heavy opaque dark shadows
    mesh_copy.visible_shadow = False

    for pb in arm_copy.pose.bones:
        pb.rotation_mode = "QUATERNION"

    return {
        "arm_obj": arm_copy,
        "mesh_obj": mesh_copy,
        "scale": src_char_info["scale"],
        "height": src_char_info["height"],
        "mat": pmat,
        "emis_node": emis,
        "ramp_node": ramp,
    }


# =============================================================================
# WORLD-SPACE ANATOMICAL BVH MOCAP RETARGETER
# =============================================================================

class BandaiMocapLibrary:
    """
    Loads Bandai Namco BVH clips into memory as world-space bone rotation/hip-position
    sequences so multiple characters and phantom clones can query, time-warp, mirror,
    and SLERP-blend real mocap frames cleanly without cluttering the scene.
    """

    def __init__(self, calib_bvh: Path = CALIB_BVH):
        self.calib_bvh = Path(calib_bvh)
        self.calib_rot = {}   # src_bone -> Matrix3x3 world rotation at upright standing frame 1
        self.calib_dir = {}   # src_bone -> Vector normalized world bone direction at frame 1
        self.calib_hip_z = 0.92
        self.clips = {}       # clip_key -> dict(n_frames, rots[frame][bone]=Mat3, hips[frame]=Vec3, feet_min_z[frame])
        self._load_calibration()

    def _import_bvh_temp(self, path: Path):
        existing = set(bpy.context.scene.objects)
        bpy.ops.import_anim.bvh(
            filepath=str(path),
            global_scale=0.01,
            update_scene_fps=False,
            update_scene_duration=False,
        )
        arm = next(o for o in bpy.context.scene.objects if o not in existing and o.type == "ARMATURE")
        return arm

    def _cleanup_bvh_temp(self, arm):
        act = arm.animation_data.action if arm.animation_data else None
        arm_data = arm.data
        bpy.data.objects.remove(arm, do_unlink=True)
        bpy.data.armatures.remove(arm_data, do_unlink=True)
        if act:
            bpy.data.actions.remove(act, do_unlink=True)

    def _load_calibration(self):
        arm = self._import_bvh_temp(self.calib_bvh)
        bpy.context.scene.frame_set(1)
        bpy.context.view_layer.update()
        mw = arm.matrix_world.to_3x3()
        self.calib_hip_z = float((arm.matrix_world @ arm.pose.bones["Hips"].head).z)
        for src_b in set(BONE_MAP.values()):
            pb = arm.pose.bones[src_b]
            self.calib_rot[src_b] = (mw @ pb.matrix.to_3x3()).copy()
            v = (arm.matrix_world @ pb.tail) - (arm.matrix_world @ pb.head)
            self.calib_dir[src_b] = v.normalized() if v.length > 1e-5 else Vector((0, 0, 1))
        self._cleanup_bvh_temp(arm)

    def load_clip(self, key: str, bvh_path: Path):
        path = Path(bvh_path)
        arm = self._import_bvh_temp(path)
        act = arm.animation_data.action
        f0, f1 = int(act.frame_range[0]), int(act.frame_range[1])
        mw = arm.matrix_world.to_3x3()
        src_bones = list(set(BONE_MAP.values()))

        frames_rot = []
        frames_hip = []
        frames_foot_z = []

        for f in range(f0, f1 + 1):
            bpy.context.scene.frame_set(f)
            bpy.context.view_layer.update()
            rots = {}
            for sb in src_bones:
                rots[sb] = (mw @ arm.pose.bones[sb].matrix.to_3x3()).copy()
            frames_rot.append(rots)
            hip_w = (arm.matrix_world @ arm.pose.bones["Hips"].head).copy()
            frames_hip.append(hip_w)
            fl = (arm.matrix_world @ arm.pose.bones["Foot_L"].tail).z
            fr = (arm.matrix_world @ arm.pose.bones["Foot_R"].tail).z
            frames_foot_z.append(min(fl, fr))

        self._cleanup_bvh_temp(arm)
        self.clips[key] = {
            "f0": f0,
            "f1": f1,
            "count": len(frames_rot),
            "rots": frames_rot,
            "hips": frames_hip,
            "foot_z": frames_foot_z,
        }
        print(f"[MocapLib] Loaded '{key}': {len(frames_rot)} frames from {path.name}")
        return self.clips[key]

    def sample_clip(self, key: str, frame_float: float, yaw_deg: float = 0.0, mirror_x: bool = False):
        """
        Samples interpolated world rotations & hip position at fractional frame_float
        (1-based BVH frame index), optionally rotated around World-Z by yaw_deg.
        """
        clip = self.clips[key]
        idx_f = max(0.0, min(float(clip["count"] - 1), frame_float - clip["f0"]))
        i0 = int(math.floor(idx_f))
        i1 = min(clip["count"] - 1, i0 + 1)
        alpha = idx_f - i0

        yaw_m = Matrix.Rotation(math.radians(yaw_deg), 3, "Z")
        hip = clip["hips"][i0].lerp(clip["hips"][i1], alpha)
        hip_rot = yaw_m @ hip

        # Compute world-space delta rotation from calibration standing pose for each src bone
        deltas = {}
        for sb in clip["rots"][i0]:
            q0 = clip["rots"][i0][sb].to_quaternion()
            q1 = clip["rots"][i1][sb].to_quaternion()
            r_src = q0.slerp(q1, alpha).to_matrix()
            # Delta relative to standing calibration pose, then turned by yaw_m
            delta = yaw_m @ (r_src @ self.calib_rot[sb].inverted())
            deltas[sb] = delta

        foot_z = clip["foot_z"][i0] * (1.0 - alpha) + clip["foot_z"][i1] * alpha
        return {"deltas": deltas, "hip": hip_rot, "foot_z": foot_z}


class CharacterRetargeter:
    """
    Calibrates a specific AOV character armature against BandaiMocapLibrary's
    standing reference and applies mocap poses with exact world-space precision.
    """

    def __init__(self, arm_obj, mocap_lib: BandaiMocapLibrary):
        self.arm_obj = arm_obj
        self.lib = mocap_lib
        self.rest_mat = {}        # dst_bone -> Matrix3x3 rest orientation in armature space
        self.stand_mat = {}       # dst_bone -> Matrix3x3 target standing orientation (A-pose corrected!)
        self.rest_hip_z = float(arm_obj.data.bones["Hips"].head_local.z)
        self.hip_scale = self.rest_hip_z / max(mocap_lib.calib_hip_z, 0.1)
        self._calibrate()

    def _calibrate(self):
        for dst_b in HIERARCHY_ORDER:
            b = self.arm_obj.data.bones[dst_b]
            r_rest = b.matrix_local.to_3x3().copy()
            self.rest_mat[dst_b] = r_rest

            src_b = BONE_MAP[dst_b]
            v_dst = (b.tail_local - b.head_local).normalized()
            v_src_stand = self.lib.calib_dir[src_b].normalized()

            # Shortest-arc swing aligning dst_bone's A-pose rest direction to the
            # mocap actor's neutral standing direction!
            # This AUTOMATICALLY eliminates wide A-pose leg splay ("dạng háng")
            # and aligns raised arms cleanly into natural hanging/combat range!
            if dst_b in ("Hips", "Spine", "Neck", "Head"):
                # Keep spine/head upright without introducing static hunch
                q_align = Quaternion((1.0, 0.0, 0.0, 0.0))
            elif dst_b in ("Clav.R", "Clav.L"):
                # Keep shoulder girdle stable
                q_align = v_dst.rotation_difference(v_src_stand)
                q_align = Quaternion((1.0, 0.0, 0.0, 0.0)).slerp(q_align, 0.35)
            else:
                q_align = v_dst.rotation_difference(v_src_stand)

            self.stand_mat[dst_b] = (q_align.to_matrix() @ r_rest).copy()

    def apply_pose(
        self,
        sample: dict,
        world_xy: Vector = None,
        extra_world_rot: dict = None,
        floor_z: float = 0.0,
        frame: int = None,
        hips_z_offset: float = 0.0,
    ):
        """
        Applies a sampled mocap pose (or blended pose) to self.arm_obj.
        - world_xy: desired world (X, Y) position for the character's Hips.
        - extra_world_rot: optional dict {dst_bone: Matrix3x3} multiplied on top
          in world space (e.g., dual-wield off-hand spread, lean, weapon twist).
        - floor_z: clamps lowest foot sole to >= floor_z (eliminates sinking!).
        - frame: if provided, inserts keyframes for location & rotation_quaternion.
        """
        extra = extra_world_rot or {}
        deltas = sample["deltas"]
        pb = self.arm_obj.pose.bones

        # Walk top-down so every parent's achieved armature orientation is exact
        achieved = {}
        for dst_b in HIERARCHY_ORDER:
            src_b = BONE_MAP[dst_b]
            delta = deltas[src_b]
            if dst_b in extra:
                delta = extra[dst_b] @ delta
            r_desired = delta @ self.stand_mat[dst_b]

            parent = self.arm_obj.data.bones[dst_b].parent
            if parent is None:
                r_parent_cur = Matrix.Identity(3)
                r_parent_rest = Matrix.Identity(3)
            else:
                p_name = parent.name
                r_parent_cur = achieved[p_name]
                r_parent_rest = self.rest_mat[p_name]

            # Exact Blender pose bone basis rotation formula:
            # M_arm(b) = M_arm(p) @ M_rest(p)^-1 @ M_rest(b) @ M_basis(b)
            r_local_rest = r_parent_cur @ r_parent_rest.inverted() @ self.rest_mat[dst_b]
            r_basis = r_local_rest.inverted() @ r_desired
            pb[dst_b].rotation_quaternion = r_basis.to_quaternion()
            achieved[dst_b] = r_desired

        # Set Hips location in armature space (armature stays at origin, Hips moves cleanly)
        hip_w = sample["hip"]
        target_x = world_xy.x if world_xy is not None else hip_w.x * self.hip_scale
        target_y = world_xy.y if world_xy is not None else hip_w.y * self.hip_scale
        target_z = hip_w.z * self.hip_scale + hips_z_offset

        # Convert desired world hip delta into Hips pose bone local space
        hip_rest_head = self.arm_obj.data.bones["Hips"].head_local
        hip_delta_arm = Vector((target_x - hip_rest_head.x, target_y - hip_rest_head.y, target_z - hip_rest_head.z))
        pb["Hips"].location = self.rest_mat["Hips"].inverted() @ hip_delta_arm

        # Update scene & clamp lowest foot cleanly onto floor_z so character NEVER sinks!
        bpy.context.view_layer.update()
        foot_min_z = min(
            (self.arm_obj.matrix_world @ pb["Foot.L"].tail).z,
            (self.arm_obj.matrix_world @ pb["Foot.R"].tail).z,
            (self.arm_obj.matrix_world @ pb["Foot.L"].head).z - 0.06,
            (self.arm_obj.matrix_world @ pb["Foot.R"].head).z - 0.06,
        )
        # Allow feet to lift freely during jumps/kicks, only correct penetration below floor_z (or tiny hover when grounded)
        if foot_min_z < floor_z + 0.015:
            dz = (floor_z + 0.015) - foot_min_z
            hip_delta_arm.z += dz
            pb["Hips"].location = self.rest_mat["Hips"].inverted() @ hip_delta_arm
            bpy.context.view_layer.update()

        if frame is not None:
            pb["Hips"].keyframe_insert("location", frame=frame)
            for dst_b in HIERARCHY_ORDER:
                pb[dst_b].keyframe_insert("rotation_quaternion", frame=frame)


def blend_samples(s0: dict, s1: dict, t: float) -> dict:
    """Smooth quaternion SLERP blend between two mocap samples (t in [0, 1])."""
    t = max(0.0, min(1.0, float(t)))
    # Smoothstep for organic weight transfer
    ts = t * t * (3.0 - 2.0 * t)
    deltas = {}
    for sb in s0["deltas"]:
        q0 = s0["deltas"][sb].to_quaternion()
        q1 = s1["deltas"][sb].to_quaternion()
        deltas[sb] = q0.slerp(q1, ts).to_matrix()
    return {
        "deltas": deltas,
        "hip": s0["hip"].lerp(s1["hip"], ts),
        "foot_z": s0["foot_z"] * (1.0 - ts) + s1["foot_z"] * ts,
    }
