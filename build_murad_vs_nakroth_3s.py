"""
AOV Film Factory — Real 3D Mocap Action Film (3.0s / 90 frames @ 30fps)
=======================================================================
Scene: Nakroth chases Murad (0.0-1.0s) -> Nakroth unleashes Abyssal Twin-Scythe
       Cleave while Murad executes Tàn Ảnh Dodge (1.0-1.7s) -> Murad counters
       with Vô Ảnh Đao (4 articulated 3D mocap phantom clones multi-angle slash
       barrage + 3D volumetric slash ribbons, sparks, hitstop & whip-orbit cam)
       (1.7-3.0s).

Usage:
  # Preview 6 key storyboard frames (~15s on M5 Max GPU)
  tools/Blender.app/Contents/MacOS/Blender --background --python build_murad_vs_nakroth_3s.py -- --preview

  # Full 90-frame 1080p Cycles Metal GPU render
  tools/Blender.app/Contents/MacOS/Blender --background --python build_murad_vs_nakroth_3s.py -- --full
"""

import math
import random
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

import bpy
import bmesh
from mathutils import Euler, Matrix, Quaternion, Vector
import mocap_retarget as mr

# -----------------------------------------------------------------------------
# CLI args
# -----------------------------------------------------------------------------
argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
MODE = "preview" if "--preview" in argv else "full"
FAST_RES = "--720p" in argv

FPS = 30
TOTAL_FRAMES = 90
PREVIEW_FRAMES = [15, 36, 45, 62, 74, 86]

OUT_ROOT = REPO_ROOT / "episodes" / "murad_vs_nakroth_3s"
FRAMES_DIR = OUT_ROOT / ("preview_frames" if MODE == "preview" else "frames")
FRAMES_DIR.mkdir(parents=True, exist_ok=True)
BLEND_PATH = OUT_ROOT / "murad_vs_nakroth_3s.blend"


# -----------------------------------------------------------------------------
# Helper math
# -----------------------------------------------------------------------------
def clamp(x, a=0.0, b=1.0):
    return max(a, min(b, x))


def smoothstep(t):
    t = clamp(t)
    return t * t * (3.0 - 2.0 * t)


def ease_out_cubic(t):
    t = clamp(t)
    return 1.0 - (1.0 - t) ** 3


def ease_in_out_cubic(t):
    t = clamp(t)
    return 4 * t * t * t if t < 0.5 else 1 - ((-2 * t + 2) ** 3) / 2


def lerp(a, b, t):
    return a + (b - a) * t


def catmull_rom(p0, p1, p2, p3, t):
    t2 = t * t
    t3 = t2 * t
    return 0.5 * (
        (2.0 * p1)
        + (-p0 + p2) * t
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
    )


def rot_world(axis: str, deg: float) -> Matrix:
    return Matrix.Rotation(math.radians(deg), 3, axis)


# -----------------------------------------------------------------------------
# Render, Cycles Metal GPU & Compositor (Film Bloom + Grade)
# -----------------------------------------------------------------------------
def configure_render_and_compositor(scene):
    # Enable Apple Silicon Metal GPU in Cycles
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "METAL"
    prefs.get_devices()
    gpu_found = False
    for d in prefs.devices:
        if d.type == "METAL":
            d.use = True
            gpu_found = True
        else:
            d.use = False  # Pure GPU on M5 Max avoids CPU bottleneck tiles!
    if not gpu_found:
        for d in prefs.devices:
            d.use = True

    scene.render.engine = "CYCLES"
    scene.cycles.device = "GPU" if gpu_found else "CPU"
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.04
    scene.cycles.samples = 40 if MODE == "preview" else 48
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.cycles.max_bounces = 6
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 3
    scene.cycles.transmission_bounces = 4
    scene.cycles.transparent_max_bounces = 10  # Needed for overlapping translucent 3D phantoms & slash ribbons!
    scene.cycles.volume_bounces = 0
    scene.cycles.sample_clamp_indirect = 8.0

    # Resolution & FPS
    scene.render.fps = FPS
    scene.frame_start = 1
    scene.frame_end = TOTAL_FRAMES
    if MODE == "preview" or FAST_RES:
        scene.render.resolution_x = 1280
        scene.render.resolution_y = 720
    else:
        scene.render.resolution_x = 1920
        scene.render.resolution_y = 1080
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"

    # Real 3D physical motion blur!
    scene.render.use_motion_blur = True
    scene.render.motion_blur_shutter = 0.42

    # Film color management (AgX High Contrast for dramatic blockbuster tones)
    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Punchy"
    except Exception:
        try:
            scene.view_settings.look = "AgX - High Contrast"
        except Exception:
            pass
    scene.view_settings.exposure = 0.15

    # Compositor: Clean cinematic Fog Glow bloom + tight anamorphic streaks (NO oval mask!)
    scene.use_nodes = True
    nt = scene.node_tree
    nt.nodes.clear()

    rl = nt.nodes.new("CompositorNodeRLayers")
    glare_fog = nt.nodes.new("CompositorNodeGlare")
    glare_fog.glare_type = "FOG_GLOW"
    glare_fog.quality = "HIGH"
    glare_fog.threshold = 2.4
    glare_fog.size = 6
    if "Strength" in glare_fog.inputs:
        glare_fog.inputs["Strength"].default_value = 0.36

    glare_streak = nt.nodes.new("CompositorNodeGlare")
    glare_streak.glare_type = "STREAKS"
    glare_streak.quality = "HIGH"
    glare_streak.streaks = 2
    glare_streak.angle_offset = math.radians(4.0)
    glare_streak.threshold = 5.5
    glare_streak.fade = 0.84
    if "Strength" in glare_streak.inputs:
        glare_streak.inputs["Strength"].default_value = 0.25

    comp = nt.nodes.new("CompositorNodeComposite")

    nt.links.new(rl.outputs["Image"], glare_fog.inputs["Image"])
    nt.links.new(glare_fog.outputs["Image"], glare_streak.inputs["Image"])
    nt.links.new(glare_streak.outputs["Image"], comp.inputs["Image"])


# -----------------------------------------------------------------------------
# 3D Environment: Ancient Dark Sandstone Ruins & Volumetric Atmospheric Mist
# -----------------------------------------------------------------------------
def build_arena_environment(scene):
    rng = random.Random(42)

    # Dark stormy twilight sky with warm desert horizon glow
    world = bpy.data.worlds.new("ArenaWorld")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.0
    ramp.color_ramp.elements[0].color = (0.045, 0.025, 0.032, 1.0)  # Warm smoky horizon
    e_mid = ramp.color_ramp.elements.new(0.18)
    e_mid.color = (0.014, 0.015, 0.032, 1.0)
    ramp.color_ramp.elements[2].position = 0.65
    ramp.color_ramp.elements[2].color = (0.004, 0.005, 0.012, 1.0)  # Deep night zenith
    bg.inputs["Strength"].default_value = 0.85

    nt.links.new(tex_coord.outputs["Generated"], sep.inputs["Vector"])
    nt.links.new(sep.outputs["Z"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    # ---- Procedural Cracked Dark Basalt & Desert Sand Floor ----
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=48, y_subdivisions=48, size=54, location=(0, 1.0, 0))
    floor = bpy.context.active_object
    floor.name = "ArenaFloor"

    # Subtle micro-relief outside central combat zone so ground feels natural, flat at Z=0 along fight corridor
    bm = bmesh.new()
    bm.from_mesh(floor.data)
    for v in bm.verts:
        dist_corridor = max(0.0, abs(v.co.x) - 3.2)
        if dist_corridor > 0:
            v.co.z += (math.sin(v.co.x * 0.7) * math.cos(v.co.y * 0.5) * 0.25 + rng.uniform(-0.08, 0.08)) * min(1.0, dist_corridor * 0.3)
    bm.to_mesh(floor.data)
    bm.free()
    floor.data.polygons.foreach_set("use_smooth", [True] * len(floor.data.polygons))

    fmat = bpy.data.materials.new("ArenaFloorMat")
    fmat.use_nodes = True
    nt = fmat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")

    tc = nt.nodes.new("ShaderNodeTexCoord")
    # Cracked stone Voronoi + dusty sand Noise mix
    vor = nt.nodes.new("ShaderNodeTexVoronoi")
    vor.feature = "DISTANCE_TO_EDGE"
    vor.inputs["Scale"].default_value = 1.6

    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 3.8
    noise.inputs["Detail"].default_value = 8.0
    noise.inputs["Roughness"].default_value = 0.65

    # Color mix: dark wet basalt slabs with dusty warm sand in cracks
    cr_ramp = nt.nodes.new("ShaderNodeValToRGB")
    cr_ramp.color_ramp.elements[0].position = 0.0
    cr_ramp.color_ramp.elements[0].color = (0.095, 0.068, 0.042, 1.0)  # Sand in cracks
    cr_ramp.color_ramp.elements[1].position = 0.07
    cr_ramp.color_ramp.elements[1].color = (0.022, 0.022, 0.028, 1.0)  # Dark obsidian stone

    # Roughness variation: polished specular patches catch golden/purple blade reflections!
    r_ramp = nt.nodes.new("ShaderNodeValToRGB")
    r_ramp.color_ramp.elements[0].position = 0.28
    r_ramp.color_ramp.elements[0].color = (0.24, 0.24, 0.24, 1.0)  # Wet/polished stone reflection!
    r_ramp.color_ramp.elements[1].position = 0.72
    r_ramp.color_ramp.elements[1].color = (0.78, 0.78, 0.78, 1.0)  # Dusty matte sand

    bump1 = nt.nodes.new("ShaderNodeBump")
    bump1.inputs["Strength"].default_value = 0.45
    bump1.inputs["Distance"].default_value = 0.04
    bump2 = nt.nodes.new("ShaderNodeBump")
    bump2.inputs["Strength"].default_value = 0.25
    bump2.inputs["Distance"].default_value = 0.02

    bsdf.inputs["Specular IOR Level"].default_value = 0.65
    nt.links.new(tc.outputs["Object"], vor.inputs["Vector"])
    nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])
    nt.links.new(vor.outputs["Distance"], cr_ramp.inputs["Fac"])
    nt.links.new(cr_ramp.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(noise.outputs["Fac"], r_ramp.inputs["Fac"])
    nt.links.new(r_ramp.outputs["Color"], bsdf.inputs["Roughness"])
    nt.links.new(vor.outputs["Distance"], bump1.inputs["Height"])
    nt.links.new(noise.outputs["Fac"], bump2.inputs["Height"])
    nt.links.new(bump1.outputs["Normal"], bump2.inputs["Normal"])
    nt.links.new(bump2.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    floor.data.materials.append(fmat)

    # ---- Ancient Ruined Monolith Pillars & Shattered Rocks (3D Parallax & Depth!) ----
    pmat = bpy.data.materials.new("RuinStoneMat")
    pmat.use_nodes = True
    pnt = pmat.node_tree
    pbsdf = pnt.nodes["Principled BSDF"]
    pbsdf.inputs["Base Color"].default_value = (0.042, 0.036, 0.035, 1.0)
    pbsdf.inputs["Roughness"].default_value = 0.74
    pnoise = pnt.nodes.new("ShaderNodeTexNoise")
    pnoise.inputs["Scale"].default_value = 5.0
    pnoise.inputs["Detail"].default_value = 7.0
    pbump = pnt.nodes.new("ShaderNodeBump")
    pbump.inputs["Strength"].default_value = 0.55
    pnt.links.new(pnoise.outputs["Fac"], pbump.inputs["Height"])
    pnt.links.new(pbump.outputs["Normal"], pbsdf.inputs["Normal"])

    # Glowing ancient ruin rune material (subtle golden-amber braziers in far background for depth!)
    rmat = bpy.data.materials.new("RuinGlowMat")
    rmat.use_nodes = True
    rbsdf = rmat.node_tree.nodes["Principled BSDF"]
    rbsdf.inputs["Base Color"].default_value = (1.0, 0.55, 0.12, 1.0)
    rbsdf.inputs["Emission Color"].default_value = (1.0, 0.52, 0.10, 1.0)
    rbsdf.inputs["Emission Strength"].default_value = 7.0

    pillar_spots = [
        (-5.2, 6.0, 5.2, 0.55, 0.04),
        (5.5, 5.5, 4.4, 0.52, -0.06),
        (-5.6, 1.5, 6.0, 0.60, 0.02),
        (5.8, 1.0, 3.6, 0.55, 0.10),
        (-5.0, -4.0, 5.5, 0.58, -0.03),
        (5.2, -4.5, 6.2, 0.56, 0.05),
        (-3.5, -8.5, 7.2, 0.72, 0.0),
        (3.8, -8.8, 6.8, 0.70, -0.04),
        (-8.5, -1.5, 7.5, 0.80, 0.08),
        (8.8, -2.0, 7.0, 0.78, -0.07),
    ]
    for idx, (px, py, ph, pr, tilt) in enumerate(pillar_spots):
        bpy.ops.mesh.primitive_cylinder_add(vertices=16, radius=pr, depth=ph, location=(px, py, ph * 0.45))
        pil = bpy.context.active_object
        pil.name = f"RuinPillar_{idx}"
        pil.rotation_euler = (tilt, tilt * 0.7, rng.uniform(0, 3.14))
        bm = bmesh.new()
        bm.from_mesh(pil.data)
        for v in bm.verts:
            if v.co.z > ph * 0.35:
                v.co.z += rng.uniform(-0.45, 0.25)
                v.co.x *= rng.uniform(0.92, 1.06)
                v.co.y *= rng.uniform(0.92, 1.06)
        bm.to_mesh(pil.data)
        bm.free()
        pil.data.polygons.foreach_set("use_smooth", [True] * len(pil.data.polygons))
        pil.data.materials.append(pmat)

        if idx in (2, 4, 6, 7):
            bpy.ops.mesh.primitive_cylinder_add(vertices=16, radius=pr * 1.02, depth=0.10, location=(px, py, 2.3))
            band = bpy.context.active_object
            band.name = f"RuinRune_{idx}"
            band.rotation_euler = pil.rotation_euler
            band.data.polygons.foreach_set("use_smooth", [True] * len(band.data.polygons))
            band.data.materials.append(rmat)

    # Scattered smooth organic 3D rock rubble flanking the chase corridor
    for i in range(28):
        side = -1 if i % 2 == 0 else 1
        rx = side * rng.uniform(3.4, 10.5)
        ry = rng.uniform(-9.5, 9.0)
        rs = rng.uniform(0.22, 0.78)
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=rs, location=(rx, ry, rs * 0.25))
        rock = bpy.context.active_object
        rock.name = f"Rock_{i}"
        rock.scale = (rng.uniform(0.9, 1.6), rng.uniform(0.8, 1.5), rng.uniform(0.35, 0.72))
        rock.rotation_euler = (rng.uniform(0, 3), rng.uniform(0, 3), rng.uniform(0, 3))
        bm = bmesh.new()
        bm.from_mesh(rock.data)
        for v in bm.verts:
            v.co.x *= rng.uniform(0.76, 1.24)
            v.co.y *= rng.uniform(0.76, 1.24)
            v.co.z *= rng.uniform(0.70, 1.20)
        bm.to_mesh(rock.data)
        bm.free()
        rock.data.materials.append(pmat)

    # ---- Subtle Low-lying 3D Volumetric Mist (keeps blacks deep & moody!) ----
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.5, 1.4))
    fog = bpy.context.active_object
    fog.name = "ArenaVolumetricMist"
    fog.scale = (24.0, 26.0, 3.0)
    fog_mat = bpy.data.materials.new("VolumetricMistMat")
    fog_mat.use_nodes = True
    fnt = fog_mat.node_tree
    fnt.nodes.clear()
    fout = fnt.nodes.new("ShaderNodeOutputMaterial")
    pvol = fnt.nodes.new("ShaderNodeVolumePrincipled")
    pvol.inputs["Color"].default_value = (0.45, 0.42, 0.55, 1.0)
    pvol.inputs["Density"].default_value = 0.0042
    pvol.inputs["Anisotropy"].default_value = 0.52
    fnt.links.new(pvol.outputs["Volume"], fout.inputs["Volume"])
    fog.data.materials.append(fog_mat)

    # ---- Cinematic Dramatic Lighting Rig ----
    def add_area(name, loc, target, color, energy, size_x, size_y=None):
        ld = bpy.data.lights.new(name, type="AREA")
        ld.color = color
        ld.energy = energy
        ld.shape = "RECTANGLE" if size_y else "SQUARE"
        ld.size = size_x
        if size_y:
            ld.size_y = size_y
        lo = bpy.data.objects.new(name, ld)
        lo.location = loc
        lo.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
        scene.collection.objects.link(lo)
        return lo

    # Cold moonlight overhead key-back rim so dark armor silhouettes razor-sharp
    add_area("MoonRimKey", (0.0, -7.5, 6.5), (0.0, 0.5, 1.0), (0.68, 0.80, 1.0), 1400, 4.0, 2.5)
    # Warm desert-gold left flank rim (highlights Murad's silhouette & dust)
    add_area("GoldRimLeft", (-6.0, 1.0, 3.4), (0.0, 0.0, 1.0), (1.0, 0.68, 0.25), 950, 3.0, 2.0)
    # Abyssal purple-violet right-back rim (highlights Nakroth's horns & armor)
    add_area("AbyssRimRight", (5.8, 4.2, 3.6), (0.0, 0.5, 1.0), (0.72, 0.22, 1.0), 900, 3.0, 2.0)
    # Soft front-side fill so facial/chest armor details stay readable without flattening shadows
    add_area("ActionFill", (4.5, -5.0, 2.8), (0.0, 0.0, 1.0), (0.85, 0.82, 0.90), 320, 4.0, 2.5)

    # Dynamic Combat Action Point Lights (animated on impact frames!)
    def add_point(name, color, radius=0.25):
        ld = bpy.data.lights.new(name, type="POINT")
        ld.color = color
        ld.energy = 0.0
        ld.shadow_soft_size = radius
        lo = bpy.data.objects.new(name, ld)
        lo.location = (0, 0, 1.0)
        scene.collection.objects.link(lo)
        return lo

    lights = {
        "nakroth_cleave": add_point("NakrothCleaveLight", (0.82, 0.18, 1.0), 0.35),
        "murad_counter": add_point("MuradCounterLight", (1.0, 0.72, 0.18), 0.30),
        "clash_flash": add_point("ClashFlashLight", (1.0, 0.92, 0.65), 0.22),
    }
    return lights


# -----------------------------------------------------------------------------
# 3D Slash Ribbon Builder (True 3D Swept Curved Energy Blades!)
# -----------------------------------------------------------------------------
def make_emissive_ribbon_material(name, core_color, edge_color, strength=18.0):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    mix = nt.nodes.new("ShaderNodeMixShader")
    trans = nt.nodes.new("ShaderNodeBsdfTransparent")
    emis = nt.nodes.new("ShaderNodeEmission")
    emis.inputs["Strength"].default_value = strength

    uv = nt.nodes.new("ShaderNodeUVMap")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(uv.outputs["UV"], sep.inputs["Vector"])

    # U = progress along slash arc (0=tail faded, 1=leading blade edge razor bright!)
    # V = width across blade (0=inner hilt faded, 1=outer blade tip blazing hot!)
    u_ramp = nt.nodes.new("ShaderNodeValToRGB")
    u_ramp.color_ramp.elements[0].position = 0.0
    u_ramp.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
    e_u1 = u_ramp.color_ramp.elements.new(0.75)
    e_u1.color = (0.85, 0.85, 0.85, 1.0)
    u_ramp.color_ramp.elements[2].position = 0.96
    u_ramp.color_ramp.elements[2].color = (1.0, 1.0, 1.0, 1.0)
    e_u2 = u_ramp.color_ramp.elements.new(1.0)
    e_u2.color = (0.0, 0.0, 0.0, 1.0)

    v_ramp = nt.nodes.new("ShaderNodeValToRGB")
    v_ramp.color_ramp.elements[0].position = 0.0
    v_ramp.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
    e_v1 = v_ramp.color_ramp.elements.new(0.65)
    e_v1.color = (0.95, 0.95, 0.95, 1.0)
    v_ramp.color_ramp.elements[2].position = 0.95
    v_ramp.color_ramp.elements[2].color = (1.0, 1.0, 1.0, 1.0)
    e_v2 = v_ramp.color_ramp.elements.new(1.0)
    e_v2.color = (0.0, 0.0, 0.0, 1.0)

    # Color gradient across V: rich colored inner trail -> blazing hot white-tinted edge!
    c_ramp = nt.nodes.new("ShaderNodeValToRGB")
    c_ramp.color_ramp.elements[0].position = 0.25
    c_ramp.color_ramp.elements[0].color = edge_color
    c_ramp.color_ramp.elements[1].position = 0.88
    c_ramp.color_ramp.elements[1].color = core_color

    mul_alpha = nt.nodes.new("ShaderNodeMath")
    mul_alpha.operation = "MULTIPLY"
    mul_fade = nt.nodes.new("ShaderNodeMath")
    mul_fade.operation = "MULTIPLY"
    mul_fade.inputs[1].default_value = 0.0  # Animated per frame!

    nt.links.new(sep.outputs["X"], u_ramp.inputs["Fac"])
    nt.links.new(sep.outputs["Y"], v_ramp.inputs["Fac"])
    nt.links.new(sep.outputs["Y"], c_ramp.inputs["Fac"])
    nt.links.new(u_ramp.outputs["Color"], mul_alpha.inputs[0])
    nt.links.new(v_ramp.outputs["Color"], mul_alpha.inputs[1])
    nt.links.new(mul_alpha.outputs["Value"], mul_fade.inputs[0])

    nt.links.new(c_ramp.outputs["Color"], emis.inputs["Color"])
    nt.links.new(mul_fade.outputs["Value"], mix.inputs["Fac"])
    nt.links.new(trans.outputs["BSDF"], mix.inputs[1])
    nt.links.new(emis.outputs["Emission"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    return mat, mul_fade.inputs[1]


def build_3d_crescent_slash(
    name: str,
    center: Vector,
    radius: float,
    width: float,
    arc_deg: float,
    euler_rot: tuple,
    start_frame: int,
    peak_frame: int,
    end_frame: int,
    core_color,
    edge_color,
    strength: float = 22.0,
    segments: int = 28,
):
    """Creates a razor-sharp 3D curved crescent slash arc in 3D space that sweeps & fades cleanly."""
    mesh = bpy.data.meshes.new(f"{name}_Mesh")
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    obj.visible_shadow = False

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    arc_rad = math.radians(arc_deg)
    verts_in = []
    verts_out = []
    for i in range(segments + 1):
        u = i / segments
        ang = -arc_rad * 0.5 + u * arc_rad
        # Taper width sharply at ends for razor crescent look
        taper = math.sin(u * math.pi) ** 0.55
        r_out = radius
        r_in = max(0.05, radius - width * taper)
        # Slight Z wave for organic martial arts slash curve
        z_off = math.sin(u * math.pi) * 0.06
        v_in = bm.verts.new((math.cos(ang) * r_in, math.sin(ang) * r_in, z_off))
        v_out = bm.verts.new((math.cos(ang) * r_out, math.sin(ang) * r_out, z_off))
        verts_in.append((v_in, u))
        verts_out.append((v_out, u))

    for i in range(segments):
        vi0, u0 = verts_in[i]
        vi1, u1 = verts_in[i + 1]
        vo0, _ = verts_out[i]
        vo1, _ = verts_out[i + 1]
        f = bm.faces.new((vi0, vo0, vo1, vi1))
        f.smooth = True
        uvs = [(u0, 0.0), (u0, 1.0), (u1, 1.0), (u1, 0.0)]
        for loop, uv_co in zip(f.loops, uvs):
            loop[uv_layer].uv = uv_co

    bm.to_mesh(mesh)
    bm.free()

    mat, fade_sock = make_emissive_ribbon_material(f"{name}_Mat", core_color, edge_color, strength)
    mesh.materials.append(mat)

    obj.location = center
    obj.rotation_euler = tuple(math.radians(a) for a in euler_rot)

    # Animate explosive sweep scale + opacity fade!
    for f in (1, max(1, start_frame - 1)):
        fade_sock.default_value = 0.0
        fade_sock.keyframe_insert("default_value", frame=f)
        obj.scale = (0.35, 0.35, 0.35)
        obj.keyframe_insert("scale", frame=f)

    fade_sock.default_value = 0.96
    fade_sock.keyframe_insert("default_value", frame=start_frame)
    obj.scale = (0.85, 0.85, 0.85)
    obj.keyframe_insert("scale", frame=start_frame)

    fade_sock.default_value = 1.0
    fade_sock.keyframe_insert("default_value", frame=peak_frame)
    obj.scale = (1.12, 1.12, 1.12)
    obj.keyframe_insert("scale", frame=peak_frame)

    fade_sock.default_value = 0.0
    fade_sock.keyframe_insert("default_value", frame=end_frame)
    obj.scale = (1.32, 1.32, 1.32)
    obj.keyframe_insert("scale", frame=end_frame)

    return obj


def build_swept_blade_ribbon(
    name: str,
    hilts: list,
    tips: list,
    start_frame: int,
    peak_frame: int,
    end_frame: int,
    core_color,
    edge_color,
    strength: float = 20.0,
    width_boost: float = 1.35,
):
    """Sweeps a smooth 3D Catmull-Rom ribbon directly from real weapon bone hilt/tip world positions!"""
    if len(hilts) < 4:
        return None
    # Smoothly oversample with Catmull-Rom spline
    sub_h = []
    sub_t = []
    pts_h = [hilts[0]] + hilts + [hilts[-1]]
    pts_t = [tips[0]] + tips + [tips[-1]]
    steps_per_seg = 4
    for i in range(1, len(pts_h) - 2):
        for s in range(steps_per_seg):
            t = s / steps_per_seg
            h = catmull_rom(pts_h[i - 1], pts_h[i], pts_h[i + 1], pts_h[i + 2], t)
            tp = catmull_rom(pts_t[i - 1], pts_t[i], pts_t[i + 1], pts_t[i + 2], t)
            # Extend tip slightly outward so slash energy feels grander than physical blade
            tp_ext = h + (tp - h) * width_boost
            sub_h.append(h)
            sub_t.append(tp_ext)
    sub_h.append(hilts[-1])
    sub_t.append(hilts[-1] + (tips[-1] - hilts[-1]) * width_boost)

    mesh = bpy.data.meshes.new(f"{name}_Mesh")
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    obj.visible_shadow = False

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    n = len(sub_h)
    v_h = []
    v_t = []
    for i in range(n):
        u = i / max(1, n - 1)
        v_h.append((bm.verts.new(sub_h[i]), u))
        v_t.append((bm.verts.new(sub_t[i]), u))

    for i in range(n - 1):
        vh0, u0 = v_h[i]
        vh1, u1 = v_h[i + 1]
        vt0, _ = v_t[i]
        vt1, _ = v_t[i + 1]
        f = bm.faces.new((vh0, vt0, vt1, vh1))
        f.smooth = True
        for loop, uv_co in zip(f.loops, [(u0, 0.0), (u0, 1.0), (u1, 1.0), (u1, 0.0)]):
            loop[uv_layer].uv = uv_co

    bm.to_mesh(mesh)
    bm.free()

    mat, fade_sock = make_emissive_ribbon_material(f"{name}_Mat", core_color, edge_color, strength)
    mesh.materials.append(mat)

    for f in (1, max(1, start_frame - 1)):
        fade_sock.default_value = 0.0
        fade_sock.keyframe_insert("default_value", frame=f)
    fade_sock.default_value = 0.92
    fade_sock.keyframe_insert("default_value", frame=start_frame)
    fade_sock.default_value = 1.0
    fade_sock.keyframe_insert("default_value", frame=peak_frame)
    fade_sock.default_value = 0.0
    fade_sock.keyframe_insert("default_value", frame=end_frame)
    return obj


def build_shockwave_ring(name, center: Vector, start_frame: int, end_frame: int, color, max_radius=2.6, strength=9.5):
    bpy.ops.mesh.primitive_torus_add(
        major_radius=1.0, minor_radius=0.022, major_segments=64, minor_segments=12, location=center
    )
    ring = bpy.context.active_object
    ring.name = name
    ring.visible_shadow = False
    ring.data.polygons.foreach_set("use_smooth", [True] * len(ring.data.polygons))

    mat = bpy.data.materials.new(f"{name}_Mat")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    mix = nt.nodes.new("ShaderNodeMixShader")
    trans = nt.nodes.new("ShaderNodeBsdfTransparent")
    emis = nt.nodes.new("ShaderNodeEmission")
    emis.inputs["Color"].default_value = color
    emis.inputs["Strength"].default_value = strength
    nt.links.new(trans.outputs["BSDF"], mix.inputs[1])
    nt.links.new(emis.outputs["Emission"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    ring.data.materials.append(mat)

    fac = mix.inputs["Fac"]
    for f in (1, max(1, start_frame - 1)):
        fac.default_value = 0.0
        fac.keyframe_insert("default_value", frame=f)
        ring.scale = (0.05, 0.05, 0.05)
        ring.keyframe_insert("scale", frame=f)

    fac.default_value = 0.85
    fac.keyframe_insert("default_value", frame=start_frame)
    ring.scale = (0.28, 0.28, 0.14)
    ring.keyframe_insert("scale", frame=start_frame)

    mid = (start_frame + end_frame) // 2
    fac.default_value = 0.40
    fac.keyframe_insert("default_value", frame=mid)
    ring.scale = (max_radius * 0.68, max_radius * 0.68, 0.09)
    ring.keyframe_insert("scale", frame=mid)

    fac.default_value = 0.0
    fac.keyframe_insert("default_value", frame=end_frame)
    ring.scale = (max_radius, max_radius, 0.05)
    ring.keyframe_insert("scale", frame=end_frame)
    return ring


def build_spark_burst(
    name: str,
    origin: Vector,
    start_frame: int,
    count: int,
    color,
    speed_range=(3.5, 9.5),
    life_frames=18,
    strength=28.0,
    seed=1,
    up_bias=0.45,
):
    """Spawns real 3D physical elongated metallic spark streaks with gravity + velocity alignment."""
    rng = random.Random(seed)
    mat = bpy.data.materials.new(f"{name}_Mat")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    emis = nt.nodes.new("ShaderNodeEmission")
    emis.inputs["Color"].default_value = color
    emis.inputs["Strength"].default_value = strength
    nt.links.new(emis.outputs["Emission"], out.inputs["Surface"])

    # Shared tiny elongated diamond spark mesh
    smesh = bpy.data.meshes.new(f"{name}_SparkMesh")
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=1, radius=0.018)
    for v in bm.verts:
        v.co.y *= 5.5  # Stretched along velocity direction!
    bm.to_mesh(smesh)
    bm.free()
    smesh.materials.append(mat)

    g = Vector((0.0, 0.0, -9.8))
    dt = 1.0 / FPS

    for i in range(count):
        obj = bpy.data.objects.new(f"{name}_{i:02d}", smesh)
        bpy.context.scene.collection.objects.link(obj)
        obj.visible_shadow = False

        theta = rng.uniform(0.0, math.tau)
        phi = rng.uniform(-0.25, 0.95) + up_bias
        spd = rng.uniform(*speed_range)
        vel0 = Vector((
            math.cos(theta) * math.cos(phi),
            math.sin(theta) * math.cos(phi),
            max(0.15, math.sin(phi)),
        )).normalized() * spd

        # Hidden before start_frame
        obj.scale = (0.0001, 0.0001, 0.0001)
        obj.location = origin
        obj.keyframe_insert("scale", frame=max(1, start_frame - 1))
        obj.keyframe_insert("location", frame=max(1, start_frame - 1))

        p_life = rng.randint(max(6, life_frames - 5), life_frames + 4)
        for df in range(0, p_life + 1, 2):
            f = start_frame + df
            if f > TOTAL_FRAMES:
                break
            t = df * dt
            pos = origin + vel0 * t + 0.5 * g * (t * t)
            vel = vel0 + g * t
            if pos.z < 0.03:
                pos.z = 0.03
                vel.z = abs(vel.z) * 0.4
            obj.location = pos
            if vel.length > 1e-3:
                obj.rotation_euler = vel.to_track_quat("Y", "Z").to_euler()
            life_frac = df / float(p_life)
            sc = (1.0 - life_frac) ** 0.7 * rng.uniform(0.7, 1.35)
            obj.scale = (sc, sc * (1.0 + vel.length * 0.14), sc)
            obj.keyframe_insert("location", frame=f)
            obj.keyframe_insert("rotation_euler", frame=f)
            obj.keyframe_insert("scale", frame=f)

        end_f = min(TOTAL_FRAMES, start_frame + p_life + 1)
        obj.scale = (0.0001, 0.0001, 0.0001)
        obj.keyframe_insert("scale", frame=end_f)


def build_floating_embers(scene, count=45):
    """Ambient drifting desert gold & abyssal violet dust/embers in 3D space for rich parallax."""
    rng = random.Random(99)
    mats = []
    for nm, col in (("GoldEmberMat", (1.0, 0.65, 0.15, 1.0)), ("VoidEmberMat", (0.75, 0.22, 1.0, 1.0))):
        m = bpy.data.materials.new(nm)
        m.use_nodes = True
        m.node_tree.nodes.clear()
        o = m.node_tree.nodes.new("ShaderNodeOutputMaterial")
        e = m.node_tree.nodes.new("ShaderNodeEmission")
        e.inputs["Color"].default_value = col
        e.inputs["Strength"].default_value = 14.0
        m.node_tree.links.new(e.outputs["Emission"], o.inputs["Surface"])
        mats.append(m)

    for i in range(count):
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=1, radius=rng.uniform(0.012, 0.032))
        emb = bpy.context.active_object
        emb.name = f"Ember_{i:02d}"
        emb.visible_shadow = False
        emb.data.materials.append(mats[i % 2])

        p0 = Vector((rng.uniform(-4.5, 4.5), rng.uniform(-5.5, 7.5), rng.uniform(0.15, 3.2)))
        drift = Vector((rng.uniform(-0.8, 0.8), rng.uniform(-1.5, -0.3), rng.uniform(0.3, 1.2)))
        emb.location = p0
        emb.keyframe_insert("location", frame=1)
        emb.location = p0 + drift
        emb.keyframe_insert("location", frame=TOTAL_FRAMES)


# -----------------------------------------------------------------------------
# Main Choreography Builder (All Real Mocap + Vô Ảnh Đao 4-Phantom Barrage!)
# -----------------------------------------------------------------------------
def build_scene():
    t_start = time.time()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene

    configure_render_and_compositor(scene)
    action_lights = build_arena_environment(scene)
    build_floating_embers(scene)

    # ---- Load Real Bandai Namco Studio Mocap Clips (30 fps) ----
    lib = mr.BandaiMocapLibrary()
    bdir = REPO_ROOT / "mocap" / "bandai"
    lib.load_clip("dash_m", bdir / "dataset-1_dash_active_001.bvh")
    lib.load_clip("dash_n", bdir / "dataset-1_dash_angry_001.bvh")
    lib.load_clip("slash1", bdir / "dataset-1_slash_normal_001.bvh")   # Overhead explosive cleave (f45..85)
    lib.load_clip("slash2", bdir / "dataset-1_slash_normal_002.bvh")   # Low lunge rising cross-slash (f30..75)
    lib.load_clip("spin", bdir / "dataset-1_kick_normal_001.bvh")      # Dynamic 360 martial spin/evade (f44..82)
    lib.load_clip("recoil", bdir / "dataset-1_walk-back_active_001.bvh")

    # ---- Build Upgraded Characters (Real Meters, Rigid Weapons, Glowing Edges) ----
    murad = mr.build_upgraded_character(
        "murad",
        target_height=1.78,
        name_prefix="Murad",
        weapon_glow_color=(1.0, 0.70, 0.14, 1.0),
        weapon_glow_strength=14.0,
        armor_metallic_boost=0.22,
        armor_roughness_scale=0.72,
    )
    nakroth = mr.build_upgraded_character(
        "nakroth",
        target_height=1.86,
        name_prefix="Nakroth",
        weapon_glow_color=(0.80, 0.16, 1.0, 1.0),
        weapon_glow_strength=16.0,
        armor_metallic_boost=0.38,
        armor_roughness_scale=0.62,
    )

    ret_m = mr.CharacterRetargeter(murad["arm_obj"], lib)
    ret_n = mr.CharacterRetargeter(nakroth["arm_obj"], lib)

    # ---- Create 5 Translucent 3D Murad Phantom Clones (Deep Gold/Cyan Hologram — NO Whiteout!) ----
    phantoms = []
    phantom_specs = [
        ("TanAnh_Decoy", (1.0, 0.48, 0.04, 1.0), 4.6, 0.34),
        ("VoAnh_Clone1", (1.0, 0.54, 0.05, 1.0), 5.2, 0.38),
        ("VoAnh_Clone2", (0.08, 0.68, 1.0, 1.0), 5.0, 0.36),
        ("VoAnh_Clone3", (1.0, 0.45, 0.03, 1.0), 5.4, 0.38),
        ("VoAnh_Clone4", (1.0, 0.60, 0.08, 1.0), 5.8, 0.40),
    ]
    for pname, pcol, pemis, palpha in phantom_specs:
        pc = mr.create_phantom_clone(murad, pname, color=pcol, emission_strength=pemis, alpha=palpha)
        pc["retarget"] = mr.CharacterRetargeter(pc["arm_obj"], lib)
        phantoms.append(pc)

    # Track real 3D weapon positions for swept energy trails
    nak_r_hilts, nak_r_tips = [], []
    nak_l_hilts, nak_l_tips = [], []

    def hide_char(obj_mesh, frame, hidden: bool):
        obj_mesh.hide_render = hidden
        obj_mesh.hide_viewport = hidden
        obj_mesh.keyframe_insert("hide_render", frame=frame)
        obj_mesh.keyframe_insert("hide_viewport", frame=frame)

    def set_phantom_vis(pc, frame, strength: float):
        hidden = strength <= 0.05
        pc["mesh_obj"].hide_render = hidden
        pc["mesh_obj"].hide_viewport = hidden
        pc["mesh_obj"].keyframe_insert("hide_render", frame=frame)
        pc["mesh_obj"].keyframe_insert("hide_viewport", frame=frame)
        pc["emis_node"].inputs["Strength"].default_value = strength
        pc["emis_node"].inputs["Strength"].keyframe_insert("default_value", frame=frame)

    # Dual-wield arm clearance helper so Nakroth/Murad twin blades never clip each other!
    def dual_wield_spread(yaw_deg: float, spread_deg: float = 20.0, head_look_deg: float = 0.0):
        ym = rot_world("Z", yaw_deg)
        # Spread .R (+X local) outward & .L (-X local) outward cleanly
        out = {
            "UpperArm.R": ym @ rot_world("Z", spread_deg) @ ym.inverted(),
            "UpperArm.L": ym @ rot_world("Z", -spread_deg) @ ym.inverted(),
        }
        if abs(head_look_deg) > 0.1:
            out["Head"] = rot_world("Z", head_look_deg)
            out["Neck"] = rot_world("Z", head_look_deg * 0.45)
        return out

    # =========================================================================
    # ANIMATE ALL 90 FRAMES (3.0 SECONDS @ 30 FPS)
    # =========================================================================
    print("[Choreography] Retargeting real Bandai Namco mocap across 90 frames...")

    for f in range(1, TOTAL_FRAMES + 1):
        # ---------------------------------------------------------------------
        # 1. NAKROTH — ACT I CHASE (f1..30) -> ACT II CLEAVE (f31..53) -> ACT III HIT RECOIL (f54..90)
        # ---------------------------------------------------------------------
        if f <= 30:
            t = (f - 1) / 29.0
            # Surges aggressively from Y=+7.0 to Y=+0.55, closing fast on Murad!
            ny = lerp(7.0, 0.55, t ** 0.94)
            nx = lerp(0.35, 0.05, smoothstep(t))
            src_f = lerp(10.0, 44.0, t)
            s_nak = lib.sample_clip("dash_n", src_f, yaw_deg=2.0)
            extra_n = dual_wield_spread(2.0, spread_deg=14.0)
            ret_n.apply_pose(s_nak, world_xy=Vector((nx, ny, 0.0)), extra_world_rot=extra_n, frame=f)

        elif f <= 54:
            # Explosive leap + overhead twin-scythe cleave! (f31..54)
            # f31..36 blends dash_n -> slash1 windup (f44..56)
            # f37..44 peaks overhead (f57..68) with predatory lunge & jump arc
            # f45..54 slams down brutally (f69..84) at Y=-1.15!
            t = (f - 30) / 24.0
            ny = lerp(0.55, -1.15, ease_out_cubic(min(1.0, t * 1.15)))
            nx = lerp(0.05, 0.0, smoothstep(t))
            # Predatory short leap arc during windup (f33..43)
            jump_z = 0.24 * math.sin(clamp((f - 32) / 11.0) * math.pi) if 32 <= f <= 43 else 0.0
            slash_f = lerp(45.0, 84.0, clamp((f - 30) / 22.0))
            s_slash = lib.sample_clip("slash1", slash_f, yaw_deg=0.0)
            if f <= 35:
                s_dash = lib.sample_clip("dash_n", lerp(44.0, 50.0, (f - 30) / 5.0), yaw_deg=2.0)
                s_nak = mr.blend_samples(s_dash, s_slash, (f - 30) / 5.0)
            else:
                s_nak = s_slash
            # Spread arms wide during overhead windup -> scissor X-cleave on impact!
            sp = lerp(26.0, 12.0, smoothstep((f - 36) / 12.0))
            extra_n = dual_wield_spread(0.0, spread_deg=sp)
            ret_n.apply_pose(
                s_nak,
                world_xy=Vector((nx, ny, 0.0)),
                extra_world_rot=extra_n,
                frame=f,
                hips_z_offset=jump_z,
            )

            # Record real 3D weapon positions during the cleave (f39..49) for swept 3D purple slash ribbons!
            if 39 <= f <= 49:
                pb_n = nakroth["arm_obj"].pose.bones
                mw_n = nakroth["arm_obj"].matrix_world
                nak_r_hilts.append((mw_n @ pb_n["Weapon.R"].head).copy())
                nak_r_tips.append((mw_n @ pb_n["Weapon.R"].tail).copy())
                nak_l_hilts.append((mw_n @ pb_n["Weapon.L"].head).copy())
                nak_l_tips.append((mw_n @ pb_n["Weapon.L"].tail).copy())

        else:
            # ACT III: Nakroth gets caught in Murad's Vô Ảnh Đao multi-angle barrage!
            # Real hit-stagger & knockback from Y=-1.15 back to Y=+0.15!
            # Micro-hitstop at f74-75 (freezes/slows motion on final X-slash!)
            eff_f = f if f <= 74 else (74.3 if f == 75 else f - 0.7)
            t = (eff_f - 54.0) / 36.0
            # Sharp knockback bursts at phantom impact frames (f60, f64, f69, f75)!
            kb = (
                0.18 * smoothstep((eff_f - 59) / 4.0)
                + 0.22 * smoothstep((eff_f - 63) / 4.0)
                + 0.28 * smoothstep((eff_f - 68) / 4.0)
                + 0.62 * ease_out_cubic(clamp((eff_f - 74) / 14.0))
            )
            ny = -1.15 + kb
            nx = 0.14 * math.sin((eff_f - 54) * 0.42) * (1.0 - t * 0.5)
            yaw_n = 12.0 * math.sin((eff_f - 58) * 0.35) * (1.0 - t * 0.4)

            s_hold = lib.sample_clip("slash1", min(92.0, 84.0 + (eff_f - 54) * 0.6), yaw_deg=yaw_n)
            s_rec = lib.sample_clip("recoil", lerp(10.0, 46.0, clamp((eff_f - 58) / 30.0)), yaw_deg=yaw_n)
            s_nak = mr.blend_samples(s_hold, s_rec, clamp((eff_f - 57) / 8.0))

            # Snap torso backward at each phantom slash hit!
            hit_jolt = (
                math.exp(-((eff_f - 60.5) ** 2) / 3.0) * 16.0
                + math.exp(-((eff_f - 64.5) ** 2) / 3.0) * 20.0
                + math.exp(-((eff_f - 69.5) ** 2) / 3.5) * 22.0
                + math.exp(-((eff_f - 76.0) ** 2) / 8.0) * 32.0
            )
            extra_n = dual_wield_spread(yaw_n, spread_deg=24.0)
            extra_n["Spine"] = rot_world("X", -hit_jolt)
            extra_n["Head"] = rot_world("X", -hit_jolt * 0.7)
            ret_n.apply_pose(s_nak, world_xy=Vector((nx, ny, 0.0)), extra_world_rot=extra_n, frame=f)

        # ---------------------------------------------------------------------
        # 2. MURAD — ACT I SPRINT (f1..30) -> ACT II TÀN ẢNH DODGE (f31..55)
        #            -> ACT III PHANTOM VANISH (f56..74) -> FINISHER LANDING (f75..90)
        # ---------------------------------------------------------------------
        if f <= 30:
            hide_char(murad["mesh_obj"], f, False)
            t = (f - 1) / 29.0
            my = lerp(4.2, -0.75, t)
            mx = lerp(-0.20, 0.0, smoothstep(t))
            src_f = lerp(12.0, 46.0, t)
            # Glances back over shoulder at f22..30 spotting Nakroth!
            glance = -38.0 * smoothstep((f - 21) / 7.0)
            s_mur = lib.sample_clip("dash_m", src_f, yaw_deg=-3.0)
            extra_m = dual_wield_spread(-3.0, spread_deg=16.0, head_look_deg=glance)
            ret_m.apply_pose(s_mur, world_xy=Vector((mx, my, 0.0)), extra_world_rot=extra_m, frame=f)

        elif f <= 41:
            # Sharp combat brake & pivot right before Nakroth's cleave lands!
            hide_char(murad["mesh_obj"], f, False)
            t = (f - 30) / 11.0
            my = lerp(-0.75, -1.55, ease_out_cubic(t))
            mx = lerp(0.0, -0.25, smoothstep(t))
            yaw_m = lerp(-3.0, 145.0, smoothstep(t))
            s_dash = lib.sample_clip("dash_m", lerp(46.0, 56.0, t), yaw_deg=yaw_m)
            s_coil = lib.sample_clip("slash2", lerp(36.0, 48.0, t), yaw_deg=yaw_m)
            s_mur = mr.blend_samples(s_dash, s_coil, smoothstep(t))
            extra_m = dual_wield_spread(yaw_m, spread_deg=20.0)
            ret_m.apply_pose(s_mur, world_xy=Vector((mx, my, 0.0)), extra_world_rot=extra_m, frame=f)

        elif f <= 57:
            # EXPLOSIVE TÀN ẢNH EVASIVE SIDESTEP (f42..51) -> COIL FOR VÔ ẢNH ĐAO (f52..57)!
            hide_char(murad["mesh_obj"], f, False)
            t_dodge = clamp((f - 41) / 8.0)
            mx = lerp(-0.25, -1.65, ease_out_cubic(t_dodge))
            my = lerp(-1.55, -2.15, ease_out_cubic(t_dodge))
            yaw_m = lerp(145.0, 152.0, t_dodge)  # Facing straight back toward Nakroth at (0, -1.15)!
            # Dynamic low-crouch counter coil (slash2 f48..54)
            slash_f = lerp(47.0, 55.0, clamp((f - 41) / 16.0))
            s_mur = lib.sample_clip("slash2", slash_f, yaw_deg=yaw_m)
            # Slight lean into sidestep dash
            extra_m = dual_wield_spread(yaw_m, spread_deg=24.0)
            ret_m.apply_pose(s_mur, world_xy=Vector((mx, my, 0.0)), extra_world_rot=extra_m, frame=f)

        elif f <= 74:
            # Murad enters Vô Ảnh Đao (untargetable phantom speed-state!)
            # Real solid body vanishes into golden light while 4 Phantom Clones slash from all angles!
            hide_char(murad["mesh_obj"], f, True)
            # Keep solid Murad moving cleanly to his finisher emergence spot
            t_dash = (f - 57) / 17.0
            mx = lerp(-1.65, 1.35, smoothstep(t_dash))
            my = lerp(-2.15, -2.85, smoothstep(t_dash))
            s_mur = lib.sample_clip("slash2", lerp(56.0, 64.0, t_dash), yaw_deg=-148.0)
            ret_m.apply_pose(s_mur, world_xy=Vector((mx, my, 0.0)), frame=f)

        else:
            # ACT III FINISHER (f75..90): Solid Murad materializes cleanly in iconic wide-blade follow-through!
            hide_char(murad["mesh_obj"], f, False)
            t_fin = clamp((f - 74) / 16.0)
            # Crisp deceleration slide into hero stance at (+1.45, -2.95) angled dramatically!
            mx = lerp(1.05, 1.48, ease_out_cubic(t_fin))
            my = lerp(-2.35, -3.05, ease_out_cubic(t_fin))
            yaw_m = lerp(-135.0, -148.0, ease_out_cubic(t_fin))
            # Follow-through of real rising cross-slash (slash2 f62 -> 78) then badass assassin hold!
            slash_f = lerp(61.0, 77.0, ease_out_cubic(t_fin))
            s_mur = lib.sample_clip("slash2", slash_f, yaw_deg=yaw_m)
            # Open both scimitars wide in triumphant finisher silhouette!
            extra_m = dual_wield_spread(yaw_m, spread_deg=34.0, head_look_deg=24.0)
            ret_m.apply_pose(s_mur, world_xy=Vector((mx, my, 0.0)), extra_world_rot=extra_m, frame=f)

        # ---------------------------------------------------------------------
        # 3. THE 5 ARTICULATED 3D MURAD PHANTOM CLONES!
        # ---------------------------------------------------------------------
        # --- Clone 0: Tàn Ảnh Dodge Decoy (appears f41..52 right where Nakroth slashes!) ---
        if 41 <= f <= 52:
            strength = 4.6 * math.sin(clamp((f - 40.5) / 12.0) * math.pi)
            set_phantom_vis(phantoms[0], f, strength)
            # Frozen crouched dodge pose right in the path of Nakroth's scythe!
            s_dec = lib.sample_clip("slash2", 46.0, yaw_deg=140.0)
            phantoms[0]["retarget"].apply_pose(
                s_dec,
                world_xy=Vector((-0.18, -1.52, 0.0)),
                extra_world_rot=dual_wield_spread(140.0, spread_deg=22.0),
                frame=f,
            )
        else:
            set_phantom_vis(phantoms[0], f, 0.0)

        # --- Clones 1..4: VÔ ẢNH ĐAO MULTI-DIRECTIONAL PHANTOM SLASH BARRAGE! ---
        # Each phantom dashes RIGHT THROUGH Nakroth's position (~(0, -1.0)) from a distinct 3D angle
        # performing real Bandai Namco sword slash mocap!
        nak_center = Vector((0.0, -0.95, 0.0))
        barrage_cfg = [
            # (clone_idx, f_start, f_end, clip, clip_f0, clip_f1, start_offset, end_offset, yaw_deg, z_arc)
            (1, 56, 67, "slash2", 48.0, 72.0, Vector((-1.45, -1.65, 0)), Vector((1.15, -0.35, 0)), -125.0, 0.05),
            (2, 60, 71, "slash1", 56.0, 82.0, Vector((1.35, -0.25, 0)), Vector((-1.20, -1.55, 0)), 58.0, 0.28),
            (3, 64, 75, "slash2", 48.0, 74.0, Vector((1.25, -1.85, 0)), Vector((-1.15, -0.15, 0)), 132.0, 0.08),
            (4, 68, 80, "slash1", 58.0, 84.0, Vector((-1.30, -0.20, 0)), Vector((1.20, -1.85, 0)), -42.0, 0.35),
        ]
        for idx, fs, fe, ckey, cf0, cf1, p_start, p_end, cyaw, z_arc in barrage_cfg:
            pc = phantoms[idx]
            if fs <= f <= fe:
                u = (f - fs) / float(fe - fs)
                # Fast flash-in, bright peak during slash, smooth dissolve
                env = math.sin(u * math.pi) ** 0.55
                set_phantom_vis(pc, f, 5.2 * env)
                pos = p_start.lerp(p_end, ease_out_cubic(u))
                z_hop = z_arc * math.sin(u * math.pi)
                cf = lerp(cf0, cf1, u)
                sp = lib.sample_clip(ckey, cf, yaw_deg=cyaw)
                pc["retarget"].apply_pose(
                    sp,
                    world_xy=pos,
                    extra_world_rot=dual_wield_spread(cyaw, spread_deg=26.0),
                    frame=f,
                    hips_z_offset=z_hop,
                )
            else:
                set_phantom_vis(pc, f, 0.0)

        # ---------------------------------------------------------------------
        # 4. DYNAMIC COMBAT POINT LIGHTS (Light up armor & wet stone floor!)
        # ---------------------------------------------------------------------
        # Nakroth's purple cleave flare (f38..54)
        l_nak = action_lights["nakroth_cleave"]
        l_nak.location = (0.0, -1.35, 0.95)
        e_nak = 450.0 * math.exp(-((f - 45.0) ** 2) / 14.0) if 36 <= f <= 56 else 0.0
        l_nak.data.energy = e_nak
        l_nak.location = l_nak.location
        l_nak.data.keyframe_insert("energy", frame=f)

        # Murad's Vô Ảnh Đao golden storm pulsing light (f55..84)
        l_mur = action_lights["murad_counter"]
        l_mur.location = (0.15 * math.sin(f * 0.7), -1.05, 1.25)
        if 55 <= f <= 85:
            pulse = 0.65 + 0.35 * abs(math.sin((f - 55) * 0.65))
            env = smoothstep((f - 55) / 5.0) * (1.0 - smoothstep((f - 76) / 9.0))
            e_mur = 500.0 * pulse * env
        else:
            e_mur = 0.0
        l_mur.data.energy = e_mur
        l_mur.keyframe_insert("location", frame=f)
        l_mur.data.keyframe_insert("energy", frame=f)

        # Punchy controlled impact flash on Hitstop Final X-Slash (f73..78) & Cleave Impact (f44..47)
        l_fl = action_lights["clash_flash"]
        if 43 <= f <= 48:
            l_fl.location = (0.0, -1.45, 0.65)
            l_fl.data.color = (0.88, 0.32, 1.0)
            l_fl.data.energy = 620.0 * math.exp(-((f - 45.0) ** 2) / 2.2)
        elif 72 <= f <= 79:
            l_fl.location = (0.0, -0.90, 1.15)
            l_fl.data.color = (1.0, 0.74, 0.22)
            l_fl.data.energy = 780.0 * math.exp(-((f - 74.5) ** 2) / 3.0)
        else:
            l_fl.data.energy = 0.0
        l_fl.keyframe_insert("location", frame=f)
        l_fl.data.keyframe_insert("color", frame=f)
        l_fl.data.keyframe_insert("energy", frame=f)

    # =========================================================================
    # 5. TRUE 3D COMBAT VFX (SWEPT SLASH RIBBONS, SHOCKWAVES, SPARK BURSTS!)
    # =========================================================================
    print("[VFX] Generating 3D swept blade ribbons, crescent arcs, shockwaves & spark bursts...")

    # Nakroth's crisp twin-scythe abyssal X-cleave arcs (sleek, deep violet-crimson, no blocky sweep corner!)
    build_3d_crescent_slash(
        "Nakroth_CleaveArc_R", Vector((0.14, -1.32, 1.15)),
        radius=1.55, width=0.30, arc_deg=155, euler_rot=(18, 82, -78),
        start_frame=42, peak_frame=45, end_frame=53,
        core_color=(1.0, 0.62, 1.0, 1.0), edge_color=(0.55, 0.04, 1.0, 1.0), strength=11.5,
    )
    build_3d_crescent_slash(
        "Nakroth_CleaveArc_L", Vector((-0.14, -1.32, 1.12)),
        radius=1.48, width=0.28, arc_deg=150, euler_rot=(-22, 84, -95),
        start_frame=42, peak_frame=45, end_frame=53,
        core_color=(1.0, 0.55, 0.92, 1.0), edge_color=(0.75, 0.03, 0.55, 1.0), strength=10.5,
    )
    build_shockwave_ring(
        "Nakroth_GroundImpactRing", Vector((0.0, -1.45, 0.04)),
        start_frame=45, end_frame=56, color=(0.68, 0.08, 1.0, 1.0), max_radius=2.4, strength=9.0,
    )
    build_spark_burst(
        "Nakroth_ImpactSparks", Vector((0.0, -1.45, 0.14)),
        start_frame=45, count=38, color=(0.95, 0.35, 1.0, 1.0),
        speed_range=(3.5, 9.5), life_frames=16, strength=18.0, seed=11, up_bias=0.65,
    )

    # Murad's Tàn Ảnh golden dodge flare ring (f42..51)
    build_shockwave_ring(
        "Murad_DodgeRing", Vector((-0.25, -1.55, 0.05)),
        start_frame=42, end_frame=52, color=(1.0, 0.52, 0.04, 1.0), max_radius=1.7, strength=8.5,
    )

    # Murad's VÔ ẢNH ĐAO — 5 Razor-Sharp Crossing 3D Golden-Amber & Cyan Crescent Slash Arcs!
    vo_anh_slashes = [
        ("VoAnh_Slash1", Vector((0.0, -1.05, 1.05)), 1.75, 0.30, 165, (28, -18, 15), 58, 61, 70, (1.0, 0.88, 0.48, 1.0), (1.0, 0.42, 0.02, 1.0)),
        ("VoAnh_Slash2", Vector((0.0, -0.98, 1.22)), 1.85, 0.32, 175, (-34, 42, -135), 62, 65, 75, (0.62, 0.94, 1.0, 1.0), (0.05, 0.58, 1.0, 1.0)),
        ("VoAnh_Slash3", Vector((0.0, -0.92, 0.92)), 1.90, 0.30, 170, (14, 16, 115), 66, 69, 79, (1.0, 0.86, 0.42, 1.0), (1.0, 0.40, 0.02, 1.0)),
        ("VoAnh_Slash4", Vector((0.0, -0.82, 1.18)), 2.00, 0.34, 185, (-42, -32, -52), 70, 74, 85, (1.0, 0.90, 0.54, 1.0), (1.0, 0.48, 0.03, 1.0)),
        ("VoAnh_FinalX", Vector((0.0, -0.78, 1.12)), 2.08, 0.36, 190, (44, 24, 40), 73, 75, 87, (1.0, 0.92, 0.60, 1.0), (1.0, 0.50, 0.04, 1.0)),
    ]
    for sname, sc, sr, sw, sa, srot, fs, fp, fe, ccore, cedge in vo_anh_slashes:
        build_3d_crescent_slash(sname, sc, sr, sw, sa, srot, fs, fp, fe, ccore, cedge, strength=11.5)

    # Vô Ảnh Vực golden arena shockwave ring + multi-burst golden sparks on every slash hit!
    build_shockwave_ring(
        "VoAnh_DomainRing", Vector((0.0, -0.95, 0.04)),
        start_frame=57, end_frame=84, color=(1.0, 0.50, 0.04, 1.0), max_radius=3.3, strength=8.0,
    )
    build_spark_burst(
        "VoAnh_Sparks1", Vector((0.0, -1.05, 1.05)),
        start_frame=60, count=26, color=(1.0, 0.68, 0.10, 1.0),
        speed_range=(4.0, 10.0), life_frames=14, strength=16.0, seed=21, up_bias=0.30,
    )
    build_spark_burst(
        "VoAnh_Sparks2", Vector((0.0, -0.95, 1.15)),
        start_frame=65, count=26, color=(0.25, 0.85, 1.0, 1.0),
        speed_range=(4.5, 11.0), life_frames=14, strength=15.0, seed=31, up_bias=0.35,
    )
    build_spark_burst(
        "VoAnh_FinalSparks", Vector((0.0, -0.80, 1.12)),
        start_frame=74, count=52, color=(1.0, 0.72, 0.14, 1.0),
        speed_range=(4.5, 12.5), life_frames=18, strength=20.0, seed=41, up_bias=0.35,
    )

    # =========================================================================
    # 6. CINEMATIC 3D ACTION CAMERA (Low Chase -> Whip-Orbit -> Hero Finisher!)
    # =========================================================================
    cam_data = bpy.data.cameras.new("ActionCam")
    cam_data.lens = 34.0
    cam_data.clip_start = 0.1
    cam_data.clip_end = 120.0
    cam_data.dof.use_dof = True
    cam_data.dof.aperture_fstop = 3.2
    cam = bpy.data.objects.new("ActionCam", cam_data)
    scene.collection.objects.link(cam)
    scene.camera = cam

    # Camera focus target empty (smoothly tracks action center)
    focus_empty = bpy.data.objects.new("CamFocus", None)
    scene.collection.objects.link(focus_empty)
    cam_data.dof.focus_object = focus_empty

    rng_cam = random.Random(77)

    for f in range(1, TOTAL_FRAMES + 1):
        if f <= 30:
            # Shot 1: Low dynamic tracking camera racing diagonally ahead-right of the chase!
            t = (f - 1) / 29.0
            murad_y = lerp(4.2, -0.75, t)
            nak_y = lerp(7.0, 0.55, t ** 0.94)
            cam_pos = Vector((lerp(2.75, 2.35, t), murad_y - lerp(1.9, 2.3, t), lerp(0.95, 0.82, t)))
            look_at = Vector((0.05, (murad_y * 0.55 + nak_y * 0.45), 1.02))
            lens = lerp(34.0, 32.0, t)
            shake = 0.028  # Subtle exhilarating sprint energy

        elif f <= 52:
            # Shot 2: Dramatic low-angle sweep around Nakroth's cleave & Murad's golden Tàn Ảnh dodge!
            t = (f - 30) / 22.0
            ts = smoothstep(t)
            cam_pos = Vector((
                lerp(2.35, 1.55, ts),
                lerp(-3.05, -4.75, ts),
                lerp(0.82, 1.12, ts),
            ))
            look_at = Vector((lerp(-0.15, -0.45, ts), lerp(-1.15, -1.50, ts), lerp(1.05, 1.00, ts)))
            lens = lerp(32.0, 36.0, ts)
            # Strong impact tremor when Nakroth's cleave smashes ground at f45!
            shake = 0.12 * math.exp(-((f - 45.5) ** 2) / 5.0) + 0.015

        elif f <= 75:
            # Shot 3A: High-speed 115-degree cinematic orbit around Nakroth during Vô Ảnh Đao storm!
            t = (f - 52) / 23.0
            ts = ease_in_out_cubic(t)
            ang = math.radians(lerp(-65.0, -155.0, ts))  # Orbits smoothly from front-right -> front-left!
            rad = lerp(4.15, 3.65, math.sin(t * math.pi))
            orbit_center = Vector((0.0, -1.05, 0.0))
            cam_pos = Vector((
                orbit_center.x + math.cos(ang) * rad,
                orbit_center.y + math.sin(ang) * rad,
                lerp(1.12, 1.55, math.sin(t * math.pi * 0.85)),
            ))
            look_at = Vector((0.0, -1.05, 1.08))
            lens = lerp(36.0, 29.0, math.sin(t * math.pi))  # Wide epic scale for 4-phantom barrage!
            # Hit-synced impact camera shakes!
            shake = (
                0.07 * math.exp(-((f - 60.5) ** 2) / 2.5)
                + 0.08 * math.exp(-((f - 65.0) ** 2) / 2.5)
                + 0.09 * math.exp(-((f - 69.5) ** 2) / 2.5)
                + 0.16 * math.exp(-((f - 74.5) ** 2) / 3.5)
            )

        else:
            # Shot 3B: Classic cinema wide two-shot — full-body Murad foreground-right & staggered Nakroth midground-left!
            t = (f - 75) / 15.0
            ts = ease_out_cubic(t)
            cam_pos = Vector((
                lerp(-0.95, -0.45, ts),
                lerp(-5.45, -5.85, ts),
                lerp(1.18, 1.04, ts),
            ))
            look_at = Vector((lerp(0.65, 0.72, ts), lerp(-1.55, -1.65, ts), lerp(0.96, 0.94, ts)))
            lens = lerp(33.0, 38.0, ts)  # Smooth heroic push-in!
            shake = 0.04 * math.exp(-((f - 75.5) ** 2) / 4.0)

        # Apply deterministic micro camera shake
        if shake > 0.001:
            cam_pos += Vector((
                rng_cam.uniform(-shake, shake),
                rng_cam.uniform(-shake, shake),
                rng_cam.uniform(-shake, shake) * 0.7,
            ))

        cam.location = cam_pos
        cam.rotation_euler = (look_at - cam_pos).to_track_quat("-Z", "Y").to_euler()
        cam_data.lens = lens
        focus_empty.location = look_at

        cam.keyframe_insert("location", frame=f)
        cam.keyframe_insert("rotation_euler", frame=f)
        cam_data.keyframe_insert("lens", frame=f)
        focus_empty.keyframe_insert("location", frame=f)

    # Save .blend project so we can iterate or inspect in Blender anytime!
    bpy.ops.wm.save_as_mainfile(filepath=str(BLEND_PATH))
    print(f"[Scene] Built and saved {BLEND_PATH} in {time.time() - t_start:.1f}s")
    return scene


def render_frames(scene):
    frames_to_render = PREVIEW_FRAMES if MODE == "preview" else list(range(1, TOTAL_FRAMES + 1))
    print(f"[Render] Starting {MODE.upper()} render: {len(frames_to_render)} frames at {scene.render.resolution_x}x{scene.render.resolution_y} ({scene.cycles.samples} samples, Cycles Metal GPU)...")
    t0 = time.time()
    for idx, f in enumerate(frames_to_render, 1):
        tf = time.time()
        scene.frame_set(f)
        out_path = FRAMES_DIR / f"frame_{f:03d}.png"
        scene.render.filepath = str(out_path)
        bpy.ops.render.render(write_still=True)
        print(f"  [{idx:2d}/{len(frames_to_render)}] Frame {f:03d} -> {out_path.name} ({time.time() - tf:.2f}s)")
    print(f"[Render] Complete! Total render time: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    sc = build_scene()
    render_frames(sc)
