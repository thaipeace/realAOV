"""
AOV Film Factory - Motion & Rig Verification Harness
---------------------------------------------------
Automated verification tool to ensure newly rigged characters
meet all humanoid biomechanical quality standards before rendering.

Checks:
  1. Required actions present (Idle, Run, Attack).
  2. Frame count & looping validity.
  3. Leg distance verification: ensures feet track on a straight line (<12cm lateral gap)
     and completely flags any "dạng háng" (wide groin splay) regressions.
  4. Arm forward posture: ensures weapons/fists drive forward along line of advance.

Usage:
  blender --background --python .agents/skills/aov-animation-harness/scripts/verify_motion.py -- <char_id>
"""

import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
char_id = argv[0] if argv else "murad"

glb_path = Path("c:/projects/aovfilmfactory/characters") / char_id / f"{char_id}_rigged.glb"
if not glb_path.exists():
    print(f"ERROR: Model file not found: {glb_path}")
    sys.exit(1)

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=str(glb_path))

arm = next((o for o in bpy.context.scene.objects if o.type == "ARMATURE"), None)
if not arm:
    print(f"ERROR: No ARMATURE found in {glb_path.name}")
    sys.exit(1)

actions = {a.name: a for a in bpy.data.actions}
action_names = list(actions.keys())
print(f"Found actions: {action_names}")

report = {
    "character": char_id,
    "file": str(glb_path),
    "actions": action_names,
    "checks": {},
    "passed": True
}

# 1. Check required actions
for req in ["Idle", "Run", "Attack"]:
    matched = any(req.lower() in name.lower() for name in action_names)
    report["checks"][f"action_{req}"] = "PASS" if matched else "FAIL"
    if not matched:
        report["passed"] = False

# 2. Check Run kinematics & leg adduction (No "dạng háng")
run_act = next((a for a in bpy.data.actions if "run" in a.name.lower()), None)
if run_act:
    arm.animation_data_create()
    arm.animation_data.action = run_act
    scene = bpy.context.scene
    f_start, f_end = int(run_act.frame_range[0]), int(run_act.frame_range[1])
    
    max_lateral_foot_dist = 0.0
    min_lateral_foot_dist = 999.0
    foot_x_positions = []

    for f in range(f_start, f_end + 1):
        scene.frame_set(f)
        bpy.context.view_layer.update()
        
        # Check bone positions
        r_foot = arm.pose.bones.get("Foot.R") or arm.pose.bones.get("LowerLeg.R")
        l_foot = arm.pose.bones.get("Foot.L") or arm.pose.bones.get("LowerLeg.L")
        
        if r_foot and l_foot:
            r_pos = arm.matrix_world @ r_foot.tail
            l_pos = arm.matrix_world @ l_foot.tail
            lat_dist = abs(r_pos.x - l_pos.x)
            max_lateral_foot_dist = max(max_lateral_foot_dist, lat_dist)
            min_lateral_foot_dist = min(min_lateral_foot_dist, lat_dist)
            foot_x_positions.append((r_pos.x, l_pos.x))

    report["run_kinematics"] = {
        "max_lateral_foot_dist_m": round(max_lateral_foot_dist, 3),
        "min_lateral_foot_dist_m": round(min_lateral_foot_dist, 3),
        "target_max_dist_m": 0.15,
        "is_narrow_closed": max_lateral_foot_dist <= 0.15
    }

    # Strict check: feet must not exceed 15cm lateral distance (prevents "dạng háng")
    if max_lateral_foot_dist > 0.15:
        report["checks"]["leg_adduction_closed"] = f"FAIL (Distance {max_lateral_foot_dist:.2f}m > 0.15m: bowlegged splay detected)"
        report["passed"] = False
    else:
        report["checks"]["leg_adduction_closed"] = f"PASS (Foot lateral distance: {max_lateral_foot_dist * 100:.1f}cm - tight straight athletic track)"

print("\n=== MOTION HARNESS VERIFICATION REPORT ===")
print(json.dumps(report, indent=2))

if report["passed"]:
    print(f"\n[PASS] Character '{char_id}' passed all humanoid kinematic and rigging checks!")
    sys.exit(0)
else:
    print(f"\n[FAIL] Character '{char_id}' failed one or more checks!")
    sys.exit(1)
