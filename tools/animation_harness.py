"""
AOV Film Factory - Universal Humanoid Animation Harness
-------------------------------------------------------
Reusable animation synthesis engine for AOV characters in Blender.

Solves the core humanoid rigging & animation challenges:
  1. Automatic Adduction Calculation:
     AI meshes (TRELLIS/Rodin) are generated in wide A-poses (feet 30-40cm apart).
     This harness measures the rest pose joint angles and automatically computes
     the World-Y adduction angle required to align the thighs, knees, and feet
     directly under the hip joints (~8-10cm apart), completely eliminating "dạng háng"
     (bowlegged splay) without causing knock-knee pinch.
  2. Combat Run Generator:
     Athletic forward glide (32° lean), counter-twisting spine, head horizon lock,
     straight-track knee flexion (heel tuck 85°), and forward-pumping arms with weapon alignment.
  3. Combat Attack Generator:
     Explosive forward combat lunge, anticipation coil, wide sweeping slash, apex follow-through,
     and step recovery with net forward progression.
  4. Combat Idle Generator:
     Controlled respiratory cycle with micro-sways.
"""

import math
from mathutils import Matrix, Quaternion, Vector

# World coordinate unit vectors
X_AXIS = (1.0, 0.0, 0.0)  # Lateral (Right = +X, Left = -X)
Y_AXIS = (0.0, 1.0, 0.0)  # Forward-Backward (+Y = Backward, -Y = Forward)
Z_AXIS = (0.0, 0.0, 1.0)  # Vertical (+Z = Up, -Z = Down)

FWD_SIGN = -1.0  # Positive world-X rotation swings a downward limb backward; negative swings forward


class AnimationHarness:
    """Rig-agnostic animation builder for humanoid armatures."""

    def __init__(self, arm_obj, mesh_height, joints_3d=None):
        self.arm_obj = arm_obj
        self.pb = arm_obj.pose.bones
        self.mesh_h = mesh_height
        self.joints = joints_3d or {}
        self.tracks = []
        self._calculate_adduction_angles()

    def _calculate_adduction_angles(self):
        """
        Calculates the exact World-Y adduction angle needed to straighten the legs
        from an A-pose into a straight, narrow athletic tracking line.
        """
        # If joints dict is provided, calculate geometrically from hip-knee-ankle
        if "r_hip" in self.joints and "r_ankle" in self.joints:
            r_hip = self.joints["r_hip"]
            r_ankle = self.joints["r_ankle"]
            dx = r_ankle.x - r_hip.x
            dz = abs(r_ankle.z - r_hip.z)
            # Angle in degrees that the leg slants outward in rest pose
            angle_r = math.degrees(math.atan2(dx, max(dz, 1e-3)))
            # Add small 0.8 deg margin to bring feet slightly closer for combat sprint
            self.add_r_y = round(angle_r + 0.8, 1)
        else:
            # Fallback to standard athletic adduction if joints not given
            self.add_r_y = 15.5

        if "l_hip" in self.joints and "l_ankle" in self.joints:
            l_hip = self.joints["l_hip"]
            l_ankle = self.joints["l_ankle"]
            dx = abs(l_ankle.x - l_hip.x)
            dz = abs(l_ankle.z - l_hip.z)
            angle_l = math.degrees(math.atan2(dx, max(dz, 1e-3)))
            self.add_l_y = round(-(angle_l + 0.8), 1)
        else:
            self.add_l_y = -15.5

        print(f"[AnimationHarness] Auto-adduction angles: UpperLeg.R Y={self.add_r_y}°, UpperLeg.L Y={self.add_l_y}°")

    def rest_rot(self, bone_name):
        return self.arm_obj.data.bones[bone_name].matrix_local.to_3x3()

    def rot_world_composite(self, bone_name, rotations):
        """
        Computes local quaternion from sequential world-axis rotations.
        Rotations are applied in list order (right-multiplied).
        Example: [(X, pitch), (Y, adduction)] applies adduction first, then pitch.
        """
        q_total = Quaternion((1.0, 0.0, 0.0, 0.0))
        inv_rest = self.rest_rot(bone_name).inverted()
        for axis_world, deg in rotations:
            if abs(deg) > 1e-4:
                ax_local = (inv_rest @ Vector(axis_world)).normalized()
                q_axis = Quaternion(ax_local, math.radians(deg))
                q_total = q_total @ q_axis
        return q_total

    def key_rot(self, bone_name, frame, rotations):
        if bone_name not in self.pb:
            return
        if isinstance(rotations, tuple) and len(rotations) == 2 and isinstance(rotations[1], (int, float)):
            rotations = [rotations]
        self.pb[bone_name].rotation_quaternion = self.rot_world_composite(bone_name, rotations)
        self.pb[bone_name].keyframe_insert("rotation_quaternion", frame=frame)

    def key_loc(self, bone_name, frame, vec):
        if bone_name not in self.pb:
            return
        self.pb[bone_name].location = vec
        self.pb[bone_name].keyframe_insert("location", frame=frame)

    def reset_pose(self):
        for p in self.pb:
            p.rotation_quaternion = Quaternion((1.0, 0.0, 0.0, 0.0))
            p.location = (0.0, 0.0, 0.0)

    def new_action(self, bpy_data, name):
        self.reset_pose()
        act = bpy_data.actions.new(name)
        self.arm_obj.animation_data_create()
        self.arm_obj.animation_data.action = act
        return act

    # -------------------------------------------------------------------------
    # ACTION: Idle
    # -------------------------------------------------------------------------
    def build_idle_action(self, bpy_data, name="Idle", frames=48):
        """Standard breathing & combat readiness idle loop."""
        act = self.new_action(bpy_data, name)
        for f, s in ((1, 0.0), (frames // 2, 1.0), (frames, 0.0)):
            self.key_rot("Spine", f, (X_AXIS, 3.0 * s))
            self.key_rot("Head", f, (X_AXIS, -2.5 * s))
            self.key_rot("UpperArm.R", f, [(Y_AXIS, 12.0 * s), (X_AXIS, -3.0 * s)])
            self.key_rot("UpperArm.L", f, [(Y_AXIS, -12.0 * s), (X_AXIS, -3.0 * s)])
            self.key_loc("Hips", f, Vector((0.0, 0.0, -0.005 * s * self.mesh_h)))
        self.tracks.append(act)
        return act

    # -------------------------------------------------------------------------
    # ACTION: Run (Closed Legs, Athletic Glide, Forward Arm Drive)
    # -------------------------------------------------------------------------
    def build_run_action(
        self,
        bpy_data,
        name="Run",
        frames=24,
        stride_deg=48.0,
        spine_lean=32.0,
        has_weapons=True
    ):
        """
        Universal closed-leg combat sprint loop.
        Guarantees:
          - No bowlegged splay ("dạng háng") via calibrated World-Y adduction.
          - High knee flexion and clean heel tuck.
          - Pelvis bobbing & spine counter-twist.
          - Forward-driving arms and blades aligned along line of advance.
        """
        act = self.new_action(bpy_data, name)
        SW = stride_deg

        for f in range(1, frames + 2):
            ph = 2.0 * math.pi * (f - 1) / float(frames)
            s = math.sin(ph)
            c = math.cos(ph)

            # 1. Forward Spine Lean + Core Counter-twist
            self.key_rot("Spine", f, [(X_AXIS, spine_lean), (Z_AXIS, 6.0 * s)])
            self.key_rot("Neck", f, (X_AXIS, 10.0))
            self.key_rot("Head", f, [(X_AXIS, -(spine_lean + 4.0)), (Z_AXIS, -4.0 * s)])

            # 2. Pelvis Low Center of Gravity & Double-frequency Bob
            hip_bob = -0.02 * self.mesh_h * (0.5 + 0.5 * math.sin(2.0 * ph))
            self.key_loc("Hips", f, Vector((0.0, 0.0, -0.04 * self.mesh_h + hip_bob)))

            # 3. Closed Leg Tracking (Adduction on Y + Sagittal Pitch on X)
            r_thigh = FWD_SIGN * SW * s
            l_thigh = -FWD_SIGN * SW * s
            self.key_rot("UpperLeg.R", f, [(X_AXIS, r_thigh), (Y_AXIS, self.add_r_y)])
            self.key_rot("UpperLeg.L", f, [(X_AXIS, l_thigh), (Y_AXIS, self.add_l_y)])

            # Knees: Deep flexion when swinging forward (heel tuck), straight on push-off
            r_knee_x = -FWD_SIGN * 85.0 * max(0.0, s) - FWD_SIGN * 12.0 * max(0.0, -c)
            l_knee_x = -FWD_SIGN * 85.0 * max(0.0, -s) - FWD_SIGN * 12.0 * max(0.0, c)
            self.key_rot("LowerLeg.R", f, (X_AXIS, r_knee_x))
            self.key_rot("LowerLeg.L", f, (X_AXIS, l_knee_x))

            # Feet: Dorsiflex on forward swing, plantar flex on push-off
            self.key_rot("Foot.R", f, (X_AXIS, FWD_SIGN * -18.0 * s))
            self.key_rot("Foot.L", f, (X_AXIS, FWD_SIGN * 18.0 * s))

            # 4. Shoulders & Arms: High amplitude forward pumping
            # Clavicles: Leading shoulder drives forward into the sprint
            self.key_rot("Clav.R", f, [(Y_AXIS, 8.0), (Z_AXIS, -14.0 * s)])
            self.key_rot("Clav.L", f, [(Y_AXIS, -8.0), (Z_AXIS, -14.0 * s)])

            # UpperArms: Large forward-backward swing
            r_arm_x = -10.0 + 38.0 * s
            l_arm_x = -10.0 - 38.0 * s
            self.key_rot("UpperArm.R", f, [(X_AXIS, r_arm_x), (Y_AXIS, 24.0), (Z_AXIS, -12.0)])
            self.key_rot("UpperArm.L", f, [(X_AXIS, l_arm_x), (Y_AXIS, -24.0), (Z_AXIS, 12.0)])

            # LowerArms: Elbows flexed forward, driving blades/fists along line of sight
            r_elbow = -65.0 + 20.0 * s
            l_elbow = 65.0 + 20.0 * s
            self.key_rot("LowerArm.R", f, (Z_AXIS, r_elbow))
            self.key_rot("LowerArm.L", f, (Z_AXIS, l_elbow))

            # Wrists
            if has_weapons:
                self.key_rot("Hand.R", f, [(X_AXIS, 15.0), (Z_AXIS, 10.0)])
                self.key_rot("Hand.L", f, [(X_AXIS, 15.0), (Z_AXIS, -10.0)])
            else:
                self.key_rot("Hand.R", f, (X_AXIS, 0.0))
                self.key_rot("Hand.L", f, (X_AXIS, 0.0))

        self.tracks.append(act)
        return act

    # -------------------------------------------------------------------------
    # ACTION: Attack (Combat Lunge, Sweeping Slash, Step Recovery)
    # -------------------------------------------------------------------------
    def build_attack_action(self, bpy_data, name="Attack"):
        """
        Universal humanoid combat slash:
          - Anticipation coil (compression & blade windup)
          - Explosive forward rush (weight transfer, forward pelvis surge)
          - Sweeping horizontal blade strike
          - Apex follow-through & step recovery with net forward displacement.
        """
        act = self.new_action(bpy_data, name)

        keyframes = {
            1: {  # Combat Ready Stance
                "hip_y": 0.0, "hip_z": 0.0, "hip_rot_z": 0.0,
                "spine_x": 8.0, "spine_z": 0.0, "neck": (X_AXIS, 0.0), "head": (X_AXIS, -5.0),
                "clav_r": (Y_AXIS, 0.0), "clav_l": (Y_AXIS, 0.0),
                "r_arm": [(Y_AXIS, 30.0), (X_AXIS, 0.0), (Z_AXIS, -25.0)], "r_low": (Z_AXIS, -45.0), "r_hand": (X_AXIS, 0.0),
                "l_arm": [(Y_AXIS, -30.0), (X_AXIS, 0.0), (Z_AXIS, 25.0)], "l_low": (Z_AXIS, 45.0), "l_hand": (X_AXIS, 0.0),
                "r_leg_x": 0.0, "r_knee_x": 0.0, "l_leg_x": 0.0, "l_knee_x": 0.0,
            },
            6: {  # Anticipation: Coiling back & compressing hips
                "hip_y": 0.08, "hip_z": -0.06, "hip_rot_z": -12.0,
                "spine_x": 16.0, "spine_z": -18.0,
                "neck": [(X_AXIS, -8.0), (Z_AXIS, 10.0)], "head": [(X_AXIS, -12.0), (Z_AXIS, 8.0)],
                "clav_r": [(Y_AXIS, 12.0), (Z_AXIS, -15.0)], "clav_l": [(Y_AXIS, -10.0), (Z_AXIS, 10.0)],
                "r_arm": [(X_AXIS, -55.0), (Y_AXIS, 40.0), (Z_AXIS, -40.0)],
                "r_low": (Z_AXIS, -80.0),
                "r_hand": [(X_AXIS, -25.0), (Z_AXIS, -15.0)],
                "l_arm": [(Y_AXIS, -20.0), (X_AXIS, 20.0), (Z_AXIS, 10.0)],
                "l_low": (Z_AXIS, 30.0), "l_hand": (X_AXIS, 0.0),
                "r_leg_x": -FWD_SIGN * 25.0, "r_knee_x": -FWD_SIGN * 35.0,
                "l_leg_x": FWD_SIGN * 15.0, "l_knee_x": -FWD_SIGN * 10.0,
            },
            14: {  # Slash Impact: Explosive forward step lunge
                "hip_y": -0.32, "hip_z": -0.08, "hip_rot_z": 24.0,
                "spine_x": 26.0, "spine_z": 32.0,
                "neck": [(X_AXIS, 15.0), (Z_AXIS, -12.0)], "head": [(X_AXIS, -8.0), (Z_AXIS, 6.0)],
                "clav_r": [(Y_AXIS, -16.0), (Z_AXIS, 20.0)], "clav_l": [(Y_AXIS, 12.0), (Z_AXIS, -12.0)],
                "r_arm": [(X_AXIS, 20.0), (Y_AXIS, -10.0), (Z_AXIS, 65.0)],
                "r_low": (Z_AXIS, -15.0),
                "r_hand": [(X_AXIS, 40.0), (Z_AXIS, 30.0)],
                "l_arm": [(Y_AXIS, -45.0), (X_AXIS, -20.0), (Z_AXIS, 20.0)],
                "l_low": (Z_AXIS, 80.0), "l_hand": (X_AXIS, -15.0),
                "r_leg_x": FWD_SIGN * 55.0, "r_knee_x": -FWD_SIGN * 70.0,
                "l_leg_x": -FWD_SIGN * 45.0, "l_knee_x": -FWD_SIGN * 20.0,
            },
            22: {  # Follow-through apex: Holding the low forward slice
                "hip_y": -0.35, "hip_z": -0.09, "hip_rot_z": 18.0,
                "spine_x": 22.0, "spine_z": 24.0,
                "neck": [(X_AXIS, 12.0), (Z_AXIS, -8.0)], "head": [(X_AXIS, -10.0), (Z_AXIS, 4.0)],
                "clav_r": [(Y_AXIS, -10.0), (Z_AXIS, 14.0)], "clav_l": [(Y_AXIS, 8.0), (Z_AXIS, -8.0)],
                "r_arm": [(X_AXIS, 45.0), (Y_AXIS, 12.0), (Z_AXIS, 45.0)],
                "r_low": (Z_AXIS, -20.0),
                "r_hand": [(X_AXIS, 35.0), (Z_AXIS, 20.0)],
                "l_arm": [(Y_AXIS, -35.0), (X_AXIS, -10.0), (Z_AXIS, 15.0)],
                "l_low": (Z_AXIS, 75.0), "l_hand": (X_AXIS, -20.0),
                "r_leg_x": FWD_SIGN * 52.0, "r_knee_x": -FWD_SIGN * 65.0,
                "l_leg_x": -FWD_SIGN * 40.0, "l_knee_x": -FWD_SIGN * 15.0,
            },
            36: {  # Step Recovery: Rear foot steps forward into stable stance
                "hip_y": -0.22, "hip_z": 0.0, "hip_rot_z": 0.0,
                "spine_x": 10.0, "spine_z": 0.0, "neck": (X_AXIS, 0.0), "head": (X_AXIS, -6.0),
                "clav_r": (Y_AXIS, 0.0), "clav_l": (Y_AXIS, 0.0),
                "r_arm": [(Y_AXIS, 25.0), (X_AXIS, 0.0), (Z_AXIS, -20.0)], "r_low": (Z_AXIS, -40.0), "r_hand": (X_AXIS, 0.0),
                "l_arm": [(Y_AXIS, -25.0), (X_AXIS, 0.0), (Z_AXIS, 20.0)], "l_low": (Z_AXIS, 40.0), "l_hand": (X_AXIS, 0.0),
                "r_leg_x": 0.0, "r_knee_x": 0.0, "l_leg_x": 0.0, "l_knee_x": 0.0,
            },
        }

        for f, k in keyframes.items():
            self.key_loc("Hips", f, Vector((0.0, k["hip_y"] * self.mesh_h, k["hip_z"] * self.mesh_h)))
            self.key_rot("Hips", f, [(Z_AXIS, k["hip_rot_z"])])
            self.key_rot("Spine", f, [(X_AXIS, k["spine_x"]), (Z_AXIS, k["spine_z"])])
            self.key_rot("Neck", f, k["neck"])
            self.key_rot("Head", f, k["head"])
            self.key_rot("Clav.R", f, k["clav_r"])
            self.key_rot("Clav.L", f, k["clav_l"])

            # Closed-leg adduction maintains straight tracking during the lunge
            self.key_rot("UpperLeg.R", f, [(X_AXIS, k["r_leg_x"]), (Y_AXIS, self.add_r_y)])
            self.key_rot("UpperLeg.L", f, [(X_AXIS, k["l_leg_x"]), (Y_AXIS, self.add_l_y)])
            self.key_rot("LowerLeg.R", f, (X_AXIS, k["r_knee_x"]))
            self.key_rot("LowerLeg.L", f, (X_AXIS, k["l_knee_x"]))

            self.key_rot("UpperArm.R", f, k["r_arm"])
            self.key_rot("LowerArm.R", f, k["r_low"])
            self.key_rot("Hand.R", f, k["r_hand"])

            self.key_rot("UpperArm.L", f, k["l_arm"])
            self.key_rot("LowerArm.L", f, k["l_low"])
            self.key_rot("Hand.L", f, k["l_hand"])

        self.tracks.append(act)
        return act

    def push_to_nla_and_finalize(self, bpy_ops, bpy_context):
        """Pushes all created actions to NLA tracks for glTF multi-action export."""
        bpy_ops.object.mode_set(mode="OBJECT")
        self.reset_pose()
        for act in self.tracks:
            t = self.arm_obj.animation_data.nla_tracks.new()
            t.name = act.name
            t.strips.new(act.name, 1, act)
        self.arm_obj.animation_data.action = None
        bpy_context.scene.render.fps = 24
        bpy_context.scene.frame_start = 1
        bpy_context.scene.frame_end = 48
