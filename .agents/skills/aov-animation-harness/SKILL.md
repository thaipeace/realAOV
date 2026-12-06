---
name: aov-animation-harness
description: >-
  Standardized rigging and animation synthesis harness for humanoid characters in AOV Film Factory.
  Enforces closed-leg tracking (eliminating bowlegged/dạng háng splay), forward athletic body lean,
  weapon alignment, and verified multi-action exports (Idle, Run, Attack) for Blender 4.2+.
---

# AOV Character Animation Harness

Use this skill whenever creating, rigging, animating, or reviewing humanoid characters in the **AOV Film Factory** (e.g. Murad, Nakroth, Florentino, Raz, Airi, Violet, Hayate).

---

## 1. Core Biomechanical Principles & Kinematic Rules

### 🦵 Principle A: Tự Động Khép Háng (Automatic Adduction & Straight-Track Legs)
* **The Root Cause:** AI 3D generators (TRELLIS, Tripo, Rodin) generate characters in wide A-poses (bàn chân cách nhau $30-40\text{cm}$, đùi vát chéo ra ngoài $15-20^\circ$).
* **The Error:** Rotating UpperLeg only on the pitch axis or yaw axis causes the limbs to swing in an outward oblique plane ("chạy dạng háng").
* **The Solution:** The harness calculates the outward slant $\theta = \arctan(\frac{\Delta X}{\Delta Z})$ and applies World-$Y$ adduction:
  - `UpperLeg.R`: $+Y$ rotation ($+15^\circ$ to $+21^\circ$)
  - `UpperLeg.L`: $-Y$ rotation ($-15^\circ$ to $-21^\circ$)
* **The Verification Standard:** Maximum lateral distance between feet during the entire running cycle MUST NOT exceed **15cm** (ideal: **$8-11\text{cm}$**).

### 🏃 Principle B: Chạy Lướt Gió (Aerodynamic Combat Glide)
* **Forward Spine Lean:** $32^\circ$ forward pitch ($X$-axis) with $6^\circ$ counter-twist ($Z$-axis).
* **Head Horizon-Lock:** Pitch counter-rotation ($-36^\circ$) and yaw stabilization so the character's gaze remains fixed on the target/horizon.
* **Knee Flexion (Heel Tuck):** Deep $85^\circ$ knee bend on forward recovery to compress the stride, straight push-off on propulsion.

### ⚔️ Principle C: Tay Đánh Về Trước & Cầm Vũ Khí (Forward Arm Pumping & Weapon Control)
* **Clavicle Drive:** Shoulders punch forward $\pm 14^\circ$ on $Z$ in counter-balance to the stride.
* **Arm Amplitude:** Large swing between $-48^\circ$ (forward reach) and $+28^\circ$ (backward drive).
* **Elbow & Blade Lock:** Forearms flexed forward ($Z \approx \mp 65^\circ$) so curved scimitars, daggers, or fists point directly forward along the line of advance.

---

## 2. Fast Rigging & Animation Workflow

To rig and animate any character with the harness:

```powershell
# 1. Generate rigged GLB with Idle, Run, and Attack
tools\blender-4.2.9-windows-x64\blender.exe --background --python rig_character_blender.py -- <char_id>

# 2. Automated kinematic quality verification (<15cm foot spread test)
tools\blender-4.2.9-windows-x64\blender.exe --background --python .agents/skills/aov-animation-harness/scripts/verify_motion.py -- <char_id>

# 3. Render multi-angle verification stills
tools\blender-4.2.9-windows-x64\blender.exe --background --python preview_rigged.py -- <char_id>

# 4. Update the interactive 3D Web Inspector
c:\projects\HaizFlow-main\.venv\Scripts\python.exe generate_3d_viewer.py
```

---

## 3. Modular Architecture

```
aovfilmfactory/
├── tools/
│   └── animation_harness.py        # Core Python engine (AnimationHarness class)
├── rig_character_blender.py        # Pipeline entrypoint (Skinning + Harness execution)
├── preview_rigged.py               # Workbench studio renderer for stills
├── generate_3d_viewer.py           # WebGL 3D Inspector generator
└── .agents/skills/aov-animation-harness/
    ├── SKILL.md                    # This skill guide
    ├── resources/
    │   └── presets.json            # Parameters for Assassin, Warrior, Marksman, Mage
    └── scripts/
        └── verify_motion.py        # Automated test harness for foot spacing & actions
```

---

## 4. Reusing for Future Characters

When onboarding a new character (e.g. `florentino`):
1. Place `florentino.glb`, `skeleton.json`, `fg_bbox.json` in `characters/florentino/`.
2. Run `rig_character_blender.py -- florentino`.
3. The harness automatically measures the rest joint coordinates, computes the custom adduction angle, applies the combat run, attack, and idle actions, and exports `florentino_rigged.glb`.
4. Run `verify_motion.py -- florentino` to ensure 100% compliance.
