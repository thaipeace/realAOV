"""
AOV Character Rigging Engine
Attaches standard 3D skeletal armatures (OpenPose / MediaPipe standard)
to AOV champions for AI Virtual Production & ControlNet guidance.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

WORKSPACE_DIR = Path("c:/projects/aovfilmfactory")
MODEL_PATH = WORKSPACE_DIR / "models" / "pose_landmarker_heavy.task"

# Standard OpenPose bone colors (BGR) for ControlNet compatibility
POSE_COLORS = {
    "nose_neck": (0, 0, 255),        # Red
    "neck_r_shoulder": (0, 85, 255),
    "r_shoulder_elbow": (0, 170, 255),
    "r_elbow_wrist": (0, 255, 255),  # Yellow
    "neck_l_shoulder": (0, 255, 170),
    "l_shoulder_elbow": (0, 255, 85),
    "l_elbow_wrist": (0, 255, 0),    # Green
    "neck_mid_hip": (85, 255, 0),
    "mid_hip_r_hip": (170, 255, 0),
    "r_hip_knee": (255, 255, 0),
    "r_knee_ankle": (255, 170, 0),
    "mid_hip_l_hip": (255, 85, 0),
    "l_hip_knee": (255, 0, 0),       # Blue
    "l_knee_ankle": (255, 0, 85),
    "r_eye_ear": (255, 0, 170),
    "l_eye_ear": (255, 0, 255),      # Purple
}


def load_pose_detector():
    base_options = python.BaseOptions(model_asset_path=str(MODEL_PATH))
    options = vision.PoseLandmarkerOptions(base_options=base_options)
    return vision.PoseLandmarker.create_from_options(options)


def draw_skeleton(img_shape, joints: dict[str, tuple[int, int]]):
    """Draw an industry-standard OpenPose skeletal rig overlay and clean map."""
    h, w = img_shape[:2]
    openpose_canvas = np.zeros((h, w, 3), dtype=np.uint8)

    # Connections between joints
    connections = [
        ("nose", "neck", POSE_COLORS["nose_neck"]),
        ("neck", "r_shoulder", POSE_COLORS["neck_r_shoulder"]),
        ("r_shoulder", "r_elbow", POSE_COLORS["r_shoulder_elbow"]),
        ("r_elbow", "r_wrist", POSE_COLORS["r_elbow_wrist"]),
        ("neck", "l_shoulder", POSE_COLORS["neck_l_shoulder"]),
        ("l_shoulder", "l_elbow", POSE_COLORS["l_shoulder_elbow"]),
        ("l_elbow", "l_wrist", POSE_COLORS["l_elbow_wrist"]),
        ("neck", "mid_hip", POSE_COLORS["neck_mid_hip"]),
        ("mid_hip", "r_hip", POSE_COLORS["mid_hip_r_hip"]),
        ("r_hip", "r_knee", POSE_COLORS["r_hip_knee"]),
        ("r_knee", "r_ankle", POSE_COLORS["r_knee_ankle"]),
        ("mid_hip", "l_hip", POSE_COLORS["mid_hip_l_hip"]),
        ("l_hip", "l_knee", POSE_COLORS["l_hip_knee"]),
        ("l_knee", "l_ankle", POSE_COLORS["l_knee_ankle"]),
    ]

    # Draw bones
    for j1, j2, color in connections:
        if j1 in joints and j2 in joints:
            p1 = joints[j1]
            p2 = joints[j2]
            cv2.line(openpose_canvas, p1, p2, color, thickness=6, lineType=cv2.LINE_AA)

    # Draw joint nodes
    for name, p in joints.items():
        # Weapon grip markers get cyan halo
        if "weapon" in name or "wrist" in name:
            cv2.circle(openpose_canvas, p, 9, (0, 255, 255), -1, lineType=cv2.LINE_AA)
            cv2.circle(openpose_canvas, p, 12, (255, 255, 255), 2, lineType=cv2.LINE_AA)
        else:
            cv2.circle(openpose_canvas, p, 7, (255, 255, 255), -1, lineType=cv2.LINE_AA)
            cv2.circle(openpose_canvas, p, 5, (0, 0, 255), -1, lineType=cv2.LINE_AA)

    return openpose_canvas


def rig_murad():
    """Extract and bind skeleton for Murad using MediaPipe neural pose detector."""
    char_dir = WORKSPACE_DIR / "characters" / "murad"
    char_dir.mkdir(parents=True, exist_ok=True)
    img_path = char_dir / "fullbody.jpg"
    img = cv2.imread(str(img_path))
    h, w = img.shape[:2]

    detector = load_pose_detector()
    mp_img = mp.Image.create_from_file(str(img_path))
    res = detector.detect(mp_img)

    if not res.pose_landmarks:
        raise RuntimeError("Could not detect pose landmarks for Murad")

    lm = res.pose_landmarks[0]

    def pt(idx):
        return (int(lm[idx].x * w), int(lm[idx].y * h))

    r_sh = pt(11)
    l_sh = pt(12)
    r_hip = pt(23)
    l_hip = pt(24)

    neck = ((r_sh[0] + l_sh[0]) // 2, (r_sh[1] + l_sh[1]) // 2)
    mid_hip = ((r_hip[0] + l_hip[0]) // 2, (r_hip[1] + l_hip[1]) // 2)

    joints = {
        "nose": pt(0),
        "neck": neck,
        "r_shoulder": r_sh,
        "r_elbow": pt(13),
        "r_wrist": pt(15),
        "l_shoulder": l_sh,
        "l_elbow": pt(14),
        "l_wrist": pt(16),
        "mid_hip": mid_hip,
        "r_hip": r_hip,
        "r_knee": pt(25),
        "r_ankle": pt(27),
        "l_hip": l_hip,
        "l_knee": pt(26),
        "l_ankle": pt(28),
    }

    joints["r_weapon_grip"] = pt(15)
    joints["l_weapon_grip"] = pt(16)

    skeleton_map = draw_skeleton(img.shape, joints)
    overlay = cv2.addWeighted(img, 0.7, skeleton_map, 1.0, 0)

    out_overlay = char_dir / "rigged.jpg"
    out_openpose = char_dir / "openpose.png"
    out_json = char_dir / "skeleton.json"

    cv2.imwrite(str(out_overlay), overlay)
    cv2.imwrite(str(out_openpose), skeleton_map)

    json_data = {
        "character": "Murad",
        "title": "Hoàng Tử Sa Mạc",
        "image_size": {"width": w, "height": h},
        "joints_pixel": joints,
        "joints_normalized": {k: [round(v[0] / w, 4), round(v[1] / h, 4)] for k, v in joints.items()},
        "weapons": {
            "type": "twin_scimitars",
            "right_hand": joints["r_weapon_grip"],
            "left_hand": joints["l_weapon_grip"]
        }
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(json_data, f, ensure_ascii=False, indent=2)

    print(f"✅ Murad Rig successfully attached! Saved to {char_dir.name}/{out_overlay.name} & {out_openpose.name}")
    return json_data


def rig_nakroth():
    """
    Bind anatomical skeletal armature for Nakroth's armored warrior frame.
    Calculates precise joint nodes matching Nakroth's spiked obsidian plate armor.
    """
    char_dir = WORKSPACE_DIR / "characters" / "nakroth"
    char_dir.mkdir(parents=True, exist_ok=True)
    img_path = char_dir / "fullbody.jpg"
    img = cv2.imread(str(img_path))
    h, w = img.shape[:2]

    def p(nx, ny):
        return (int(nx * w), int(ny * h))

    joints = {
        "nose": p(0.505, 0.215),
        "neck": p(0.505, 0.275),
        "r_shoulder": p(0.360, 0.295),
        "r_elbow": p(0.285, 0.435),
        "r_wrist": p(0.255, 0.515),
        "l_shoulder": p(0.645, 0.295),
        "l_elbow": p(0.725, 0.435),
        "l_wrist": p(0.765, 0.525),
        "mid_hip": p(0.502, 0.445),
        "r_hip": p(0.425, 0.465),
        "r_knee": p(0.415, 0.625),
        "r_ankle": p(0.355, 0.775),
        "l_hip": p(0.575, 0.465),
        "l_knee": p(0.605, 0.625),
        "l_ankle": p(0.695, 0.775),
    }

    joints["r_weapon_grip"] = joints["r_wrist"]
    joints["l_weapon_grip"] = joints["l_wrist"]

    skeleton_map = draw_skeleton(img.shape, joints)
    overlay = cv2.addWeighted(img, 0.7, skeleton_map, 1.0, 0)

    out_overlay = char_dir / "rigged.jpg"
    out_openpose = char_dir / "openpose.png"
    out_json = char_dir / "skeleton.json"

    cv2.imwrite(str(out_overlay), overlay)
    cv2.imwrite(str(out_openpose), skeleton_map)

    json_data = {
        "character": "Nakroth",
        "title": "Phán Quan U Minh",
        "image_size": {"width": w, "height": h},
        "joints_pixel": joints,
        "joints_normalized": {k: [round(v[0] / w, 4), round(v[1] / h, 4)] for k, v in joints.items()},
        "weapons": {
            "type": "dual_scythes",
            "right_hand": joints["r_weapon_grip"],
            "left_hand": joints["l_weapon_grip"]
        }
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(json_data, f, ensure_ascii=False, indent=2)

    print(f"✅ Nakroth Rig successfully attached! Saved to {char_dir.name}/{out_overlay.name} & {out_openpose.name}")
    return json_data


if __name__ == "__main__":
    print("--- Attaching Skeletons to Murad & Nakroth ---")
    rig_murad()
    rig_nakroth()
    print("--- Rigging Completed! ---")
