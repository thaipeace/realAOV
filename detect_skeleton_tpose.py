"""
Detect a 2D skeleton on characters/<id>/fullbody.jpg (T-pose concept) with MediaPipe and
write skeleton.json (+ rigged.jpg overlay, openpose.png) including weapon tips and the
foreground bbox used later to map joints onto the TRELLIS mesh.

Usage: python detect_skeleton_tpose.py <char_id>
"""
import json
import sys
from pathlib import Path

import cv2
import mediapipe as mp

sys.path.insert(0, str(Path(__file__).parent))
from rigging_engine import draw_skeleton, load_pose_detector  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path("c:/projects/aovfilmfactory/characters")

# Per-character manual annotations (normalized image coords, measured on the concept art):
#   tips: blade tip of the weapon on the image-left / image-right side
#   bbox: foreground extents INCLUDING raised weapons (floor shadow excluded)
ANNOT = {
    "murad": dict(
        title="Hoàng Tử Sa Mạc", weapons="twin_scimitars",
        tip_left=(0.132, 0.046), tip_right=(0.868, 0.046),
        bbox=dict(x0=0.069, y0=0.042, x1=0.932, y1=0.940),
    ),
    "nakroth": dict(
        title="Phán Quan U Minh", weapons="dual_scythes",
        tip_left=(0.195, 0.092), tip_right=(0.804, 0.092),
        bbox=dict(x0=0.017, y0=0.090, x1=0.988, y1=0.918),
        # MediaPipe fails on the full helmet -> manual pixel joints (image 896x1200); r_* = image-right
        manual_joints={
            "nose": (452, 285), "neck": (452, 345),
            "r_shoulder": (572, 400), "r_elbow": (690, 452), "r_wrist": (772, 462),
            "l_shoulder": (332, 400), "l_elbow": (212, 452), "l_wrist": (128, 462),
            "mid_hip": (448, 650),
            "r_hip": (505, 660), "r_knee": (575, 850), "r_ankle": (650, 1045),
            "l_hip": (392, 660), "l_knee": (322, 850), "l_ankle": (262, 1045),
        },
    ),
}


def main(char):
    d = ROOT / char
    a = ANNOT[char]
    img_path = d / "fullbody.jpg"
    img = cv2.imread(str(img_path))
    h, w = img.shape[:2]
    res = load_pose_detector().detect(mp.Image.create_from_file(str(img_path)))
    if not res.pose_landmarks and "manual_joints" not in a:
        raise RuntimeError(f"No pose detected for {char}")
    lm = res.pose_landmarks[0] if res.pose_landmarks else None

    def pt(i):
        return (int(lm[i].x * w), int(lm[i].y * h))

    if "manual_joints" in a and not res.pose_landmarks:
        joints = dict(a["manual_joints"])
    else:
        r_sh, l_sh, r_hip, l_hip = pt(11), pt(12), pt(23), pt(24)
        joints = {
            "nose": pt(0),
            "neck": ((r_sh[0] + l_sh[0]) // 2, (r_sh[1] + l_sh[1]) // 2),
            "r_shoulder": r_sh, "r_elbow": pt(13), "r_wrist": pt(15),
            "l_shoulder": l_sh, "l_elbow": pt(14), "l_wrist": pt(16),
            "mid_hip": ((r_hip[0] + l_hip[0]) // 2, (r_hip[1] + l_hip[1]) // 2),
            "r_hip": r_hip, "r_knee": pt(25), "r_ankle": pt(27),
            "l_hip": l_hip, "l_knee": pt(26), "l_ankle": pt(28),
        }
    joints["r_weapon_grip"] = joints["r_wrist"]
    joints["l_weapon_grip"] = joints["l_wrist"]

    skeleton_map = draw_skeleton(img.shape, joints)
    cv2.imwrite(str(d / "rigged.jpg"), cv2.addWeighted(img, 0.7, skeleton_map, 1.0, 0))
    cv2.imwrite(str(d / "openpose.png"), skeleton_map)

    # assign each blade tip to the wrist that sits on the same image side
    wr, wl = joints["r_wrist"], joints["l_wrist"]
    left_is_r = wr[0] < wl[0]
    tips = {
        "r_blade_tip": list(a["tip_left"] if left_is_r else a["tip_right"]),
        "l_blade_tip": list(a["tip_right"] if left_is_r else a["tip_left"]),
    }
    data = {
        "character": char.capitalize(),
        "title": a["title"],
        "pose": "t_pose_weapons_up",
        "image_size": {"width": w, "height": h},
        "joints_pixel": joints,
        "joints_normalized": {k: [round(v[0] / w, 4), round(v[1] / h, 4)] for k, v in joints.items()},
        "weapon_tips": tips,
        "weapons": {"type": a["weapons"], "right_hand": joints["r_weapon_grip"], "left_hand": joints["l_weapon_grip"]},
    }
    (d / "skeleton.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    (d / "fg_bbox.json").write_text(json.dumps(a["bbox"], indent=2), encoding="utf-8")
    print(f"OK {char}: wrists {wr} {wl}, tips {tips}")


if __name__ == "__main__":
    for c in (sys.argv[1:] or ["murad", "nakroth"]):
        main(c)
