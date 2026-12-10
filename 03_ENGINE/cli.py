"""Unified CLI for AOV AI Cinema Factory (`03_ENGINE/cli.py`).

Mirrors socialScamStories workflow:
  run.py new <EP> --slug <Slug> --hero "<Hero>"
  run.py gate0 <EP>
  run.py i2v <EP> [--scene s04] [--force]
  run.py facelock <EP> [--scene s04]
  run.py gate <EP> <2|3|4|5|6> [--skip-render] [--force]
  run.py signoff <EP> --by "<Name>" [--note "..."]
"""
from __future__ import annotations

import argparse
from pathlib import Path

from core import Episode, load_episode, load_json, save_json
from face_lock import run_facelock
from gate0_audit import run_gate0
from gate2_tts import run_gate2
from gate3_audio import run_gate3
from gate4_compositor import run_gate4
from gate5_qa import record_signoff, run_gate5
from gate6_package import run_gate6
from i2v_mlx import run_i2v_batch


def cmd_new(factory_root: Path, ep_id: str, slug: str, hero: str) -> None:
    draft = factory_root / "materialAndDraft" / ep_id
    for sub in ("script", "clearance", "assets/keyframes", "assets/i2v", "assets/i2v_facelock", "assets/audio", "audio/tts"):
        (draft / sub).mkdir(parents=True, exist_ok=True)
    (factory_root / "staging" / ep_id).mkdir(parents=True, exist_ok=True)
    (factory_root / "production" / ep_id).mkdir(parents=True, exist_ok=True)
    ep_json = draft / "episode.json"
    if not ep_json.exists():
        ch = load_json(factory_root / "_engine" / "channel_config.json")
        save_json(ep_json, {
            "episode_id": ep_id,
            "slug": slug,
            "title": f"[Fan-Made] {hero.upper()} — Tiêu Đề Tập Phim | AOV Lore AI Cinema",
            "hero": hero,
            "duration_sec": ch["format"]["default_duration_sec"],
            "bgm": f"assets/audio/bgm_{ep_id.lower()}.wav",
            "scenes": [],
            "outro_card": {
                "title": f"{hero.upper()} — LORE AI CINEMA",
                "question": "Bình luận vị tướng bạn muốn xem ở tập tiếp theo!",
                "cta": "Theo dõi để đón xem tập mới của vũ trụ Athanor!",
            },
            "publish": {
                "thumbnail_lines": [hero.upper(), "TRỖI DẬY"],
                "thumbnail_kicker": f"LORE {hero.upper()} · AI CINEMA",
                "alt_titles": [f"[Fan-Made] {hero.upper()} — Tiêu Đề | AOV Lore AI Cinema"],
            },
        })
    print(f"[NEW EPISODE] Created skeleton at {draft}")


def main_for_factory(factory_root: Path) -> None:
    parser = argparse.ArgumentParser(description=f"AOV AI Cinema Factory CLI ({factory_root.name})")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_new = sub.add_parser("new", help="Create new episode skeleton")
    p_new.add_argument("ep_id")
    p_new.add_argument("--slug", required=True)
    p_new.add_argument("--hero", required=True)

    p_g0 = sub.add_parser("gate0", help="Run Gate 0 compliance & timeline preflight audit")
    p_g0.add_argument("ep_id")
    p_g0.add_argument("--require-i2v", action="store_true")

    p_i2v = sub.add_parser("i2v", help="Run local MLX Wan2.2-TI2V-5B batch I2V")
    p_i2v.add_argument("ep_id")
    p_i2v.add_argument("--scene", default=None)
    p_i2v.add_argument("--force", action="store_true")

    p_fl = sub.add_parser("facelock", help="Run Head-Tracked 1080p Keyframe Face-Lock & generate Face QC")
    p_fl.add_argument("ep_id")
    p_fl.add_argument("--scene", default=None)

    p_gate = sub.add_parser("gate", help="Run Gate 2, 3, 4, 5, or 6")
    p_gate.add_argument("ep_id")
    p_gate.add_argument("num", type=int, choices=[2, 3, 4, 5, 6])
    p_gate.add_argument("--skip-render", action="store_true")
    p_gate.add_argument("--force", action="store_true")

    p_sign = sub.add_parser("signoff", help="Record human Staging approval before Gate 6")
    p_sign.add_argument("ep_id")
    p_sign.add_argument("--by", required=True)
    p_sign.add_argument("--note", default="Approved Staging")

    args = parser.parse_args()
    if args.cmd == "new":
        cmd_new(factory_root, args.ep_id, args.slug, args.hero)
        return

    ep = load_episode(factory_root, args.ep_id)
    if args.cmd == "gate0":
        run_gate0(ep, require_i2v=args.require_i2v)
    elif args.cmd == "i2v":
        run_i2v_batch(ep, only_scene=args.scene, force=args.force)
    elif args.cmd == "facelock":
        run_facelock(ep, only_scene=args.scene)
    elif args.cmd == "signoff":
        record_signoff(ep, by=args.by, note=args.note)
    elif args.cmd == "gate":
        if args.num == 2:
            run_gate2(ep, force=args.force)
        elif args.num == 3:
            run_gate3(ep)
        elif args.num == 4:
            run_gate0(ep, require_i2v=True)
            run_gate4(ep)
        elif args.num == 5:
            run_gate5(ep, skip_render=args.skip_render)
        elif args.num == 6:
            run_gate6(ep)
