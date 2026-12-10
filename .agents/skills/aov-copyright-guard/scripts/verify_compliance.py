"""
AOV Copyright Compliance Checker
Validates episode configurations before rendering or publishing.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

FORBIDDEN_KEYWORDS = [
    "official",
    "chính thức",
    "garena phát hành",
    "tencent release",
    "bản quyền chính hãng",
    "mua vé",
]

APPROVED_AUDIO_DIRS = ["game sound", "assets/audio", "royalty_free"]


def check_episode(episode_json_path: Path) -> dict:
    if not episode_json_path.exists():
        return {"status": "FAIL", "errors": [f"File not found: {episode_json_path}"]}

    with open(episode_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    errors = []
    warnings = []

    # 1. Check title & texts for impersonation
    title = data.get("title", "")
    for kw in FORBIDDEN_KEYWORDS:
        if kw in title.lower():
            errors.append(f"Title contains forbidden claiming keyword '{kw}': '{title}'")

    for scene in data.get("scenes", []):
        text = scene.get("text", "")
        for kw in FORBIDDEN_KEYWORDS:
            if kw in text.lower():
                errors.append(f"Scene {scene.get('index')} text contains forbidden claiming keyword: '{kw}'")

    # 2. Check BGM source
    bgm = data.get("bgm", "")
    if bgm:
        bgm_path = Path(bgm)
        is_approved = any(approved in str(bgm_path).replace("\\", "/") for approved in APPROVED_AUDIO_DIRS)
        if not is_approved:
            warnings.append(
                f"BGM '{bgm}' is not in an approved royalty-free directory. "
                "Ensure it is free from Content ID copyright claims."
            )

    # 3. Check SFX sources
    for scene in data.get("scenes", []):
        sfx = scene.get("sfx")
        if sfx:
            sfx_path = Path(sfx)
            is_approved = any(approved in str(sfx_path).replace("\\", "/") for approved in APPROVED_AUDIO_DIRS)
            if not is_approved:
                warnings.append(f"Scene {scene.get('index')} SFX '{sfx}' is outside approved directories.")

    # 4. Check images existence
    for scene in data.get("scenes", []):
        img_rel = scene.get("image", "")
        cand_local = episode_json_path.parent / img_rel
        cand_root = Path.cwd() / img_rel
        if not cand_local.exists() and not cand_root.exists():
            errors.append(f"Scene {scene.get('index')} image does not exist: {img_rel}")

    status = "PASS" if not errors else "FAIL"
    return {
        "status": status,
        "errors": errors,
        "warnings": warnings,
        "episode_id": data.get("episode_id", "unknown"),
        "title": title
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        target = Path("c:/projects/aovfilmfactory/episodes/pilot_murad_vs_nakroth/episode.json")
    else:
        target = Path(sys.argv[1])

    report = check_episode(target)
    print("=" * 60)
    print(f"COPYRIGHT & SAFETY COMPLIANCE REPORT: {report['status']}")
    print(f"Episode: {report['title']} ({report['episode_id']})")
    print("=" * 60)

    if report["errors"]:
        print("\n❌ CRITICAL ERRORS:")
        for err in report["errors"]:
            print(f"  - {err}")

    if report["warnings"]:
        print("\n⚠️ WARNINGS:")
        for w in report["warnings"]:
            print(f"  - {w}")

    if report["status"] == "PASS":
        print("\n✅ All copyright & safety constraints PASSED!")
        print("Ready for rendering and safe social distribution.")

    print("=" * 60)
