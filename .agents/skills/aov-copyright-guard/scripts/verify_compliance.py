"""
AOV Copyright, External-Collab Exclusion & Platform Safety Compliance Checker
Validates episode.json configurations before rendering or publishing.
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

EXCLUDED_COLLAB_HEROES = {
    "superman",
    "the-flash",
    "the flash",
    "wonder-woman",
    "wonder woman",
    "charlotte",
    "wiro",
}

REQUIRED_TITLE_TAGS = ["[fan-made]", "aov fan project"]
APPROVED_AUDIO_DIRS = ["game sound", "assets/audio", "royalty_free"]


def _check_forbidden(text: str, location: str, errors: list[str]) -> None:
    low = text.lower()
    for kw in FORBIDDEN_KEYWORDS:
        if kw in low:
            errors.append(f"{location} contains forbidden claiming keyword '{kw}': '{text[:120]}'")


def check_episode(episode_json_path: Path) -> dict:
    if not episode_json_path.exists():
        return {"status": "FAIL", "errors": [f"File not found: {episode_json_path}"], "warnings": [], "episode_id": "unknown", "title": ""}

    with open(episode_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    errors: list[str] = []
    warnings: list[str] = []

    # 1. Check external IP Collab ban (5 excluded characters: DC, SNK, Wiro)
    hero_field = str(data.get("hero", "")).strip().lower()
    slug_field = str(data.get("slug", "")).strip().lower()
    for banned in EXCLUDED_COLLAB_HEROES:
        if banned == hero_field or banned in slug_field:
            errors.append(
                f"External third-party Collab hero '{banned}' is FORBIDDEN (only 124 original AOV heroes allowed)."
            )

    # 2. Check title, alt_titles, summary & dialogue lines for anti-impersonation + required Fan-Made tag
    title = str(data.get("title", ""))
    if not any(tag in title.lower() for tag in REQUIRED_TITLE_TAGS):
        errors.append(f"Title missing required Fan-Made label ({REQUIRED_TITLE_TAGS}): '{title}'")
    _check_forbidden(title, "Title", errors)

    pub = data.get("publish") or {}
    for i, alt in enumerate(pub.get("alt_titles") or [], 1):
        _check_forbidden(str(alt), f"publish.alt_titles[{i}]", errors)
    if pub.get("summary"):
        _check_forbidden(str(pub["summary"]), "publish.summary", errors)

    for idx, scene in enumerate(data.get("scenes", [])):
        sid = scene.get("id", scene.get("index", idx))
        if scene.get("text"):
            _check_forbidden(str(scene["text"]), f"Scene {sid} text", errors)
        for ln in scene.get("lines") or []:
            _check_forbidden(str(ln.get("text", "")), f"Scene {sid} line {ln.get('id', '?')}", errors)

    # 3. Check BGM source
    bgm = data.get("bgm", "")
    if bgm:
        bgm_path = Path(bgm)
        is_approved = any(approved in str(bgm_path).replace("\\", "/") for approved in APPROVED_AUDIO_DIRS)
        if not is_approved:
            warnings.append(
                f"BGM '{bgm}' is not in an approved royalty-free directory ({APPROVED_AUDIO_DIRS}). "
                "Ensure it is free from Content ID copyright claims."
            )

    # 4. Check SFX sources
    for idx, scene in enumerate(data.get("scenes", [])):
        sid = scene.get("id", scene.get("index", idx))
        sfx = scene.get("sfx")
        if sfx:
            sfx_path = Path(sfx)
            is_approved = any(approved in str(sfx_path).replace("\\", "/") for approved in APPROVED_AUDIO_DIRS)
            if not is_approved:
                warnings.append(f"Scene {sid} SFX '{sfx}' is outside approved directories ({APPROVED_AUDIO_DIRS}).")

    # 5. Check images existence
    for idx, scene in enumerate(data.get("scenes", [])):
        sid = scene.get("id", scene.get("index", idx))
        img_rel = scene.get("image", "")
        if not img_rel:
            errors.append(f"Scene {sid} is missing 'image' field.")
            continue
        cand_local = episode_json_path.parent / img_rel
        cand_root = Path.cwd() / img_rel
        if not cand_local.exists() and not cand_root.exists():
            errors.append(f"Scene {sid} image does not exist: {img_rel}")

    status = "PASS" if not errors else "FAIL"
    return {
        "status": status,
        "errors": errors,
        "warnings": warnings,
        "episode_id": data.get("episode_id", "unknown"),
        "title": title,
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 .agents/skills/aov-copyright-guard/scripts/verify_compliance.py <path_to_episode.json>")
        sys.exit(2)

    target = Path(sys.argv[1])
    report = check_episode(target)
    print("=" * 64)
    print(f"COPYRIGHT & SAFETY COMPLIANCE REPORT: {report['status']}")
    print(f"Episode: {report['title']} ({report['episode_id']})")
    print("=" * 64)

    if report["errors"]:
        print("\n❌ CRITICAL ERRORS:")
        for err in report["errors"]:
            print(f"  - {err}")

    if report["warnings"]:
        print("\n⚠️ WARNINGS:")
        for w in report["warnings"]:
            print(f"  - {w}")

    if report["status"] == "PASS":
        print("\n✅ All copyright, adaptation & platform safety constraints PASSED!")
        print("Ready for rendering and safe social distribution.")
        print("=" * 64)
        sys.exit(0)

    print("=" * 64)
    sys.exit(1)
