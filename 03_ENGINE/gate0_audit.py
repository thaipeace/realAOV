"""Gate 0 Automated Preflight, Compliance & Visual Motion Audit (`03_ENGINE/gate0_audit.py`)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from core import Episode, GateError, rel


def audit_episode(ep: Episode, require_i2v: bool = False) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []
    data = ep.data
    comp = ep.channel["compliance"]
    fmt = ep.channel["format"]

    # 1. Copyright, External-Collab Ban & Anti-Impersonation check
    excluded_collabs = {"superman", "the-flash", "the flash", "wonder-woman", "wonder woman", "charlotte", "wiro"}
    hero_low = str(data.get("hero", "")).strip().lower()
    slug_low = str(data.get("slug", "")).strip().lower()
    for banned in excluded_collabs:
        if banned == hero_low or banned in slug_low:
            errors.append(f"External third-party Collab character '{banned}' is FORBIDDEN (only 124 original AOV heroes allowed)")

    title = str(data.get("title", ""))
    if not any(tag.lower() in title.lower() for tag in comp["required_title_tags"]):
        errors.append(f"Title missing required Fan-Made tag ({comp['required_title_tags']}): '{title}'")
    for kw in comp["forbidden_keywords"]:
        if kw in title.lower():
            errors.append(f"Title contains forbidden impersonation keyword '{kw}'")

    # 2. Timeline coverage & continuity
    scenes = data.get("scenes", [])
    if not scenes:
        errors.append("No scenes defined in episode.json")
    total_dur = float(data.get("duration_sec", 0))
    if total_dur < float(fmt["min_duration_sec"]):
        warnings.append(f"Duration {total_dur}s is below recommended minimum {fmt['min_duration_sec']}s")

    prev_end = 0.0
    push_in_streak = 0
    level_counts: dict[str, int] = {}
    min_lead = float(fmt["min_visual_lead_before_voice_sec"])
    max_words = int(fmt["max_words_per_line"])

    for sc in scenes:
        sid = sc.get("id", "?")
        st = float(sc.get("start", 0))
        en = float(sc.get("end", 0))
        if abs(st - prev_end) > 0.05:
            errors.append(f"Scene {sid} timeline gap/overlap: expected start {prev_end:.2f}s, got {st:.2f}s")
        if en <= st:
            errors.append(f"Scene {sid} invalid duration: {st:.2f}s -> {en:.2f}s")
        prev_end = en

        lv = sc.get("motion_level", "A")
        level_counts[lv] = level_counts.get(lv, 0) + 1
        preset = str(sc.get("motion_preset", ""))
        if "push_in" in preset:
            push_in_streak += 1
            if push_in_streak >= 3:
                warnings.append(f"Anti-repetition warning at {sid}: >= 3 consecutive push_in scenes")
        else:
            push_in_streak = 0

        # Check keyframe image exists
        img_rel = sc.get("image", "")
        if not img_rel or not ep.resolve_path(img_rel).exists():
            errors.append(f"Scene {sid} keyframe missing: {img_rel}")

        # Check Level D video if required
        if lv == "D":
            vid_rel = sc.get("video", "")
            if not vid_rel:
                errors.append(f"Scene {sid} is Level D but missing 'video' field")
            elif require_i2v and not ep.resolve_path(vid_rel).exists():
                errors.append(f"Scene {sid} Level D video missing: {vid_rel}")

        # Check SFX path compliance
        sfx_rel = sc.get("sfx", "")
        if sfx_rel:
            norm = sfx_rel.replace("\\", "/")
            if not any(ok in norm for ok in comp["approved_audio_dirs"]):
                warnings.append(f"Scene {sid} SFX outside approved royalty-free dirs: {sfx_rel}")
            if not ep.resolve_path(sfx_rel).exists():
                errors.append(f"Scene {sid} SFX file not found: {sfx_rel}")

        # Dialogue rules: Scene Cut Before Voice + word limit + forbidden words
        for ln in sc.get("lines", []):
            txt = str(ln.get("text", ""))
            for kw in comp["forbidden_keywords"]:
                if kw in txt.lower():
                    errors.append(f"Line {ln.get('id')} contains forbidden keyword '{kw}'")
            wc = len(txt.split())
            if wc > max_words:
                warnings.append(f"Line {ln.get('id')} has {wc} words (recommended <= {max_words})")
            l_st = float(ln.get("start", st))
            if l_st - st < min_lead - 0.02 and ln == sc["lines"][0]:
                warnings.append(f"Line {ln.get('id')} starts only {l_st - st:.2f}s after scene cut (recommended >= {min_lead:.2f}s)")

    if abs(prev_end - total_dur) > 0.10:
        errors.append(f"Last scene ends at {prev_end:.2f}s != duration_sec {total_dur:.2f}s")

    # 3. Check BGM compliance
    bgm_rel = data.get("bgm", "")
    if bgm_rel:
        norm = bgm_rel.replace("\\", "/")
        if not any(ok in norm for ok in comp["approved_audio_dirs"]):
            warnings.append(f"BGM outside approved royalty-free dirs: {bgm_rel}")

    status = "PASS" if not errors else "FAIL"
    return {
        "status": status,
        "episode_id": ep.ep_id,
        "title": title,
        "duration_sec": total_dur,
        "scene_count": len(scenes),
        "level_counts": level_counts,
        "errors": errors,
        "warnings": warnings,
    }


def run_gate0(ep: Episode, require_i2v: bool = False) -> dict[str, Any]:
    res = audit_episode(ep, require_i2v=require_i2v)
    print("=" * 64)
    print(f"GATE 0 AUDIT [{ep.ep_id}] — {res['status']}")
    print(f"  Title:    {res['title']}")
    print(f"  Duration: {res['duration_sec']:.2f}s | Scenes: {res['scene_count']} | Motion: {res['level_counts']}")
    print("=" * 64)
    for w in res["warnings"]:
        print(f"  [WARN] {w}")
    for e in res["errors"]:
        print(f"  [FAIL] {e}")
    if res["status"] != "PASS":
        raise GateError(f"Gate 0 failed with {len(res['errors'])} error(s)")
    print("  ✅ Gate 0 PASSED!")
    return res
