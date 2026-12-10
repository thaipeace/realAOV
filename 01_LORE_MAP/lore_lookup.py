"""
AOV Lore Lookup & Cinematic Concept Generator
Query champion lore, factions, secrets, and generate cinematic prompts for film production.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

LORE_DIR = Path("c:/projects/aovfilmfactory/lore")
MASTER_DB_FILE = LORE_DIR / "aov_heroes_master.json"
CONFLICTS_FILE = LORE_DIR / "epic_conflicts.json"


def load_data():
    with open(MASTER_DB_FILE, "r", encoding="utf-8") as f:
        heroes = json.load(f)
    with open(CONFLICTS_FILE, "r", encoding="utf-8") as f:
        conflicts = json.load(f)
    return heroes, conflicts.get("conflicts", [])


def find_hero(query: str, heroes: dict):
    q = query.strip().lower()
    # Exact slug match
    if q in heroes:
        return heroes[q]
    # Name match
    for slug, h in heroes.items():
        if h.get("name", "").lower() == q or q in h.get("name", "").lower():
            return h
    return None


def show_hero(query: str):
    heroes, conflicts = load_data()
    h = find_hero(query, heroes)
    if not h:
        print(f"❌ Không tìm thấy tướng với từ khóa: '{query}'")
        return

    print("=" * 65)
    print(f"⚔️  TƯỚNG: {h['name'].upper()} - {h.get('title', '')}")
    print(f"🏛️  Thế lực: {h.get('faction', 'Chưa rõ')}")
    lane_str = ', '.join(h.get('lane')) if isinstance(h.get('lane'), list) else str(h.get('lane', ''))
    classes_str = ', '.join(h.get('classes')) if isinstance(h.get('classes'), list) else str(h.get('classes', ''))
    print(f"🏹  Vai trò: {classes_str} | Đường: {lane_str}")
    print("=" * 65)

    if h.get("profile"):
        print("\n📜 HỒ SƠ & BÍ MẬT:")
        for line in h["profile"]:
            print(f"  • {line}")

    if h.get("skills"):
        print("\n⚡ KỸ NĂNG ĐẶC TRƯNG:")
        for s in h["skills"]:
            desc = (s.get("desc") or "")[:100]
            print(f"  - {s.get('name')}: {desc}...")

    # Relevant conflicts
    slug = h["slug"]
    rel_conflicts = [c for c in conflicts if slug in c.get("champions", [])]
    if rel_conflicts:
        print("\n🎬 ĐẠI CHIẾN ĐIỆN ẢNH TIÊU BIỂU:")
        for c in rel_conflicts:
            print(f"  🔥 [{c['title']}]")
            print(f"     Tóm tắt: {c['premise']}")
            print(f"     Tone phim: {c['cinematic_tone']}")

    print("\n🎥 GỢI Ý VISUAL PROMPT (LIVE-ACTION):")
    print(f"  \"Cinematic 8k live-action movie still of {h['name']} ({h.get('title')}), "
          f"hyper-realistic fantasy warrior from {h.get('faction')}, photorealistic human face and skin texture, "
          f"detailed battle-worn armor, atmospheric cinematic lighting, blockbuster movie still, 8k resolution.\"")
    print("=" * 65)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Sử dụng: python lore_lookup.py <tên_tướng>")
        print("Ví dụ: python lore_lookup.py murad")
        print("       python lore_lookup.py 'Triệu Vân'")
        print("       python lore_lookup.py 'Florentino'")
    else:
        show_hero(" ".join(sys.argv[1:]))
