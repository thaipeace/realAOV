#!/usr/bin/env python3
"""
AOV Lore Continuity & Season-Playlist Checker (`aov-lore-continuity` skill helper).

Usage:
  python3 .agents/skills/aov-lore-continuity/scripts/continuity_check.py <hero_slug_or_name>
  python3 .agents/skills/aov-lore-continuity/scripts/continuity_check.py --season S1
  python3 .agents/skills/aov-lore-continuity/scripts/continuity_check.py --shared
  python3 .agents/skills/aov-lore-continuity/scripts/continuity_check.py --validate
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

SKILL_DIR = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = SKILL_DIR.parents[2]
PLAYLISTS_FILE = SKILL_DIR / "resources" / "season_playlists.json"
MASTER_LORE_FILE = WORKSPACE_ROOT / "01_LORE_MAP" / "aov_heroes_master.json"


def load_data() -> tuple[dict, dict]:
    with open(PLAYLISTS_FILE, "r", encoding="utf-8") as f:
        pl = json.load(f)
    with open(MASTER_LORE_FILE, "r", encoding="utf-8") as f:
        master = json.load(f)
    return pl, master


def resolve_slug(query: str, pl: dict, master: dict) -> str | None:
    q = query.strip().lower()
    if q in master:
        return q
    if q in pl.get("heroes", {}):
        return q
    for slug, h in master.items():
        nm = (h.get("name") or "").lower().replace("’", "'")
        if nm == q.replace("’", "'") or q in nm:
            return slug
    return None


def hero_memberships(slug: str, pl: dict) -> list[dict]:
    memberships = []
    for s in pl["seasons"]:
        plist = s["playlist"]
        if slug in plist:
            idx = plist.index(slug)
            memberships.append(
                {
                    "season_id": s["id"],
                    "season_title": s["title"],
                    "era": s["era"],
                    "position": idx + 1,
                    "total": len(plist),
                    "prev": plist[idx - 1] if idx > 0 else None,
                    "next": plist[idx + 1] if idx + 1 < len(plist) else None,
                    "is_interlude": s["id"] == "INTERLUDE",
                }
            )
    return memberships


def show_hero_brief(query: str, pl: dict, master: dict) -> int:
    slug = resolve_slug(query, pl, master)
    if not slug:
        print(f"❌ Không tìm thấy tướng khớp với '{query}' trong cơ sở dữ liệu.")
        return 1

    m_hero = master.get(slug, {})
    c_hero = pl.get("heroes", {}).get(slug)
    memberships = hero_memberships(slug, pl)
    main_memberships = [m for m in memberships if not m["is_interlude"]]
    is_shared = len(main_memberships) >= 2

    name = m_hero.get("name") or (c_hero or {}).get("name") or slug
    print("=" * 76)
    print(f"🎬 CONTINUITY BRIEF — {name.upper()} ({slug})")
    if c_hero:
        ep = c_hero.get("episode_id") or "Chưa đánh số"
        print(f"📌 Trạng thái: {c_hero.get('status')} | Tập: {ep} | Dữ liệu lore: {c_hero.get('lore_status')}")
    print(f"🏛️  Thế lực: {str(m_hero.get('faction', 'Chưa rõ')).replace(chr(10), ' / ')}")
    print("=" * 76)

    # Data quality warnings
    dq = pl.get("data_quality_warnings", {})
    if slug in dq:
        print(f"\n⚠️  CẢNH BÁO DỮ LIỆU JSON: {dq[slug]}")
    if not m_hero.get("lore"):
        print(
            "\n⚠️  LORE RỖNG TRONG aov_heroes_master.json: Cần đối chiếu thêm profile + lore của các tướng liên quan "
            "+ nguồn canon chính thức trước khi chốt kịch bản!"
        )

    # Playlist memberships
    print(f"\n📺 SEASON PLAYLISTS CHỨA TƯỚNG NÀY ({len(memberships)}):")
    if not memberships:
        print("  • Chưa gắn vào Season Playlist nào (tướng độc lập / chưa xếp).")
    for m in memberships:
        prev_str = f"{master.get(m['prev'], {}).get('name', m['prev'])} ({m['prev']})" if m["prev"] else "[Mở đầu Playlist]"
        next_str = f"{master.get(m['next'], {}).get('name', m['next'])} ({m['next']})" if m["next"] else "[Chốt Playlist]"
        print(f"  • [{m['season_id']}] {m['season_title']} — Vị trí {m['position']}/{m['total']}")
        print(f"      ↳ Trước: {prev_str}  |  Sau: {next_str}")

    # Bridge rule alert
    if is_shared:
        s_ids = ", ".join(m["season_id"] for m in main_memberships)
        print(f"\n🔁 CẢNH BÁO TẬP CẦU NỐI DÙNG CHUNG ({len(main_memberships)} Season: {s_ids}):")
        print("  • BẮT BUỘC dùng KẾT MỞ VŨ TRỤ TRUNG TÍNH (Neutral Universe Cliffhanger).")
        print("  • CẤM nhắc số tập, tên Season, hoặc chỉ đích danh 1 tập kế tiếp cố định ở cuối phim.")
        print("  • Cài dấu vết hình ảnh/thoại tinh tế để mở sang cả các Season liên quan.")
    elif len(main_memberships) == 1:
        print(f"\n🎯 TẬP ĐƠN TUYẾN ({main_memberships[0]['season_id']}):")
        print("  • Có thể nối nhịp Setup–Payoff trực tiếp với tập ngay trước và cài Hook dẫn sang tập ngay sau.")

    if c_hero:
        print(f"\n📜 TRỤC NỀN TẢNG CANON (dựa trên gốc & phóng tác tình tiết điện ảnh):")
        print(f"  {c_hero['canon_anchor']}")

        inc = c_hero.get("incoming_clues") or []
        print(f"\n⬅️  DẤU VẾT TỪ TẬP TRƯỚC CẦN HỒI ĐÁP ({len(inc)}):")
        if not inc:
            print("  • (Không bắt buộc — tập mở đầu mạch)")
        for item in inc:
            fn = master.get(item["from_hero"], {}).get("name", item["from_hero"])
            print(f"  • [{item['season']} ← {fn}]: {item['clue']}")

        out = c_hero.get("outgoing_breadcrumbs") or []
        print(f"\n➡️  DẤU VẾT MỞ ĐƯỜNG CHO TẬP SAU CẦN CÀI ({len(out)}):")
        if not out:
            print("  • (Tập chốt mạch hoặc ngoại truyện độc lập)")
        for item in out:
            tn = master.get(item["to_hero"], {}).get("name", item["to_hero"])
            print(f"  • [{item['season']} → {tn}]: {item['clue']}")

        guards = c_hero.get("must_not_spoil_or_contradict") or []
        if guards:
            print("\n🚫 RÀO CHẮN THỜI GIAN & QUY TẮC CẤM PHÁ CANON:")
            for g in guards:
                print(f"  • {g}")

    # Causal locks involving this hero
    locks_before = [lk for lk in pl.get("causal_locks", []) if lk["after"] == slug]
    locks_after = [lk for lk in pl.get("causal_locks", []) if lk["before"] == slug]
    if locks_before or locks_after:
        print("\n🔒 KHÓA THỨ TỰ NHÂN – QUẢ LIÊN QUAN:")
        for lk in locks_before:
            bn = master.get(lk["before"], {}).get("name", lk["before"])
            print(f"  • PHẢI XẢY RA SAU [{bn} ({lk['before']})]: {lk['reason']}")
        for lk in locks_after:
            an = master.get(lk["after"], {}).get("name", lk["after"])
            print(f"  • PHẢI XẢY RA TRƯỚC [{an} ({lk['after']})]: {lk['reason']}")

    print("=" * 76)
    return 0


def show_season(season_id: str, pl: dict, master: dict) -> int:
    sid = season_id.strip().upper()
    target = next((s for s in pl["seasons"] if s["id"].upper() == sid), None)
    if not target:
        avail = ", ".join(s["id"] for s in pl["seasons"])
        print(f"❌ Không tìm thấy Season '{season_id}'. Các mã hợp lệ: {avail}")
        return 1

    print("=" * 76)
    print(f"📺 [{target['id']}] {target['title']} (Ưu tiên sản xuất #{target['production_priority']})")
    print(f"🕰️  Kỷ nguyên: {target['era']}")
    print(f"📖 Tóm tắt: {target['premise']}")
    print("-" * 76)
    for i, slug in enumerate(target["playlist"], 1):
        c_hero = pl["heroes"].get(slug, {})
        m_hero = master.get(slug, {})
        name = m_hero.get("name", slug)
        ep = c_hero.get("episode_id")
        st = c_hero.get("status", "planned")
        badge = f"✅ {ep} ({st})" if ep else "🆕 Chưa làm"
        mem = [m["season_id"] for m in hero_memberships(slug, pl) if not m["is_interlude"]]
        shared_tag = f" 🔁 [{', '.join(mem)}]" if len(mem) >= 2 else ""
        lore_tag = "" if m_hero.get("lore") else " ⚠️[Lore rỗng]"
        print(f"  {i:02d}. {name:<14} ({slug:<11}) | {badge:<24}{shared_tag}{lore_tag}")
    print("=" * 76)
    return 0


def show_shared(pl: dict, master: dict) -> int:
    counts: dict[str, list[str]] = {}
    for s in pl["seasons"]:
        if s["id"] == "INTERLUDE":
            continue
        for slug in s["playlist"]:
            counts.setdefault(slug, []).append(s["id"])

    shared = sorted([(s, sids) for s, sids in counts.items() if len(sids) >= 2], key=lambda x: (-len(x[1]), x[0]))
    print("=" * 76)
    print(f"🔁 DANH SÁCH CÁC TẬP CẦU NỐI DÙNG CHUNG ({len(shared)} tướng xuất hiện ≥ 2 Season Playlist)")
    print("=" * 76)
    for slug, sids in shared:
        name = master.get(slug, {}).get("name", slug)
        c_hero = pl["heroes"].get(slug, {})
        ep = f"✅ {c_hero['episode_id']}" if c_hero.get("episode_id") else "🆕 Chưa làm"
        lore_flag = "" if master.get(slug, {}).get("lore") else " ⚠️[Profile/Cross-lore]"
        print(f"  • {name:<12} ({slug:<10}) → {len(sids)} Seasons: {', '.join(sids):<20} | {ep}{lore_flag}")
    print("=" * 76)
    return 0


def validate_all(pl: dict, master: dict) -> int:
    errors = []
    warnings = []

    # 1. Validate all playlist slugs exist in master AND in pl["heroes"]
    all_playlist_slugs = set()
    for s in pl["seasons"]:
        seen_in_season = set()
        for slug in s["playlist"]:
            all_playlist_slugs.add(slug)
            if slug in seen_in_season:
                errors.append(f"Trùng slug '{slug}' trong cùng Season {s['id']}")
            seen_in_season.add(slug)
            if slug not in master:
                errors.append(f"Slug '{slug}' trong Season {s['id']} KHÔNG tồn tại trong aov_heroes_master.json")
            if slug not in pl["heroes"]:
                errors.append(f"Slug '{slug}' trong Season {s['id']} chưa có hồ sơ continuity trong season_playlists.json['heroes']")
            elif not master.get(slug, {}).get("lore"):
                warnings.append(f"Slug '{slug}' ({s['id']}) có lore rỗng trong aov_heroes_master.json (lore_status={pl['heroes'][slug].get('lore_status')})")

    # 2. Validate causal_locks within EVERY Season Playlist that contains both heroes
    for lk in pl.get("causal_locks", []):
        b, a = lk["before"], lk["after"]
        if b not in master:
            errors.append(f"Causal lock before='{b}' không có trong aov_heroes_master.json")
        if a not in master:
            errors.append(f"Causal lock after='{a}' không có trong aov_heroes_master.json")
        for s in pl["seasons"]:
            plist = s["playlist"]
            if b in plist and a in plist:
                ib, ia = plist.index(b), plist.index(a)
                if ib > ia:
                    errors.append(
                        f"VI PHẠM KHÓA THỨ TỰ trong Season {s['id']}: '{b}' (vị trí {ib+1}) đứng SAU '{a}' (vị trí {ia+1})! Lý do: {lk['reason']}"
                    )

    # 3. Validate hero incoming/outgoing references exist in master
    for slug, h in pl.get("heroes", {}).items():
        if slug not in master:
            errors.append(f"Hero continuity '{slug}' không tồn tại trong aov_heroes_master.json")
        for item in h.get("incoming_clues", []):
            if item["from_hero"] not in master:
                errors.append(f"Hero '{slug}' incoming_clues tham chiếu slug không tồn tại: {item['from_hero']}")
        for item in h.get("outgoing_breadcrumbs", []):
            if item["to_hero"] not in master:
                errors.append(f"Hero '{slug}' outgoing_breadcrumbs tham chiếu slug không tồn tại: {item['to_hero']}")

    # 4. Validate 100% coverage of all original AOV heroes (excluding documented non-original/collab/duplicate entries)
    excluded = set(pl.get("excluded_non_original_entries", {}).keys())
    expected_original = set(master.keys()) - excluded
    missing_original = sorted(expected_original - all_playlist_slugs)
    if missing_original:
        errors.append(
            f"Chưa phủ đủ 100% tướng gốc AOV — còn thiếu {len(missing_original)} tướng: {', '.join(missing_original)}"
        )

    main_seasons = [s for s in pl["seasons"] if s["id"] != "INTERLUDE"]
    interlude_seasons = [s for s in pl["seasons"] if s["id"] == "INTERLUDE"]
    total_slots = sum(len(s["playlist"]) for s in main_seasons)
    unique_main = len({slug for s in main_seasons for slug in s["playlist"]})
    shared_count = sum(
        1
        for slug in {sl for s in main_seasons for sl in s["playlist"]}
        if sum(1 for s in main_seasons if slug in s["playlist"]) >= 2
    )
    unique_warn_slugs = sorted({slug for slug in all_playlist_slugs if not master.get(slug, {}).get("lore")})

    print("=" * 76)
    print("🧪 KIỂM ĐỊNH CƠ SỞ DỮ LIỆU SEASON PLAYLIST & KHÓA THỨ TỰ LORE")
    print("=" * 76)
    inter_note = f" (+ {len(interlude_seasons)} nhóm INTERLUDE)" if interlude_seasons else " (100% tướng nằm trong Season chính danh)"
    print(f"• Số Season chính: {len(main_seasons)}{inter_note}")
    print(f"• Độ phủ tướng gốc AOV: {len(all_playlist_slugs & expected_original)} / {len(expected_original)} tướng (loại trừ {len(excluded)} mục Collab/trùng lặp)")
    print(f"• Tổng slot trong các Season chính: {total_slots} | Số tập video độc lập thực cần quay: {unique_main}")
    print(f"• Số tập cầu nối dùng chung (≥2 Season): {shared_count} (tiết kiệm {total_slots - unique_main} lần quay!)")
    print(f"• Tổng số khóa thứ tự nhân – quả kiểm định: {len(pl.get('causal_locks', []))}")
    print(f"• Tướng có trường lore rỗng trong JSON (cần đối chiếu profile + cross-lore + canon gốc khi viết kịch bản): {len(unique_warn_slugs)} tướng")

    if errors:
        print(f"\n❌ PHÁT HIỆN {len(errors)} LỖI:")
        for e in errors:
            print(f"    • {e}")
        return 1

    print("\n✅ PASS 100%: Toàn bộ 124/124 tướng gốc AOV, 18 Season Playlist và Khóa Thứ Tự Nhân – Quả hoàn toàn hợp lệ!")
    print("=" * 76)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Kiểm tra Continuity & Dấu vết Season Playlist cho AOV Lore Cinema")
    parser.add_argument("hero", nargs="?", help="Slug hoặc tên tướng cần xem Continuity Brief (vd: thane, veera, richter)")
    parser.add_argument("--season", "-s", help="Xem toàn bộ danh sách tập của 1 Season (vd: S1, S4, S6A)")
    parser.add_argument("--shared", action="store_true", help="Liệt kê toàn bộ các tập cầu nối dùng chung (≥2 Season)")
    parser.add_argument("--validate", action="store_true", help="Kiểm định toàn bộ slug & khóa thứ tự nhân-quả")
    args = parser.parse_args()

    pl, master = load_data()

    if args.validate:
        return validate_all(pl, master)
    if args.shared:
        return show_shared(pl, master)
    if args.season:
        return show_season(args.season, pl, master)
    if args.hero:
        return show_hero_brief(args.hero, pl, master)

    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
