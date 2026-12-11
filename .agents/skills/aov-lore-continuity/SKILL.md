---
name: aov-lore-continuity
description: >-
  Enforces AOV Season-Playlist story continuity, chronological causal locks,
  shared bridge-hero rules, and setup-payoff narrative breadcrumbs across hero
  short lore episodes. Activate before planning, outlining, or drafting any AOV
  hero episode script, choosing episode order, auditing lore timelines, or
  updating LORE_ROADMAP.md.
---

# AOV Season-Playlist Lore Continuity Skill (`aov-lore-continuity`)

Use this skill **before** writing any script or episode outline for `VẠN CHUYỆN · AOV - BÌNH NGUYÊN KÝ` (always paired with `aov-ai-cinema` and `aov-copyright-guard`).

## Core Architecture
- **1 Hero = 1 Canonical Short Video.** Never film duplicate lore videos for the same hero.
- **1 Season = 1 Complete Story Playlist.** Each Season Playlist delivers a self-contained chronological arc.
- **Shared Bridge Heroes (`🔁`):** When 2+ Seasons share the same character (e.g., `veera`, `maloch`, `richter`, `rourke`, `capheny`, `valhein`, `bonnie`, `lorion`, `elandorr`, `ilumia`, `aleister`, `errol`), that single Short video is added to **every** relevant Season Playlist.
- **Canon Fidelity:** Stick strictly to canon lore in `01_LORE_MAP/aov_heroes_master.json` (plus verified official lore where JSON `lore` is empty). Only dramatize plot beats, pacing, camera angles, and dialogue (*phóng tác tình tiết*) — NEVER invent non-canon relationships or retcon timeline order.

## Mandatory Pre-Scripting Workflow

### Step 1: Run the Continuity Checker
Before drafting any hero's `SCRIPT.md` or `episode.json`, ALWAYS inspect the hero's exact Season Playlist memberships, incoming clues, outgoing breadcrumbs, and causal locks:

```bash
python3 .agents/skills/aov-lore-continuity/scripts/continuity_check.py <hero_slug>
```

Other helpful commands:
- Inspect a full Season Playlist: `python3 .agents/skills/aov-lore-continuity/scripts/continuity_check.py --season S1`
- List all Shared Bridge Heroes: `python3 .agents/skills/aov-lore-continuity/scripts/continuity_check.py --shared`
- Validate playlists & causal locks after any edit: `python3 .agents/skills/aov-lore-continuity/scripts/continuity_check.py --validate`

### Step 2: Apply Breadcrumb & Cliffhanger Rules
Consult [SEASON_PLAYLISTS_CONTINUITY.md](./references/SEASON_PLAYLISTS_CONTINUITY.md) for the complete arc map and apply the rule matching the hero's membership count:

1. **Single-Playlist Hero (1 main Season):**
   - **Incoming Clue (Hook / Act 1):** Subtly echo a concrete prop, scar, battlefield name, or brief line (≤ 12 words) paying off the immediately preceding episode in that Season — never Wikipedia exposition.
   - **Outgoing Breadcrumb (Act 4 / Cliffhanger):** Plant 1 sharp visual or dialogue hook pointing cleanly into the next episode of that Season.
2. **Shared Bridge Hero (`🔁`, ≥ 2 main Seasons):**
   - **FORBIDDEN:** Do NOT speak or render on-screen text naming a single fixed next episode (*"Đón xem tập tiếp theo: [Tên tướng]"*) or a Season/episode number (*"Season 2 — Tập 4"*).
   - **REQUIRED — Multi-Arc Motifs:** Anchor the story to the hero's own canonical turning point while embedding subtle canonical motifs (emblem, weapon, scar, brief line) that naturally pay off differently depending on which Season Playlist the viewer is watching.
   - **REQUIRED — Neutral Universe Cliffhanger:** End on a timeless character manifesto or atmospheric threat (≤ 12 words → hard black cut) so the video transitions seamlessly in **every** Playlist containing it.

### Step 3: Enforce Chronological Causal Locks & Data Guards
- Never depict, mention, or spoil an event that occurs **after** this hero's earliest chronological slot (check the `🔒 KHÓA THỨ TỰ NHÂN – QUẢ` and `🚫 RÀO CHẮN THỜI GIAN` sections printed by `continuity_check.py`).
- Check the data quality warning for `aov_heroes_master.json`:
  - `chaugnar` (crawl-corrupted with build guide), `kilgroth` (gameplay tip appended), `annette` (fragmented/Indonesian): verify canon text carefully.
  - Heroes with empty `lore` (e.g., `veera`, `volkath`, `murad`, `azzenka`, `hayate`, `violet`, `lauriel`, `tulen`, `yorn`, `11596` Edras): synthesize from `profile` + cross-appearances in other heroes' lore + verified official canon before scripting.

### Step 4: Embed a Continuity Block in Every Drafted `SCRIPT.md`
Before requesting user script sign-off, include a concise **Bản Đồ Liên Hoàn Season Playlist** section in `SCRIPT.md`:
- **Season Playlist(s) & Vị trí:** e.g., `S1 [2/7]` or `🔁 S1 [7/7] & S5 [3/6]`
- **Loại Kết Mở:** `Đơn tuyến (nối thẳng → <next_hero>)` OR `🔁 Trung tính đa Playlist`
- **Dấu vết hồi đáp (`Incoming`):** Exact scene ID (`s00`/`s02`...) + prop/dialogue clue
- **Dấu vết mở đường (`Outgoing`):** Exact scene ID (`s08`/`s09`/`s11`) + prop/dialogue breadcrumb
- **Kiểm tra Khóa Thời Gian:** Confirmation that no `must_not_spoil_or_contradict` or `causal_locks` rule is violated.

### Step 5: Sync State When Producing a New Episode
Whenever an episode reaches Gate 5 Staging or Gate 6 Production:
1. Update `episode_id` and `status` in [resources/season_playlists.json](./resources/season_playlists.json).
2. Update `01_LORE_MAP/LORE_ROADMAP.md` to match.
3. Run `python3 .agents/skills/aov-lore-continuity/scripts/continuity_check.py --validate` and verify `PASS 100%`.
