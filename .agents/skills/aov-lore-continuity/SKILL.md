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

## Core Architecture & Creative Commitment
- **Mục tiêu #1 — Trình diễn trọn vẹn `124/124` tướng gốc AOV:** **1 Hero = 1 Canonical Showcase Short Video.** Không bỏ sót bất kỳ vị tướng gốc nào của đại lục Athanor (chỉ loại trừ 5 nhân vật Collab bản quyền ngoài DC/SNK/Wiro và gộp bản ghi trùng `flowborn-2`). Never film duplicate lore videos for the same hero.
- **Mục tiêu #2 — Xâu chuỗi 18 Season Playlist liền mạch:** Toàn bộ 124 vị tướng được sắp xếp vào **18 Season Playlist chính danh (`S1` → `S9`)** theo dòng thời gian, tạo mạch xem liên hoàn có mở đầu, cao trào và chuyển giao.
- **Shared Bridge Heroes (`🔁` — 18 tướng dùng chung):** When 2+ Seasons share the same character (e.g., `veera`, `maloch`, `11596` Edras, `tamyn`, `marja`, `ilumia`, `aleister`, `mganga`, `elandorr`, `richter`, `errol`, `lorion`, `rourke`, `capheny`, `valhein`, `violet`, `bonnie`, `ryoma`), that single Short video is added to **every** relevant Season Playlist (tiết kiệm 22 lần quay trùng).
- **Cam kết Dựa Trên & Phóng Tác (*Based on & Creatively Adapted*):** Mọi tập phim **dựa trên nền tảng cốt truyện gốc** trong `01_LORE_MAP/aov_heroes_master.json` (kết hợp `profile`, cross-lore và nguồn canon chính thức khi `lore` trống), đồng thời **chủ động phóng tác tình tiết, nhịp cắt cảnh, lời thoại điện ảnh và cầu nối kịch bản** để gắn kết 124 tướng thành một vũ trụ liền lạc. Mọi video và gói xuất bản BẮT BUỘC minh bạch thông điệp **`[Fan-Made · Dựa trên & Phóng tác]`** cho người xem.

## Mandatory Pre-Scripting Workflow

### Step 1: Run the Continuity Checker
Before drafting any hero's `SCRIPT.md` or `episode.json`, ALWAYS inspect the hero's exact Season Playlist memberships, incoming clues, outgoing breadcrumbs, and causal locks:

```bash
python3 .agents/skills/aov-lore-continuity/scripts/continuity_check.py <hero_slug>
```

Other helpful commands:
- Inspect a full Season Playlist: `python3 .agents/skills/aov-lore-continuity/scripts/continuity_check.py --season S2A`
- List all Shared Bridge Heroes: `python3 .agents/skills/aov-lore-continuity/scripts/continuity_check.py --shared`
- Validate 124/124 coverage, playlists & causal locks after any edit: `python3 .agents/skills/aov-lore-continuity/scripts/continuity_check.py --validate`

### Step 2: Apply Breadcrumb & Cliffhanger Rules
Consult [SEASON_PLAYLISTS_CONTINUITY.md](./references/SEASON_PLAYLISTS_CONTINUITY.md) for the complete 18-Season arc map and apply the rule matching the hero's membership count:

1. **Single-Playlist Hero (1 main Season):**
   - **Incoming Clue (Hook / Act 1):** Subtly echo a concrete prop, scar, battlefield name, or brief line (≤ 12 words) paying off the immediately preceding episode in that Season — never Wikipedia exposition.
   - **Outgoing Breadcrumb (Act 4 / Cliffhanger):** Plant 1 sharp visual or dialogue hook pointing cleanly into the next episode of that Season.
2. **Shared Bridge Hero (`🔁`, ≥ 2 main Seasons):**
   - **FORBIDDEN:** Do NOT speak or render on-screen text naming a single fixed next episode (*"Đón xem tập tiếp theo: [Tên tướng]"*) or a Season/episode number (*"Season 2A — Tập 4"*).
   - **REQUIRED — Multi-Arc Motifs:** Anchor the story to the hero's own canonical turning point while embedding subtle canonical motifs (emblem, weapon, scar, brief line) that naturally pay off differently depending on which Season Playlist the viewer is watching.
   - **REQUIRED — Neutral Universe Cliffhanger:** End on a timeless character manifesto or atmospheric threat (≤ 12 words → hard black cut) so the video transitions seamlessly in **every** Playlist containing it.

### Step 3: Enforce Chronological Causal Locks & Data Guards
- Never depict, mention, or spoil an event that occurs **after** this hero's earliest chronological slot (check the `🔒 KHÓA THỨ TỰ NHÂN – QUẢ` and `🚫 RÀO CHẮN THỜI GIAN` sections printed by `continuity_check.py`).
- Check the data quality warning for `aov_heroes_master.json`:
  - `chaugnar` (crawl-corrupted with build guide), `kilgroth` (gameplay tip appended), `annette` (fragmented/Indonesian): verify canon text carefully.
  - Heroes with empty `lore` (46 tướng như `11596` Edras, `volkath`, `veera`, `tulen`, `lauriel`, `yorn`, `murad`, `azzenka`, `hayate`, `violet`, `moren`, `zuka`...): synthesize from `profile` + cross-appearances in other heroes' lore + verified official canon, rồi phóng tác điện ảnh hợp lý trước khi chốt kịch bản.

### Step 4: Embed a Continuity Block in Every Drafted `SCRIPT.md`
Before requesting user script sign-off, include a concise **Bản Đồ Liên Hoàn Season Playlist** section in `SCRIPT.md`:
- **Season Playlist(s) & Vị trí:** e.g., `S2A [4/8]` or `🔁 S2A [4/8] & S2D [1/6]`
- **Loại Kết Mở:** `Đơn tuyến (nối thẳng → <next_hero>)` OR `🔁 Trung tính đa Playlist`
- **Dấu vết hồi đáp (`Incoming`):** Exact scene ID (`s00`/`s02`...) + prop/dialogue clue
- **Dấu vết mở đường (`Outgoing`):** Exact scene ID (`s08`/`s09`/`s11`) + prop/dialogue breadcrumb
- **Kiểm tra Khóa Thời Gian & Cam kết Phóng tác:** Confirmation that no `must_not_spoil_or_contradict` or `causal_locks` rule is violated, và phần phóng tác bám đúng tinh thần nhân vật.

### Step 5: Sync State When Producing a New Episode
Whenever an episode reaches Gate 5 Staging or Gate 6 Production:
1. Update `episode_id` and `status` in [resources/season_playlists.json](./resources/season_playlists.json).
2. Update `01_LORE_MAP/LORE_ROADMAP.md` to match.
3. Run `python3 .agents/skills/aov-lore-continuity/scripts/continuity_check.py --validate` and verify `PASS 100%`.
