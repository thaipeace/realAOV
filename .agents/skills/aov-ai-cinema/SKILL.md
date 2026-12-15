---
name: aov-ai-cinema
description: End-to-end Hybrid AI Video Cinema production pipeline for AOV Film Factory (16:9 factory169 & 9:16 factory916) using consistent AAA CGI keyframes, local Apple Silicon MLX Wan2.2-TI2V-5B I2V, Head-Tracked 1080p Face-Lock QC, expressive multi-voice Gemini TTS (gemini-3.8-flash-tts), procedural royalty-free cinema audio, and strict 3-tier 6-gate Staging-to-Production governance. Activate whenever creating a new AOV hero episode, writing canon lore scripts, generating keyframes/I2V clips, fixing face artifacts, or packaging final MP4s.
---

# AOV AI Cinema Factory Skill (`aov-ai-cinema`)

Use this skill for **ALL** AOV Lore Cinema episodes in `/Users/thainguyendev/projects/realAOV`. Legacy 3D/Blender/Hunyuan3D workflows are permanently retired.

## Core Mission & Architecture
- **Mục tiêu #1 — Trình diễn trọn vẹn `124 / 124` tướng gốc AOV:** Mỗi vị tướng gốc đại lục Athanor có đúng **1 tập Short AI Cinema showcase độc lập** (chỉ loại trừ `5` nhân vật Collab bản quyền ngoài DC/SNK/Wiro: `Superman`, `The Flash`, `Wonder Woman`, `Charlotte`, `Wiro`; gộp `flowborn-2` vào `flowborn`).
- **Mục tiêu #2 — Xâu chuỗi `18` Season Playlist liền mạch (`S1` → `S9`):** Gán ghép, phóng tác cầu nối và giữ chặt `52` khóa nhân–quả xuyên suốt vũ trụ (`18` tập cầu nối `🔁` dùng chung không quay lặp).
- **Cam kết minh bạch `[AOV Fan-Made · Dựa trên & Phóng tác]`:** Mọi tập phim **dựa trên nền tảng cốt truyện gốc** và **có phóng tác tình tiết, thoại điện ảnh, nhịp nối kịch bản**; hoàn toàn phi thương mại, do cộng đồng fan sáng tạo bằng AI, không đại diện hay liên kết với nhà phát hành.
- **Shared Engine:** `03_ENGINE/` (`cli.py`, `core.py`, `gate0_audit.py`, `gate2_tts.py`, `i2v_mlx.py`, `face_lock.py`, `gate3_audio.py`, `gate4_compositor.py`, `gate5_qa.py`, `gate6_package.py`)
- **Factories:** `factory916/` (9:16 Vertical Shorts `1080×1920`, nhà máy chính hiện hành) và `factory169/` (16:9 Full HD `1920×1080` Cinema).
- **Harnesses (BẮT BUỘC ĐỌC TRƯỚC MỌI TẬP):**
  - `00_HARNESS_GUIDELINES/STORY_AND_LORE_HARNESS.md`
  - `00_HARNESS_GUIDELINES/EPISODE_PRODUCTION_HARNESS.md`
  - `00_HARNESS_GUIDELINES/VISUAL_MOTION_AND_FACELOCK_HARNESS.md`
- **Lore & Cast Databases:** `01_LORE_MAP/aov_heroes_master.json`, `01_LORE_MAP/LORE_ROADMAP.md`, `02_CAST/cast.json`, `02_CAST/character_sheets/`

## Mandatory End-to-End Production Rules
1. **Continuity Check First, Dựa Trên Canon & Phóng Tác Điện Ảnh (Zero Wikipedia):**
   - ALWAYS activate `aov-lore-continuity` and run `python3 .agents/skills/aov-lore-continuity/scripts/continuity_check.py <hero_slug>` BEFORE outlining or writing a script.
   - Verify canon foundation in `01_LORE_MAP/aov_heroes_master.json`. For any of the `46` heroes with empty `lore` (or `3` data-corrupted entries: `chaugnar`, `kilgroth`, `annette`), synthesize from `profile` + cross-lore in other heroes + verified official canon, then dramatize (*phóng tác*) cinematic beats & dialogue faithfully.
   - Embed incoming/outgoing Season Playlist breadcrumbs, obey all chronological causal locks, and enforce a **Neutral Universe Cliffhanger** for any of the `18` Shared Bridge Heroes (`🔁`, appearing in ≥ 2 Seasons).
   - Draft a reviewable `SCRIPT.md` with **Bản Đồ Liên Hoàn Season Playlist**, Setup–Payoff map, `00:00` Hook, `3-beat Climax` (`summon -> direct impact -> battlefield zoom-out`), tight aftermath (`≤ 9s`), and hard black cut. **Wait for user script sign-off before generating assets/rendering.**
2. **Character Sheet Lock, Small-Face VAE Law & Multi-Face Face-Lock:**
   - Reuse existing verified Master Character Sheets in `02_CAST/character_sheets/` whenever a hero/cameo already has one; otherwise generate and visually verify a 10/10 Master Character Sheet first and reference it in every hero scene keyframe.
   - **NEVER** ship raw Wan2.2 I2V (`544×960` for 9:16 or `960×544` for 16:9) on medium/wide hero shots (`face < 140px`) without running `facelock` (using `extra_faces` for multi-character shots!) and visually inspecting zoomed `300×300` `face_qc_sheet.png`!
   - If a full-body ultimate/climax shot scales heavily (risking neck lag), render the hero summon natively at crisp 1080p Level B with custom signature ultimate VFX (`gate4_compositor.py`), then cut to an explosive AI I2V impact shot and dramatic aerial battlefield zoom-out.
   - Always lock camera stability in action I2V prompts (`"Steady locked camera, strictly NO camera rotation"`). Never mix unanchored pure T2V clips with CGI keyframes.
3. **Expressive Gemini TTS (`gemini-3.8-flash-tts`) & Real-TTS Retiming:**
   - Lock 1 single model & distinct Southern Vietnamese voice per character in `02_CAST/cast.json`. NEVER use `asetrate` or `atempo`.
   - Always inspect/verify generated `.wav` lines for natural pronunciation and unclipped endings, then retime `episode.json` to actual WAV durations with `≥ 0.30s` (`≥ 0.25s` min on 9:16) visual lead-in before voice.
4. **Strict Copyright, VCH Branding, Cam Kết Phóng Tác & Staging Governance (`AGENTS.md` + `aov-copyright-guard`):**
   - **Channel Identity:** Ecosystem `VẠN CHUYỆN` (`VCH` red badge + `AOV - BÌNH NGUYÊN KÝ` top-left, `[Fan-Made]` top-right, subtle `VẠN CHUYỆN` watermark lower-right safe zone). Covers both **Hero Lore Cinema (`124/124` tướng gốc)** and future **Esports Iconic Clash AI Re-enactments** (100% derivative AI CGI — NEVER broadcast footage or official tournament logos).
   - **NEVER** produce episodes for the `5` external IP Collab characters (`Superman`, `The Flash`, `Wonder Woman`, `Charlotte`, `Wiro`).
   - 100% derivative AAA CGI visuals, 100% royalty-free audio (`game sound/` + procedural DSP in `assets/audio/` + Gemini TTS), mandatory `[Fan-Made]` title tag, on-screen `[AOV Fan-Made · Dựa trên & Phóng tác]` Outro Card, and full adaptation + non-commercial disclaimer from `.agents/skills/aov-copyright-guard/resources/disclaimer_template.txt`.
   - Run `gate0` AND `.agents/skills/aov-copyright-guard/scripts/verify_compliance.py` before rendering.
   - **Always stop at Gate 5 Staging** (`qa_scene_sheet.png`, `face_qc_sheet.png`, `GATE5_QA_REPORT.md`) and wait for explicit user approval (`signoff`) before running **Gate 6 Production Packaging** into `06_RENDERED_SHORTS/` (or `06_RENDERED_VIDEOS/`).
5. **Post-Gate 6 Universe Sync (Mandatory):**
   - Immediately after Gate 6 completes, update `episode_id` and `status: "gate6_done"` in `.agents/skills/aov-lore-continuity/resources/season_playlists.json`, sync `01_LORE_MAP/LORE_ROADMAP.md`, and run `python3 .agents/skills/aov-lore-continuity/scripts/continuity_check.py --validate` to confirm `PASS 100%` (`124/124`).
