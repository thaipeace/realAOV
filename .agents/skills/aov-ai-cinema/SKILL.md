---
name: aov-ai-cinema
description: End-to-end Hybrid AI Video Cinema production pipeline for AOV Film Factory (16:9 factory169 & 9:16 factory916) using consistent AAA CGI keyframes, local Apple Silicon MLX Wan2.2-TI2V-5B I2V, Head-Tracked 1080p Face-Lock QC, expressive multi-voice Gemini TTS (gemini-3.8-flash-tts), procedural royalty-free cinema audio, and strict 3-tier 6-gate Staging-to-Production governance. Activate whenever creating a new AOV hero episode, writing canon lore scripts, generating keyframes/I2V clips, fixing face artifacts, or packaging final MP4s.
---

# AOV AI Cinema Factory Skill (`aov-ai-cinema`)

Use this skill for **ALL** AOV Lore Cinema episodes in `/Users/thainguyendev/projects/realAOV`. Legacy 3D/Blender/Hunyuan3D workflows are permanently retired.

## Core Architecture (Mirrors `socialScamStories`)
- **Shared Engine:** `03_ENGINE/` (`cli.py`, `core.py`, `gate0_audit.py`, `gate2_tts.py`, `i2v_mlx.py`, `face_lock.py`, `gate3_audio.py`, `gate4_compositor.py`, `gate5_qa.py`, `gate6_package.py`)
- **Factories:** `factory169/` (16:9 Full HD 24fps Cinema) and `factory916/` (9:16 Vertical Shorts)
- **Harnesses (READ BEFORE EVERY EPISODE):**
  - `00_HARNESS_GUIDELINES/STORY_AND_LORE_HARNESS.md`
  - `00_HARNESS_GUIDELINES/EPISODE_PRODUCTION_HARNESS.md`
  - `00_HARNESS_GUIDELINES/VISUAL_MOTION_AND_FACELOCK_HARNESS.md`
- **Lore & Cast Databases:** `01_LORE_MAP/aov_heroes_master.json`, `02_CAST/cast.json`, `02_CAST/character_sheets/`

## Mandatory Production Rules
1. **Canon Lore First, Season-Playlist Continuity & Zero Wikipedia Narration:** Always activate `aov-lore-continuity` and run `python3 .agents/skills/aov-lore-continuity/scripts/continuity_check.py <hero_slug>` BEFORE outlining or writing a script. Verify hero canon lore in `01_LORE_MAP/aov_heroes_master.json` + official sources if empty. Embed required incoming/outgoing Season Playlist breadcrumbs, obey chronological causal locks, and enforce a **Neutral Universe Cliffhanger** for any Shared Bridge Hero (`🔁`, appearing in ≥ 2 Seasons). Draft a reviewable script with Continuity Matrix, Setup–Payoff map, 00:00 Hook, 3-beat Climax (`summon -> direct impact -> battlefield zoom-out`), tight aftermath (`≤ 9s`), and hard cut to black. Wait for user script sign-off before rendering.
2. **Character Sheet Lock & Small-Face VAE Law:**
   - Generate and visually verify a 10/10 Master Character Sheet in `02_CAST/character_sheets/` first, and reference it in every hero scene keyframe.
   - **NEVER** use raw Wan2.2 `960×544` I2V on medium/wide hero shots without running `facelock` and visually inspecting the zoomed `300×300` `face_qc_sheet.png`!
   - If a full-body climax shot scales heavily (risking neck lag), render the hero summon natively at crisp 1080p Level B with animated spell VFX (`MeteorShowerField`), then cut to an explosive AI I2V impact shot (`s09b`) and dramatic aerial battlefield zoom-out (`s09c`).
   - Always lock camera stability in action I2V prompts (`"Steady locked camera, strictly NO camera rotation"`). Never mix unanchored pure T2V clips with CGI keyframes.
3. **Expressive Gemini TTS (`gemini-3.8-flash-tts`) & Real-TTS Retiming:**
   - Lock 1 single model & distinct Southern voice per character in `02_CAST/cast.json`. NEVER use `asetrate` or `atempo`.
   - Always listen/inspect generated `.wav` lines to verify pronunciation and unclipped endings, then retime `episode.json` to actual WAV durations with `≥ 0.30s` visual lead-in before voice.
4. **Strict Copyright, VCH Branding & Staging Governance (`AGENTS.md` + `aov-copyright-guard`):**
   - **Channel Identity:** Ecosystem `VẠN CHUYỆN` (`VCH` red badge + `AOV - BÌNH NGUYÊN KÝ` top-left, `[Fan-Made]` top-right, subtle `VẠN CHUYỆN` watermark lower-right safe zone). Covers both **Hero Lore Cinema** and future **Esports Iconic Clash AI Re-enactments** (strictly derivative AI CGI — NEVER broadcast footage or official tournament logos).
   - 100% derivative CGI visuals, 100% royalty-free audio (`game sound/` + procedural DSP + Gemini TTS), mandatory `[Fan-Made]` title tag, on-screen `[Fan-Made]` badge, and non-commercial disclaimer.
   - **Always stop at Gate 5 Staging** and wait for explicit user approval (`signoff`) before running **Gate 6 Production Packaging** into `06_RENDERED_SHORTS/` (or `06_RENDERED_VIDEOS/`).
