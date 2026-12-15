---
name: aov-copyright-guard
description: >-
  Enforces copyright, IP compliance, external-collab exclusion, creative adaptation disclosure,
  and safe social platform distribution constraints for AOV Film Factory projects. Activates
  before creating episodes, picking audio/music, generating visual assets, or preparing video
  metadata and uploads for YouTube, TikTok, and Facebook.
---

# AOV Copyright, Adaptation Disclosure & Platform Safety Guard

Use this skill whenever planning, scripting, generating assets, rendering, or publishing videos for the **AOV Film Factory (`VẠN CHUYỆN · AOV - BÌNH NGUYÊN KÝ`)**.

## 1. Core Constraints (Mandatory Rules)

### 🎵 Constraint A: Audio & Music (Strict Content ID Protection)
* **FORBIDDEN:** Do NOT use official AOV / Liên Quân Mobile soundtrack releases, in-game theme songs, or commercial pop songs. These trigger YouTube/TikTok automated Content ID strikes.
* **MANDATORY:** Only use verified royalty-free sound effects and background music (`game sound/`, procedural DSP scores in `assets/audio/`, or verified royalty-free tracks) + Gemini TTS voices.

### 🎨 Constraint B: Visuals, Character Designs & External IP Collab Ban
* **FORBIDDEN:** Do NOT extract or rip 2D official splash arts, 3D official model/cinematic rips, or 1-to-1 copies of copyrighted promotional renders.
* **FORBIDDEN:** Do NOT put official company or tournament logos (Garena, Tencent Games, TiMi Studio, AOG/AIC/APL) onto video frames, thumbnails, or watermarks.
* **FORBIDDEN — External Third-Party Collab Characters (5 Excluded Entries):** NEVER create episodes, character sheets, or thumbnails featuring third-party copyrighted Collab characters (`Superman`, `The Flash`, `Wonder Woman` [DC / Warner Bros], `Charlotte` [SNK], `Wiro` [Wiro Sableng]). The series strictly covers the **124 / 124 original AOV (Athanor) heroes**.
* **MANDATORY:** All visuals must be original AI-generated **AAA CGI derivative cinema interpretations** anchored to `02_CAST/character_sheets/`.

### 🏷️ Constraint C: Branding, Naming & Creative Adaptation Transparency
* **FORBIDDEN:** Never claim or imply the video is `"official"`, `"chính thức"`, `"Garena phát hành"`, `"Tencent release"`, or `"authorized by Tencent"`. Avoid even putting the raw forbidden substrings inside `episode.json` titles/dialogues so automated audits never trip.
* **MANDATORY:** Clearly mark all titles, watermarks, covers, and hashtags with `[Fan-Made]` (or `[AOV Fan-Made · Dựa trên & Phóng tác]`).
* **MANDATORY — Creative Adaptation Commitment (*Dựa trên & Phóng tác*):** Viewers MUST clearly understand that every episode is **based on AOV lore foundations and creatively adapted/linked** (*dựa trên nền tảng cốt truyện gốc và có phóng tác, xâu chuỗi tình tiết điện ảnh*) to showcase all 124 original AOV heroes in one seamless 18-Season narrative.

### 📝 Constraint D: Metadata, Outro Card & Disclaimers
* Every episode published to social platforms MUST include the standard Non-Commercial Fan-Made & Creative Adaptation Disclaimer from [disclaimer_template.txt](./resources/disclaimer_template.txt) (automatically injected via `factory916/_engine/channel_config.json` and `factory169/_engine/channel_config.json` in Gate 6).
* Every rendered video's Outro Card (`03_ENGINE/gate4_compositor.py`) MUST display the concise `[AOV Fan-Made · Dựa trên & Phóng tác]` commitment line.
* Every upload MUST enable the platform's **AI-generated / Altered or synthetic content** disclosure toggle (YouTube Studio, TikTok, Meta Reels).

---

## 2. Pre-Flight Verification Procedure

Before rendering or releasing any episode, run BOTH `gate0` and the automated compliance checker:

```bash
python3 .agents/skills/aov-copyright-guard/scripts/verify_compliance.py <path_to_episode.json>
```

### Verification Criteria:
1. `status == PASS`
2. No forbidden impersonation keywords in titles, dialogues (`lines` / `text`), or `publish` metadata.
3. Hero is NOT one of the 5 excluded external IP Collab characters (`superman`, `the-flash`, `wonder-woman`, `charlotte`, `wiro`).
4. BGM and SFX are located within approved royalty-free directories (`game sound`, `assets/audio`, `royalty_free`).
5. All referenced keyframe images exist and follow original derivative AAA CGI standards.

---

## 3. Upload & Distribution Guide

When uploading to YouTube Shorts, TikTok, Facebook Reels:
1. **Title Format:** `[Fan-Made] <HERO> — <Tiêu Đề Kịch Tính> | VẠN CHUYỆN · AOV - BÌNH NGUYÊN KÝ`
2. **Hashtags:** `#VanChuyen #BinhNguyenKy #LienQuanMobile #AOVShorts #AOVFanMade`
3. **Description:** Include the full `[AOV FAN-MADE · DỰA TRÊN & PHÓNG TÁC]` commitment & disclaimer from [disclaimer_template.txt](./resources/disclaimer_template.txt).
4. **Platform Toggle:** Enable **Altered/Synthetic / AI-generated content** flag before publishing.
