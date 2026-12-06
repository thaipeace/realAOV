---
name: aov-copyright-guard
description: >-
  Enforces copyright, IP compliance, and safe social platform distribution constraints
  for AOV Film Factory projects. Activates before creating episodes, picking audio/music,
  generating visual assets, or preparing video metadata and uploads for YouTube, TikTok, and Facebook.
---

# AOV Copyright & Platform Safety Guard

Use this skill whenever planning, scripting, generating assets, rendering, or publishing videos for the **AOV Film Factory**.

## 1. Core Constraints (Mandatory Rules)

### 🎵 Constraint A: Audio & Music (Strict Content ID Protection)
* **FORBIDDEN:** Do NOT use official AOV / Liên Quân Mobile soundtrack releases, in-game theme songs, or commercial pop songs. These trigger YouTube/TikTok automated Content ID strikes.
* **MANDATORY:** Only use royalty-free sound effects and background music (e.g. from `game sound/`, YouTube Audio Library, Mixkit, or custom Suno/Udio compositions).

### 🎨 Constraint B: Visuals & Character Designs (Derivative Fan-Art)
* **FORBIDDEN:** Do NOT extract or rip 2D official splash arts, 3D official cinematic rips, or 1-to-1 copies of copyrighted promotional renders.
* **FORBIDDEN:** Do NOT put official company logos (Garena, Tencent Games, Timi Studio) onto video frames, thumbnails, or watermarks. This avoids Trademark impersonation claims.
* **MANDATORY:** All visuals must be original AI-generated **Live-Action / Photorealistic interpretations** (classified as transformative derivative fan-art).

### 🏷️ Constraint C: Branding & Naming (Anti-Impersonation)
* **FORBIDDEN:** Never claim or imply the video is "official", "phim chính thức", "Garena phát hành", or "authorized by Tencent".
* **MANDATORY:** Clearly mark all titles, descriptions, and hashtags with `[Fan-Made]` or `AOV Fan Project`.

### 📝 Constraint D: Metadata & Disclaimers
* Every episode published to social platforms MUST include the standard Non-Commercial Fan-Made Disclaimer from [disclaimer_template.txt](./resources/disclaimer_template.txt).

---

## 2. Pre-Flight Verification Procedure

Before rendering or releasing any episode, run the automated compliance checker:

```powershell
& "c:\projects\HaizFlow-main\.venv\Scripts\python.exe" "c:\projects\aovfilmfactory\.agents\skills\aov-copyright-guard\scripts\verify_compliance.py" "<path_to_episode.json>"
```

### Verification Criteria:
1. `status == PASS`
2. No forbidden claiming keywords found in titles, dialogues, or descriptions.
3. BGM and SFX are located within approved royalty-free directories.
4. All referenced images exist and follow the Live-Action design rule.

---

## 3. Upload & Distribution Guide

When uploading to YouTube, TikTok, Facebook Reels:
1. **Title Format:** `[AOV Fan-Made Live-Action] <Episode Title> | Trận Chiến <Tướng A> vs <Tướng B>`
2. **Hashtags:** `#AOV #LienQuanMobile #FanMade #LiveAction #AIAnimation #Athanor`
3. **Description:** Copy the full disclaimer text from [disclaimer_template.txt](./resources/disclaimer_template.txt).
