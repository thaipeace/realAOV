# AOV Film Factory Workspace Constraints & Rules

Whenever working in this workspace, the agent MUST strictly enforce these copyright, IP, production governance, and platform safety rules:

1. **Strict Audio Safety (No Content ID Strikes):**
   - NEVER use official game OSTs or commercial pop music for BGM.
   - ONLY use verified royalty-free audio (e.g., `game sound/`, procedural DSP score saved in `assets/audio/`, and Gemini TTS voices).

2. **Derivative AI Cinema Visuals Only:**
   - ALL characters and scenes must be original derivative AAA CGI AI interpretations locked to `02_CAST/character_sheets/`.
   - NEVER extract or use official 3D model rips or 2D splash arts from the official game.
   - NEVER add official logos (Garena, Tencent, Timi Studio) to video frames or thumbnails.

3. **Anti-Impersonation, Fan-Made Labelling & Creative Adaptation Disclosure:**
   - NEVER label any episode or project as "chính thức" or "official".
   - ALL titles, video watermarks, thumbnails, Outro Cards, and publish packages must clearly state `[Fan-Made]` or `[AOV Fan-Made · Dựa trên & Phóng tác]`, informing viewers that episodes are **based on AOV lore foundations and creatively adapted/linked** (*dựa trên cốt truyện gốc và có phóng tác, xâu chuỗi tình tiết điện ảnh*) to showcase all 124 original AOV heroes (excluding 5 external IP collabs: DC, SNK, Wiro).

4. **3-Tier × 6-Gate Factory Governance (AI Cinema Pipeline):**
   - Every episode MUST be produced via the unified factory engine (`factory169/_engine/run.py` or `factory916/_engine/run.py`) backed by `03_ENGINE/` and `00_HARNESS_GUIDELINES/`.
   - Always run `gate0` and `.agents/skills/aov-copyright-guard/scripts/verify_compliance.py` before rendering.
   - Always stop at **Staging (`Gate 5`)** with visual QA sheets (`qa_scene_sheet.png`, `face_qc_sheet.png`) for user sign-off before running **Gate 6 Production Packaging** into `06_RENDERED_VIDEOS/` or `06_RENDERED_SHORTS/`.
   - Ensure every published package includes the non-commercial disclaimer from `.agents/skills/aov-copyright-guard/resources/disclaimer_template.txt` and platform AI-content disclosure.
