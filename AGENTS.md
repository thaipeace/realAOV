# AOV Film Factory Workspace Constraints & Rules

Whenever working in this workspace, the agent MUST strictly enforce these copyright, IP, and platform safety rules:

1. **Strict Audio Safety (No Content ID Strikes):**
   - NEVER use official game OSTs or commercial pop music for BGM.
   - ONLY use verified royalty-free audio (e.g., from `game sound/`, YouTube Audio Library, Mixkit).

2. **Derivative Live-Action Visuals Only:**
   - ALL characters must be original photorealistic AI Live-Action interpretations.
   - NEVER extract or use official 3D model rips or 2D splash arts from the official game.
   - NEVER add official logos (Garena, Tencent, Timi Studio) to video frames or thumbnails.

3. **Anti-Impersonation & Fan-Made Labelling:**
   - NEVER label any episode or project as "chính thức" or "official".
   - ALL titles and video packages must state `[Fan-Made]` or `AOV Fan Project`.

4. **Automated Verification:**
   - Before executing video rendering in `factory_engine.py`, verify episode compliance using `.agents/skills/aov-copyright-guard/scripts/verify_compliance.py`.
   - Ensure published metadata includes the non-commercial disclaimer from `.agents/skills/aov-copyright-guard/resources/disclaimer_template.txt`.
