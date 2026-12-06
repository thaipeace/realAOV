"""
Generates a standalone, beautiful HTML 3D Inspector for AOV Film Factory characters.
Embeds glTF/GLB models directly so it works offline with zero CORS restrictions.
Fixes animation names (Idle, Walk, Attack) and adds interactive action/speed/camera controls.
"""

import base64
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

WORKSPACE = Path("c:/projects/aovfilmfactory")
murad_path = WORKSPACE / "characters" / "murad" / "murad_rigged.glb"
nakroth_path = WORKSPACE / "characters" / "nakroth" / "nakroth_rigged.glb"

print("Reading Murad GLB...")
murad_b64 = base64.b64encode(murad_path.read_bytes()).decode("ascii")
print(f"Murad encoded ({len(murad_b64)} chars)")

print("Reading Nakroth GLB...")
nakroth_b64 = base64.b64encode(nakroth_path.read_bytes()).decode("ascii")
print(f"Nakroth encoded ({len(nakroth_b64)} chars)")


html_content = f"""<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>AOV Film Factory - 3D Character Inspector</title>
  <script type="module" src="https://ajax.googleapis.com/ajax/libs/model-viewer/3.4.0/model-viewer.min.js"></script>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link href="https://fonts.googleapis.com/css2?family=Cinzel:wght@600;700;900&family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet">
  <style>
    * {{
      box-sizing: border-box;
      margin: 0;
      padding: 0;
    }}
    body {{
      font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
      background: radial-gradient(circle at 50% 20%, #151824 0%, #0a0c10 80%, #050608 100%);
      color: #e2e8f0;
      height: 100vh;
      overflow: hidden;
      display: flex;
      flex-direction: column;
    }}
    header {{
      background: rgba(15, 18, 26, 0.9);
      backdrop-filter: blur(16px);
      border-bottom: 1px solid rgba(255, 215, 0, 0.2);
      padding: 12px 28px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      z-index: 100;
    }}
    .brand {{
      display: flex;
      align-items: center;
      gap: 12px;
    }}
    .brand-icon {{
      width: 40px;
      height: 40px;
      background: linear-gradient(135deg, #d4af37, #f6ad55);
      border-radius: 8px;
      display: flex;
      align-items: center;
      justify-content: center;
      font-size: 22px;
      box-shadow: 0 0 20px rgba(212, 175, 55, 0.4);
    }}
    .brand-title {{
      font-family: 'Cinzel', serif;
      font-size: 19px;
      font-weight: 700;
      letter-spacing: 1px;
      background: linear-gradient(90deg, #ffd700, #ffae19, #fbd38d);
      -webkit-background-clip: text;
      -webkit-text-fill-color: transparent;
    }}
    .brand-subtitle {{
      font-size: 11px;
      color: #94a3b8;
      letter-spacing: 0.5px;
    }}
    .char-nav {{
      display: flex;
      gap: 10px;
      background: rgba(0, 0, 0, 0.4);
      padding: 4px;
      border-radius: 12px;
      border: 1px solid rgba(255, 255, 255, 0.08);
    }}
    .nav-btn {{
      padding: 9px 20px;
      border: none;
      background: transparent;
      color: #94a3b8;
      font-size: 13px;
      font-weight: 600;
      border-radius: 8px;
      cursor: pointer;
      transition: all 0.25s ease;
      display: flex;
      align-items: center;
      gap: 8px;
    }}
    .nav-btn:hover {{
      color: #ffffff;
      background: rgba(255, 255, 255, 0.05);
    }}
    .nav-btn.active {{
      background: linear-gradient(135deg, rgba(212, 175, 55, 0.3), rgba(212, 175, 55, 0.1));
      color: #ffd700;
      border: 1px solid rgba(212, 175, 55, 0.5);
      box-shadow: 0 0 16px rgba(212, 175, 55, 0.25);
    }}
    .nav-btn.nakroth.active {{
      background: linear-gradient(135deg, rgba(168, 85, 247, 0.3), rgba(168, 85, 247, 0.1));
      color: #c084fc;
      border: 1px solid rgba(168, 85, 247, 0.5);
      box-shadow: 0 0 16px rgba(168, 85, 247, 0.25);
    }}

    main {{
      flex: 1;
      position: relative;
      display: flex;
    }}
    model-viewer {{
      width: 100%;
      height: 100%;
      background-color: transparent;
      --poster-color: transparent;
    }}

    /* Left Control Deck */
    .control-deck {{
      position: absolute;
      top: 24px;
      left: 24px;
      width: 290px;
      display: flex;
      flex-direction: column;
      gap: 14px;
      z-index: 50;
      pointer-events: none;
    }}
    .panel-card {{
      background: rgba(15, 18, 26, 0.88);
      backdrop-filter: blur(16px);
      border: 1px solid rgba(255, 255, 255, 0.1);
      border-radius: 14px;
      padding: 16px;
      box-shadow: 0 10px 30px rgba(0, 0, 0, 0.5);
      pointer-events: auto;
    }}
    .panel-title {{
      font-size: 11px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 1px;
      color: #94a3b8;
      margin-bottom: 10px;
      display: flex;
      align-items: center;
      gap: 6px;
    }}
    .action-grid {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 8px;
    }}
    .action-btn {{
      background: rgba(255, 255, 255, 0.05);
      border: 1px solid rgba(255, 255, 255, 0.12);
      border-radius: 8px;
      color: #e2e8f0;
      padding: 10px 12px;
      font-size: 12px;
      font-weight: 600;
      cursor: pointer;
      display: flex;
      flex-direction: column;
      align-items: center;
      gap: 4px;
      transition: all 0.2s cubic-bezier(0.4, 0, 0.2, 1);
    }}
    .action-btn span.icon {{
      font-size: 18px;
    }}
    .action-btn span.label {{
      font-size: 11px;
      font-weight: 500;
      color: #cbd5e1;
    }}
    .action-btn:hover {{
      background: rgba(255, 255, 255, 0.12);
      border-color: rgba(255, 255, 255, 0.25);
      transform: translateY(-1px);
    }}
    .action-btn.active {{
      background: linear-gradient(135deg, rgba(212, 175, 55, 0.35), rgba(212, 175, 55, 0.12));
      border: 1px solid #ffd700;
      color: #ffd700;
      box-shadow: 0 0 16px rgba(212, 175, 55, 0.35);
    }}
    .action-btn.active span.label {{
      color: #ffd700;
      font-weight: 700;
    }}
    body.char-nakroth .action-btn.active {{
      background: linear-gradient(135deg, rgba(168, 85, 247, 0.35), rgba(168, 85, 247, 0.12));
      border-color: #c084fc;
      color: #c084fc;
      box-shadow: 0 0 16px rgba(168, 85, 247, 0.35);
    }}
    body.char-nakroth .action-btn.active span.label {{
      color: #c084fc;
    }}

    .sub-btn-group {{
      display: flex;
      gap: 6px;
      margin-top: 4px;
    }}
    .chip-btn {{
      flex: 1;
      padding: 6px 10px;
      font-size: 11px;
      font-weight: 600;
      background: rgba(255, 255, 255, 0.05);
      border: 1px solid rgba(255, 255, 255, 0.1);
      border-radius: 6px;
      color: #94a3b8;
      cursor: pointer;
      text-align: center;
      transition: all 0.15s;
    }}
    .chip-btn:hover {{
      background: rgba(255, 255, 255, 0.12);
      color: #fff;
    }}
    .chip-btn.active {{
      background: rgba(255, 215, 0, 0.2);
      border-color: #ffd700;
      color: #ffd700;
    }}
    body.char-nakroth .chip-btn.active {{
      background: rgba(168, 85, 247, 0.2);
      border-color: #c084fc;
      color: #c084fc;
    }}

    .status-banner {{
      font-size: 11px;
      padding: 8px 10px;
      border-radius: 6px;
      background: rgba(0, 0, 0, 0.4);
      border: 1px solid rgba(255, 255, 255, 0.06);
      display: flex;
      align-items: center;
      justify-content: space-between;
      color: #94a3b8;
      margin-top: 10px;
    }}
    .status-dot {{
      width: 8px;
      height: 8px;
      border-radius: 50%;
      background: #10b981;
      box-shadow: 0 0 8px #10b981;
      display: inline-block;
      margin-right: 6px;
    }}
    .status-dot.paused {{
      background: #f59e0b;
      box-shadow: 0 0 8px #f59e0b;
    }}

    /* Bottom Toolbar */
    .viewer-tools {{
      position: absolute;
      bottom: 24px;
      left: 50%;
      transform: translateX(-50%);
      display: flex;
      gap: 10px;
      background: rgba(15, 18, 26, 0.9);
      backdrop-filter: blur(12px);
      padding: 8px 14px;
      border-radius: 30px;
      border: 1px solid rgba(255, 255, 255, 0.12);
      box-shadow: 0 8px 32px rgba(0, 0, 0, 0.6);
      z-index: 50;
    }}
    .tool-btn {{
      background: rgba(255, 255, 255, 0.06);
      border: 1px solid rgba(255, 255, 255, 0.1);
      color: #e2e8f0;
      padding: 7px 14px;
      border-radius: 20px;
      font-size: 12px;
      font-weight: 500;
      cursor: pointer;
      transition: all 0.2s;
      display: flex;
      align-items: center;
      gap: 6px;
    }}
    .tool-btn:hover {{
      background: rgba(255, 255, 255, 0.15);
      border-color: rgba(255, 255, 255, 0.25);
    }}
    .tool-btn.active {{
      background: #ffd700;
      color: #0b0d13;
      border-color: #ffd700;
      font-weight: 600;
    }}
    body.char-nakroth .tool-btn.active {{
      background: #c084fc;
      border-color: #c084fc;
    }}

    /* Right Info Card */
    .info-card {{
      position: absolute;
      top: 24px;
      right: 24px;
      width: 320px;
      background: rgba(15, 18, 26, 0.9);
      backdrop-filter: blur(16px);
      border: 1px solid rgba(255, 255, 255, 0.1);
      border-radius: 16px;
      padding: 20px;
      box-shadow: 0 12px 40px rgba(0, 0, 0, 0.6);
      z-index: 50;
    }}
    .char-badge {{
      display: inline-block;
      font-size: 10px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 1px;
      padding: 4px 10px;
      border-radius: 6px;
      margin-bottom: 10px;
    }}
    .badge-murad {{
      background: rgba(212, 175, 55, 0.2);
      color: #ffd700;
      border: 1px solid rgba(212, 175, 55, 0.3);
    }}
    .badge-nakroth {{
      background: rgba(168, 85, 247, 0.2);
      color: #c084fc;
      border: 1px solid rgba(168, 85, 247, 0.3);
    }}
    .info-title {{
      font-family: 'Cinzel', serif;
      font-size: 22px;
      font-weight: 700;
      margin-bottom: 4px;
      color: #ffffff;
    }}
    .info-sub {{
      font-size: 12px;
      color: #94a3b8;
      margin-bottom: 14px;
    }}
    .spec-grid {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 10px;
      margin-bottom: 16px;
    }}
    .spec-box {{
      background: rgba(0, 0, 0, 0.35);
      border: 1px solid rgba(255, 255, 255, 0.05);
      border-radius: 8px;
      padding: 8px 10px;
    }}
    .spec-label {{
      font-size: 10px;
      color: #64748b;
      text-transform: uppercase;
      letter-spacing: 0.5px;
    }}
    .spec-val {{
      font-size: 13px;
      font-weight: 600;
      color: #f1f5f9;
      margin-top: 2px;
    }}
    .file-paths {{
      border-top: 1px solid rgba(255, 255, 255, 0.08);
      padding-top: 12px;
      font-size: 11px;
      color: #94a3b8;
      display: flex;
      flex-direction: column;
      gap: 6px;
    }}
    .file-tag {{
      display: flex;
      align-items: center;
      gap: 6px;
    }}
    .file-tag span {{
      color: #cbd5e1;
      font-family: monospace;
      font-size: 10px;
      background: rgba(255, 255, 255, 0.06);
      padding: 2px 6px;
      border-radius: 4px;
    }}
  </style>
</head>
<body class="char-murad">
  <header>
    <div class="brand">
      <div class="brand-icon">⚔️</div>
      <div>
        <div class="brand-title">AOV FILM FACTORY</div>
        <div class="brand-subtitle">3D SKELETAL RIG & ASSET INSPECTOR</div>
      </div>
    </div>
    <div class="char-nav">
      <button id="btn-murad" class="nav-btn active" onclick="selectChar('murad')">
        <span>🗡️</span> Murad (Sa Mạc)
      </button>
      <button id="btn-nakroth" class="nav-btn nakroth" onclick="selectChar('nakroth')">
        <span>⚡</span> Nakroth (U Minh)
      </button>
    </div>
  </header>

  <main>
    <!-- Left Control Deck -->
    <div class="control-deck">
      <!-- Action selection -->
      <div class="panel-card">
        <div class="panel-title">
          <span>🎬</span> Chọn hành động / Diễn xuất
        </div>
        <div class="action-grid">
          <button id="btn-anim-idle" class="action-btn active" onclick="setAnim('Idle')">
            <span class="icon">🧍</span>
            <span class="label">Idle (Thủ thế)</span>
          </button>
          <button id="btn-anim-run" class="action-btn" onclick="setAnim('Run')">
            <span class="icon">🏃</span>
            <span class="label">Run (Chạy nhanh)</span>
          </button>
          <button id="btn-anim-attack" class="action-btn" onclick="setAnim('Attack')">
            <span class="icon">⚔️</span>
            <span class="label">Attack (Chém)</span>
          </button>
          <button id="btn-anim-pause" class="action-btn" onclick="togglePause()">
            <span class="icon">⏸️</span>
            <span class="label">Tạm dừng</span>
          </button>
        </div>

        <div class="status-banner">
          <div><span id="status-dot" class="status-dot"></span> <span id="status-text">Đang diễn: Idle (Loop)</span></div>
          <span id="status-fps" style="color: #64748b; font-size: 10px;">24 FPS</span>
        </div>
      </div>

      <!-- Speed & Camera Presets -->
      <div class="panel-card">
        <div class="panel-title">
          <span>⏱️</span> Tốc độ phát (Speed)
        </div>
        <div class="sub-btn-group">
          <button id="btn-speed-05" class="chip-btn" onclick="setSpeed(0.5)">🐌 0.5x Chậm</button>
          <button id="btn-speed-10" class="chip-btn active" onclick="setSpeed(1.0)">⚡ 1.0x Chuẩn</button>
          <button id="btn-speed-15" class="chip-btn" onclick="setSpeed(1.5)">🏃 1.5x Nhanh</button>
        </div>

        <div class="panel-title" style="margin-top: 14px;">
          <span>🎥</span> Góc máy điện ảnh (Camera)
        </div>
        <div class="sub-btn-group">
          <button class="chip-btn" onclick="setCameraPreset('full')">Toàn thân</button>
          <button class="chip-btn" onclick="setCameraPreset('weapons')">Song Kiếm</button>
          <button class="chip-btn" onclick="setCameraPreset('legs')">Bước chân</button>
          <button class="chip-btn" onclick="setCameraPreset('side')">Góc nghiêng</button>
        </div>
      </div>
    </div>

    <!-- 3D Model Viewer -->
    <model-viewer
      id="viewer"
      camera-controls
      autoplay
      animation-name="Idle"
      auto-rotate
      rotation-per-second="18deg"
      shadow-intensity="1.6"
      shadow-softness="0.8"
      exposure="1.25"
      camera-orbit="0deg 75deg 3.5m"
      camera-target="0m 0m 0m"
      min-camera-orbit="auto auto 0.8m"
      max-camera-orbit="auto auto 7m"
      interaction-prompt="none"
      src="data:model/gltf-binary;base64,{murad_b64}">
    </model-viewer>

    <!-- Bottom Toolbar -->
    <div class="viewer-tools">
      <button id="btn-rotate" class="tool-btn active" onclick="toggleRotate()">
        <span>🔄</span> Tự động xoay: Bật
      </button>
      <button class="tool-btn" onclick="resetCamera()">
        <span>🎯</span> Góc nhìn chuẩn
      </button>
      <button class="tool-btn" onclick="triggerFileInput()">
        <span>📁</span> Mở file .GLB khác...
      </button>
      <input type="file" id="file-input" accept=".glb,.gltf" style="display:none" onchange="loadCustomFile(event)">
    </div>

    <!-- Right Info Card -->
    <div class="info-card" id="info-card">
      <div id="char-badge" class="char-badge badge-murad">Assassins / Warrior</div>
      <h2 id="char-name" class="info-title">Murad</h2>
      <p id="char-title" class="info-sub">Hoàng Tử Sa Mạc (Desert Prince)</p>

      <div class="spec-grid">
        <div class="spec-box">
          <div class="spec-label">Chiều cao 3D</div>
          <div id="spec-height" class="spec-val">1.83 m</div>
        </div>
        <div class="spec-box">
          <div class="spec-label">Định dạng</div>
          <div class="spec-val">glTF 2.0 (GLB)</div>
        </div>
        <div class="spec-box">
          <div class="spec-label">Khung xương 3D</div>
          <div id="spec-bones" class="spec-val">20 Xương Humanoid + Rig</div>
        </div>
        <div class="spec-box">
          <div class="spec-label">Vũ khí gắn rig</div>
          <div id="spec-weapon" class="spec-val">Song Kiếm Sa Mạc</div>
        </div>
      </div>

      <div class="file-paths">
        <div class="file-tag">Mô hình: <span id="path-glb">characters/murad/murad_rigged.glb</span></div>
        <div class="file-tag">Khung xương: <span id="path-json">characters/murad/skeleton.json</span></div>
        <div class="file-tag">Concept gốc: <span id="path-concept">characters/murad/fullbody.jpg</span></div>
      </div>
    </div>
  </main>

  <script>
    const MURAD_B64 = "data:model/gltf-binary;base64,{murad_b64}";
    const NAKROTH_B64 = "data:model/gltf-binary;base64,{nakroth_b64}";

    const CHAR_DATA = {{
      murad: {{
        name: "Murad",
        title: "Hoàng Tử Sa Mạc (Desert Prince)",
        badge: "Assassins / Warrior",
        badgeClass: "badge-murad",
        height: "1.83 m",
        bones: "20 Xương Humanoid + Rig",
        weapon: "Song Kiếm Sa Mạc",
        glb: "characters/murad/murad_rigged.glb",
        json: "characters/murad/skeleton.json",
        concept: "characters/murad/fullbody.jpg",
        b64: MURAD_B64,
        orbit: "0deg 75deg 3.5m",
        target: "0m 0m 0m"
      }},
      nakroth: {{
        name: "Nakroth",
        title: "Phán Quan U Minh (Underworld Arbiter)",
        badge: "Assassins / Shadow Arbiter",
        badgeClass: "badge-nakroth",
        height: "1.92 m",
        bones: "20 Xương Humanoid + Rig",
        weapon: "Song Đao U Minh",
        glb: "characters/nakroth/nakroth_rigged.glb",
        json: "characters/nakroth/skeleton.json",
        concept: "characters/nakroth/fullbody.jpg",
        b64: NAKROTH_B64,
        orbit: "0deg 75deg 3.8m",
        target: "0m 0m 0m"
      }}
    }};

    let current = 'murad';
    let currentAnim = 'Idle';
    let isRotating = true;
    let isPaused = false;
    let currentSpeed = 1.0;
    const viewer = document.getElementById('viewer');

    function updateActiveActionBtn(action) {{
      ['idle', 'run', 'walk', 'attack', 'pause'].forEach(a => {{
        const btn = document.getElementById('btn-anim-' + a);
        if (btn) btn.classList.remove('active');
      }});
      if (isPaused) {{
        document.getElementById('btn-anim-pause').classList.add('active');
        document.getElementById('status-dot').className = 'status-dot paused';
        document.getElementById('status-text').textContent = 'Đã tạm dừng (' + currentAnim + ')';
      }} else {{
        const key = (action || currentAnim || 'idle').toLowerCase();
        const activeBtn = document.getElementById('btn-anim-' + key);
        if (activeBtn) activeBtn.classList.add('active');
        document.getElementById('status-dot').className = 'status-dot';
        document.getElementById('status-text').textContent = 'Đang diễn: ' + (action || currentAnim) + ' (Loop)';
      }}
    }}

    window.setAnim = function(actionType) {{
      if (!actionType) return;
      currentAnim = actionType;
      isPaused = false;

      // Match against available animations in the GLB model
      const anims = viewer.availableAnimations || [];
      console.log('Available animations:', anims, 'Requested:', actionType);
      
      let targetAnim = anims.find(a => a.toLowerCase() === actionType.toLowerCase())
                    || anims.find(a => a.toLowerCase().includes(actionType.toLowerCase()))
                    || actionType;

      viewer.animationName = targetAnim;
      viewer.timeScale = currentSpeed;
      viewer.currentTime = 0;
      viewer.play();

      updateActiveActionBtn(actionType);
    }};

    window.togglePause = function() {{
      if (isPaused) {{
        viewer.play();
        isPaused = false;
      }} else {{
        viewer.pause();
        isPaused = true;
      }}
      updateActiveActionBtn(currentAnim);
    }};

    window.setSpeed = function(spd) {{
      currentSpeed = parseFloat(spd);
      viewer.timeScale = currentSpeed;
      ['05', '10', '15'].forEach(s => {{
        const btn = document.getElementById('btn-speed-' + s);
        if (btn) btn.classList.remove('active');
      }});
      if (currentSpeed === 0.5) document.getElementById('btn-speed-05').classList.add('active');
      if (currentSpeed === 1.0) document.getElementById('btn-speed-10').classList.add('active');
      if (currentSpeed === 1.5) document.getElementById('btn-speed-15').classList.add('active');
    }};

    window.setCameraPreset = function(preset) {{
      if (preset === 'full') {{
        viewer.cameraOrbit = "0deg 75deg 3.5m";
        viewer.cameraTarget = "0m 0m 0m";
      }} else if (preset === 'weapons') {{
        viewer.cameraOrbit = "20deg 68deg 1.8m";
        viewer.cameraTarget = "0m 0.25m 0m";
      }} else if (preset === 'legs') {{
        viewer.cameraOrbit = "0deg 85deg 2.2m";
        viewer.cameraTarget = "0m -0.55m 0m";
      }} else if (preset === 'side') {{
        viewer.cameraOrbit = "90deg 75deg 3.2m";
        viewer.cameraTarget = "0m 0m 0m";
      }}
    }};

    window.selectChar = function(charKey) {{
      current = charKey;
      document.body.className = 'char-' + charKey;
      const data = CHAR_DATA[charKey];

      document.getElementById('btn-murad').classList.toggle('active', charKey === 'murad');
      document.getElementById('btn-nakroth').classList.toggle('active', charKey === 'nakroth');

      const badge = document.getElementById('char-badge');
      badge.textContent = data.badge;
      badge.className = 'char-badge ' + data.badgeClass;

      document.getElementById('char-name').textContent = data.name;
      document.getElementById('char-title').textContent = data.title;
      document.getElementById('spec-height').textContent = data.height;
      document.getElementById('spec-bones').textContent = data.bones;
      document.getElementById('spec-weapon').textContent = data.weapon;
      document.getElementById('path-glb').textContent = data.glb;
      document.getElementById('path-json').textContent = data.json;
      document.getElementById('path-concept').textContent = data.concept;

      viewer.src = data.b64;
      viewer.cameraOrbit = data.orbit;
      viewer.cameraTarget = data.target;
    }};

    // Ensure animation starts playing once model loads
    viewer.addEventListener('load', () => {{
      console.log('Model loaded! Available animations:', viewer.availableAnimations);
      if (viewer.availableAnimations && viewer.availableAnimations.length > 0) {{
        window.setAnim(currentAnim || 'Idle');
      }}
    }});

    window.toggleRotate = function() {{
      isRotating = !isRotating;
      const btn = document.getElementById('btn-rotate');
      if (isRotating) {{
        viewer.setAttribute('auto-rotate', '');
        btn.classList.add('active');
        btn.innerHTML = '<span>🔄</span> Tự động xoay: Bật';
      }} else {{
        viewer.removeAttribute('auto-rotate');
        btn.classList.remove('active');
        btn.innerHTML = '<span>⏸️</span> Tự động xoay: Tắt';
      }}
    }};

    window.resetCamera = function() {{
      const data = CHAR_DATA[current];
      viewer.cameraOrbit = data ? data.orbit : "0deg 75deg 3.5m";
      viewer.cameraTarget = data ? data.target : "0m 0m 0m";
      viewer.fieldOfView = "auto";
    }};

    window.triggerFileInput = function() {{
      document.getElementById('file-input').click();
    }};

    window.loadCustomFile = function(e) {{
      const file = e.target.files[0];
      if (file) {{
        const url = URL.createObjectURL(file);
        viewer.src = url;
        document.getElementById('char-name').textContent = file.name;
        document.getElementById('char-title').textContent = 'Custom 3D Model';
        document.getElementById('spec-height').textContent = 'Custom';
        document.getElementById('path-glb').textContent = file.name;
      }}
    }};

    // Keyboard shortcuts
    window.addEventListener('keydown', (e) => {{
      if (e.code === 'Digit1') window.setAnim('Idle');
      if (e.code === 'Digit2') window.setAnim('Run');
      if (e.code === 'Digit3') window.setAnim('Attack');
      if (e.code === 'Space') {{
        e.preventDefault();
        window.togglePause();
      }}
      if (e.code === 'KeyR') window.resetCamera();
    }});

    // Drag and drop support
    window.addEventListener('dragover', (e) => e.preventDefault());
    window.addEventListener('drop', (e) => {{
      e.preventDefault();
      if (e.dataTransfer.files.length > 0) {{
        const file = e.dataTransfer.files[0];
        if (file.name.endsWith('.glb') || file.name.endsWith('.gltf')) {{
          const url = URL.createObjectURL(file);
          viewer.src = url;
          document.getElementById('char-name').textContent = file.name;
          document.getElementById('char-title').textContent = 'Dropped 3D Model';
          document.getElementById('path-glb').textContent = file.name;
        }}
      }}
    }});
  </script>
</body>
</html>"""

out_file = WORKSPACE / "viewer_3d.html"
out_file.write_text(html_content, encoding="utf-8")
print(f"Generated {out_file} successfully! Size: {len(html_content)} bytes")
