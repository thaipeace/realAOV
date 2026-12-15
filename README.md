# VẠN CHUYỆN (`VCH`) · AOV - BÌNH NGUYÊN KÝ (`realAOV`)
> Nhà máy sản xuất phim ngắn & series dọc 9:16 (**`VCH` · `AOV - BÌNH NGUYÊN KÝ`**, thuộc hệ sinh thái **VẠN CHUYỆN** · **`[Fan-Made · Dựa trên & Phóng tác]`**) với 2 trụ nội dung:
> 1. **Trụ 1 — Lore Vũ Trụ Athanor (`124 / 124` tướng gốc AOV × `18` Season Playlist):** Mục tiêu #1 trình diễn trọn vẹn từng vị tướng gốc Liên Quân Mobile (loại trừ 5 nhân vật Collab bản quyền ngoài DC/SNK/Wiro); mục tiêu #2 phóng tác và xâu chuỗi kịch bản liền mạch xuyên suốt 18 Season.
> 2. **Trụ 2 — Đại Chiến Đội Tuyển Esports AI CGI:** Tái hiện điện ảnh 100% bằng AI (tuyệt đối không dùng footage phát sóng gốc hay logo giải đấu có bản quyền).
>
> Vận hành bằng **Hybrid AI Video I2V cục bộ (Apple Silicon MLX Wan2.2-TI2V-5B) + Multi-Face 1080p Head-Tracked Face-Lock + Gemini TTS (`gemini-3.8-flash-tts`)** theo kiến trúc **3 Tầng × 6 Cổng**.

## Cấu trúc thư mục
- `00_HARNESS_GUIDELINES/` — Bộ luật kể chuyện & phóng tác Lore, quy trình 3 tầng × 6 cổng, định luật VAE 16× & Face-Lock.
- `01_LORE_MAP/` — Cơ sở dữ liệu Lore tướng Athanor (`aov_heroes_master.json`, `epic_conflicts.json`, `LORE_ROADMAP.md` phủ 124/124 tướng).
- `02_CAST/` — Bảng giọng khóa cố định (`cast.json`) và Master Character Sheets (`character_sheets/`).
- `03_ENGINE/` — Engine dùng chung cho mọi tập (Gate 0 → Gate 6, I2V MLX, Multi-Face Face-Lock, Audio Mastering, Hybrid Compositor + Outro Card `[Dựa trên & Phóng tác]`).
- `factory916/` — Nhà máy video dọc **9:16 Shorts/TikTok/Reels (`1080×1920`, 24fps)** — nhà máy chính đang chạy Season 1 (`7/7 ✅`) → Season 2A (`124/124`).
- `factory169/` — Nhà máy phim ngang **16:9 Full HD (`1920×1080`, 24fps)**.
- `season/` — Hồ sơ tổng kết & hướng dẫn đăng tải từng Season Playlist hoàn thiện (vd: `season/sesson1/`).
- `06_RENDERED_SHORTS/` & `06_RENDERED_VIDEOS/` — Kho Master MP4 đã qua duyệt Gate 6 sẵn sàng đăng tải.
- `game sound/` & `assets/audio/` — Kho SFX Mixkit & nhạc nền procedural DSP 100% sạch bản quyền.
- `tools/` — Runtime MLX cục bộ (gitignored: `python311/`, `venv_video/`, `mlx-video/`, `bin/ffmpeg`, `models/Wan2.2-TI2V-5B-mlx-q8/`).

## Lệnh vận hành nhanh (`factory916`)
```bash
PY="tools/venv_video/bin/python"
python3 .agents/skills/aov-lore-continuity/scripts/continuity_check.py 11596    # Kiểm tra continuity trước khi viết kịch bản
$PY factory916/_engine/run.py new EP11 --slug Edras_ThanhQuangDaoSu_916 --hero "Edras"
$PY factory916/_engine/run.py gate0 EP11 --require-i2v
python3 .agents/skills/aov-copyright-guard/scripts/verify_compliance.py factory916/materialAndDraft/EP11/episode.json
$PY factory916/_engine/run.py i2v EP11
$PY factory916/_engine/run.py facelock EP11
$PY factory916/_engine/run.py gate EP11 2    # Gemini TTS (gemini-3.8-flash-tts)
$PY factory916/_engine/run.py gate EP11 3    # Hòa âm 48kHz stereo sạch bản quyền
$PY factory916/_engine/run.py gate EP11 4    # Dựng Hybrid 1080p Staging MP4
$PY factory916/_engine/run.py gate EP11 5 --skip-render
$PY factory916/_engine/run.py signoff EP11 --by "Chủ kênh"
$PY factory916/_engine/run.py gate EP11 6    # Đóng gói Production (MP4, SRT, Cover, Publish Package)
python3 .agents/skills/aov-lore-continuity/scripts/continuity_check.py --validate
```
