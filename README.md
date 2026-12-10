# VẠN CHUYỆN (`VCH`) · AOV - BÌNH NGUYÊN KÝ (`realAOV`)
> Nhà máy sản xuất phim ngắn & series dọc 9:16 (**`VCH` · `AOV - BÌNH NGUYÊN KÝ`**, thuộc hệ sinh thái **VẠN CHUYỆN**) gồm 2 trụ nội dung: **Lore tướng Liên Quân Mobile** và **Tái hiện điện ảnh các khoảnh khắc đại chiến đội tuyển Esports** (`[Fan-Made]`), vận hành bằng **Hybrid AI Video I2V cục bộ (Apple Silicon MLX Wan2.2-TI2V-5B) + 1080p Head-Tracked Face-Lock + Gemini TTS (`gemini-3.8-flash-tts`)** theo kiến trúc **3 Tầng × 6 Cổng**.

## Cấu trúc thư mục
- `00_HARNESS_GUIDELINES/` — Bộ luật kể chuyện Lore, quy trình 6 cổng, định luật VAE 16× & Face-Lock.
- `01_LORE_MAP/` — Cơ sở dữ liệu Lore tướng Athanor (`aov_heroes_master.json`, `epic_conflicts.json`, `LORE_ROADMAP.md`).
- `02_CAST/` — Bảng giọng khóa cố định (`cast.json`) và Master Character Sheets (`character_sheets/`).
- `03_ENGINE/` — Engine dùng chung cho mọi tập (Gate 0 → Gate 6, I2V MLX, Face-Lock, Audio Mastering, Hybrid Compositor).
- `factory169/` — Nhà máy phim ngang **16:9 Full HD 24fps** (`materialAndDraft/` → `staging/` → `production/`).
- `factory916/` — Nhà máy video dọc **9:16 Shorts/TikTok/Reels** (sẵn sàng mở rộng).
- `06_RENDERED_VIDEOS/` & `06_RENDERED_SHORTS/` — Kho Master MP4 đã qua duyệt Gate 6 sẵn sàng đăng tải.
- `game sound/` — Kho SFX Mixkit sạch bản quyền.
- `tools/` — Runtime MLX cục bộ (gitignored: `python311/`, `venv_video/`, `mlx-video/`, `bin/ffmpeg`, `models/Wan2.2-TI2V-5B-mlx-q8/`).

## Lệnh vận hành nhanh
```bash
PY="tools/venv_video/bin/python"
$PY factory169/_engine/run.py new EP02 --slug Veera_NuHoangBongDem --hero "Veera"
$PY factory169/_engine/run.py gate0 EP01 --require-i2v
$PY factory169/_engine/run.py i2v EP01
$PY factory169/_engine/run.py facelock EP01
$PY factory169/_engine/run.py gate EP01 2    # Gemini TTS (gemini-3.8-flash-tts)
$PY factory169/_engine/run.py gate EP01 3    # Hòa âm 48kHz stereo sạch bản quyền
$PY factory169/_engine/run.py gate EP01 4    # Dựng Hybrid 1080p Staging MP4
$PY factory169/_engine/run.py gate EP01 5 --skip-render
$PY factory169/_engine/run.py signoff EP01 --by "Chủ kênh"
$PY factory169/_engine/run.py gate EP01 6    # Đóng gói Production (MP4, SRT, Thumbnail, Publish Package)
```
