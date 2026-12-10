# HARNESS SẢN XUẤT 3 TẦNG × 6 CỔNG (EPISODE PRODUCTION HARNESS)
*Kiến trúc dùng chung `03_ENGINE/` vận hành song song `factory169/` (16:9 Cinema) và `factory916/` (9:16 Shorts).*

```
factory169/materialAndDraft/<EP>/   ── Gate 0 (preflight) · Gate 1 (keyframes) · I2V & Face-Lock · Gate 2 (Gemini TTS) · Gate 3 (Audio)
        │   episode.json · script/ · clearance/ · assets/{keyframes,i2v,i2v_facelock,audio}/ · audio/tts/
        ▼
factory169/staging/<EP>/            ── Gate 4 (Hybrid 1080p render) · Gate 5 (QA 8 điểm + Face QC + Chờ duyệt)
        │   *_staging.mp4 · qa_scene_sheet.png · face_qc_sheet.png · GATE5_QA_REPORT.md
        ▼
factory169/production/<EP>/         ── Gate 6 (Đóng gói Production) → bản sao 06_RENDERED_VIDEOS/
            *_FanMade.mp4 · *.srt · *_thumbnail_1280x720.jpg · PUBLISH_PACKAGE_<EP>.md · release_manifest_gate6.json
```

## Quy Trình Lệnh Chuẩn Cho Mọi Tập Mới
```bash
PY="tools/venv_video/bin/python"
# 1. Tạo khung thư mục tập mới
$PY factory169/_engine/run.py new EP02 --slug Veera_NuHoangBongDem --hero "Veera"

# 2. Gate 0 — Kiểm tra tuân thủ bản quyền, timeline, chống lặp motion
$PY factory169/_engine/run.py gate0 EP02

# 3. Gate 1 & AI Video I2V cục bộ + Khóa mặt 1080p cho cảnh trung/xa
$PY factory169/_engine/run.py i2v EP02
$PY factory169/_engine/run.py facelock EP02   # BẮT BUỘC xem face_qc_sheet.png!

# 4. Gate 2 (Gemini TTS) → dàn lại timeline WAV thật → Gate 3 (Hòa âm 48kHz)
$PY factory169/_engine/run.py gate EP02 2
$PY factory169/_engine/run.py gate EP02 3

# 5. Gate 4 & Gate 5 — Dừng tại Staging chờ chủ kênh xem & nghe duyệt!
$PY factory169/_engine/run.py gate EP02 4
$PY factory169/_engine/run.py gate EP02 5 --skip-render

# 6. Sau khi chủ kênh duyệt bản Staging → Ký duyệt & chạy Gate 6 đóng gói xuất bản
$PY factory169/_engine/run.py signoff EP02 --by "Chủ kênh"
$PY factory169/_engine/run.py gate EP02 6
```

> [!IMPORTANT]
> **Luật Anti-Stale Signoff:** Mọi chỉnh sửa `episode.json` hoặc render lại Staging đều tự động vô hiệu hóa `human_qa_signoff.json` cũ (so khớp SHA-256), buộc phải duyệt lại bản Staging mới trước khi Gate 6 được phép chạy.
