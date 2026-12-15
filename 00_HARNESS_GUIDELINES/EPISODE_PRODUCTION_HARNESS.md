# HARNESS SẢN XUẤT 3 TẦNG × 6 CỔNG (EPISODE PRODUCTION HARNESS)
*Kiến trúc dùng chung `03_ENGINE/` vận hành song song `factory916/` (9:16 Vertical Shorts — nhà máy chính hiện hành) và `factory169/` (16:9 Cinema) nhằm trình diễn trọn vẹn **124 / 124 tướng gốc AOV** qua **18 Season Playlist** với cam kết **`[AOV Fan-Made · Dựa trên & Phóng tác]`**.*

```text
Bước 0: Pre-Script Continuity & Signoff ── continuity_check.py <hero> → SCRIPT.md → Chủ kênh duyệt kịch bản
        │
        ▼
factory916/materialAndDraft/<EP>/   ── Gate 0 (preflight + copyright guard) · Gate 1 (keyframes) · I2V & Face-Lock · Gate 2 (Gemini TTS) · Gate 3 (Audio)
        │   episode.json · script/ · clearance/ · assets/{keyframes,i2v,i2v_facelock,audio}/ · audio/tts/
        ▼
factory916/staging/<EP>/            ── Gate 4 (Hybrid 1080p render + Outro [Dựa trên & Phóng tác]) · Gate 5 (QA 8 điểm + Face QC + Chờ duyệt)
        │   *_staging.mp4 · qa_scene_sheet.png · face_qc_sheet.png · qa_outro.png · GATE5_QA_REPORT.md
        ▼
factory916/production/<EP>/         ── Gate 6 (Đóng gói Production) → bản sao 06_RENDERED_SHORTS/ (hoặc 06_RENDERED_VIDEOS/)
        │   *_FanMade.mp4 · *.srt · *_cover_1080x1920.jpg · PUBLISH_PACKAGE_<EP>.md · release_manifest_gate6.json
        ▼
Bước 7: Post-Gate 6 Universe Sync   ── Cập nhật season_playlists.json + LORE_ROADMAP.md → continuity_check.py --validate (PASS 100%)
```

## Quy Trình Lệnh Chuẩn Cho Mọi Tập Mới (Mặc định `factory916` 9:16)
```bash
PY="tools/venv_video/bin/python"

# 0. Kiểm tra Continuity, vị trí Season Playlist & Khóa Nhân–Quả trước khi viết SCRIPT.md
python3 .agents/skills/aov-lore-continuity/scripts/continuity_check.py <hero_slug>
# -> Soạn SCRIPT.md đầy đủ Bản Đồ Liên Hoàn + Setup-Payoff -> DỪNG CHỜ CHỦ KÊNH DUYỆT KỊCH BẢN!

# 1. Tạo khung thư mục tập mới (thay factory916 bằng factory169 nếu làm bản 16:9)
$PY factory916/_engine/run.py new EP11 --slug Edras_ThanhQuangDaoSu_916 --hero "Edras"

# 2. Gate 0 — Kiểm tra bản quyền, chống mạo danh, cấm 5 Collab ngoài, timeline & chống lặp motion
$PY factory916/_engine/run.py gate0 EP11
python3 .agents/skills/aov-copyright-guard/scripts/verify_compliance.py factory916/materialAndDraft/EP11/episode.json

# 3. Gate 1 (Master Character Sheet + Keyframes) & AI Video I2V cục bộ + Khóa mặt 1080p
$PY factory916/_engine/run.py i2v EP11
$PY factory916/_engine/run.py facelock EP11   # BẮT BUỘC mở xem face_qc_sheet.png (300x300/frame)!

# 4. Gate 2 (Gemini TTS) -> kiểm tra WAV & dàn lại timeline thật -> Gate 3 (Hòa âm 48kHz sạch bản quyền)
$PY factory916/_engine/run.py gate EP11 2
$PY factory916/_engine/run.py gate EP11 3

# 5. Gate 4 & Gate 5 — DỪNG TẠI STAGING chờ chủ kênh xem & nghe duyệt!
$PY factory916/_engine/run.py gate EP11 4
$PY factory916/_engine/run.py gate EP11 5 --skip-render

# 6. Sau khi chủ kênh duyệt bản Staging -> Ký duyệt & chạy Gate 6 đóng gói xuất bản
$PY factory916/_engine/run.py signoff EP11 --by "Chủ kênh"
$PY factory916/_engine/run.py gate EP11 6

# 7. Đồng bộ bản đồ vũ trụ (season_playlists.json + LORE_ROADMAP.md) & kiểm định 100%
python3 .agents/skills/aov-lore-continuity/scripts/continuity_check.py --validate
```

> [!IMPORTANT]
> **Luật Anti-Stale Signoff:** Mọi chỉnh sửa `episode.json` hoặc render lại Staging đều tự động vô hiệu hóa `human_qa_signoff.json` cũ (so khớp SHA-256), buộc phải duyệt lại bản Staging mới trước khi Gate 6 được phép chạy.

> [!NOTE]
> **Đóng gói hoàn tất Season:** Khi một Season Playlist đạt `100%` Gate 6 (như `S1` trong `season/sesson1/`), tạo thư mục `season/season<ID>/` gồm `SEASON<ID>_SUMMARY.md`, `playlist_manifest.json` và `UPLOAD_PLAYLIST_GUIDE.md` kèm mẫu cam kết `[AOV FAN-MADE · DỰA TRÊN & PHÓNG TÁC]`. Tập cầu nối `🔁` chỉ upload 1 lần duy nhất rồi add chung vào các Playlist liên quan.
