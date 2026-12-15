# HARNESS CHUYỂN ĐỘNG HYBRID AI CINEMA & FACE-LOCK (VISUAL MOTION HARNESS)
*Đúc kết thực chiến trên Apple Silicon M5 Max (36 GB Unified Memory) với `Wan2.2-TI2V-5B-mlx-q8` cho cả `factory916` (`1080×1920`) và `factory169` (`1920×1080`).*

## 1. Định Luật Bắt Buộc Về VAE 16× & Gương Mặt Nhỏ (Small-Face Law)
- Model `Wan2.2-TI2V-5B` nén không gian theo hệ số `16×`.
  - **Cảnh cận mặt (`face >= 160px`, VD `s01`, `s11`):** Render I2V trực tiếp ở `544×960` (9:16) hoặc `1280×704` / `960×544` (16:9) cho gương mặt, chớp mắt, ánh nhìn và tóc bay **đạt chuẩn điện ảnh 10/10**.
  - **Cảnh trung / toàn thân (`face < 140px`, VD `s04`, `s06`, `s08`, `s09`):** VAE 16× nén mặt còn 3–5 pixel gây biến dạng méo mặt.
- **Giải pháp chuẩn khóa cứng trong Engine (`03_ENGINE/face_lock.py`):**
  1. **Cảnh trung/xa có 1 hoặc nhiều mặt tướng ổn định:** Chạy **`03_ENGINE/face_lock.py`** (hỗ trợ cả **Multi-Face Face-Lock** qua trường `extra_faces` cho cảnh có 2+ nhân vật như `EP08 Florentino & Astrid`, `EP09 Astrid & Thane`) bám đầu mượt theo từng frame và hòa trộn mặt 1080p từ keyframe gốc + cân màu Lab → **BẮT BUỘC mở xem bảng phóng to `face_qc_sheet.png` (`300×300 / frame`)** trước Gate 4.
  2. **Cảnh chiêu cuối toàn thân có phóng thu camera mạnh dễ gây lag khớp cổ:** Dựng **Level B 1080p gốc nguyên khối** (giữ tuyệt đối liên kết đầu–cổ–thân) + lớp hiệu ứng chiêu cuối 1080p riêng của từng tướng trong `gate4_compositor.py` *(như `MeteorShowerField`, `ExcaliburGloryField`, `FrostFireWrathField`, `FloralBladeDanceField`, `EmbertrailSweepField`, `ScatterBoltStormField`...)*, rồi **cắt máy sang cảnh đòn giáng trúng địch AI I2V** và **zoom out toàn chiến trường**.
  3. **Cấm dùng thuần Text-to-Video (T2V không ảnh gốc)** xen vào phim vì lệch tông màu và mất đồng nhất nhân vật; luôn khóa Master Character Sheet tại `02_CAST/character_sheets/` và chạy **I2V từ keyframe đã duyệt**.

## 2. Phân Cấp 4 Level Hình Ảnh (`motion_level`)
- **Level A:** `static_hold` (Outro/Disclaimer).
- **Level B:** Chuyển động camera 1080p có chủ đích (`rack_focus_drift`, `pan_right_flashback`, `slow_pull_out_firelight`, `starfall_summon_1080p`, `battlefield_epic_zoomout`, `slow_pull_out_ash`...) + lớp hạt/hiệu ứng chiêu cuối 1080p. **Cấm lặp `push_in` ≥ 3 cảnh liên tiếp.**
- **Level C:** `static_hold_light_sweep` (quét ánh đuốc, ánh thánh quang hoặc khói tím ẩn dụ).
- **Level D:** AI Video I2V cục bộ (`Wan2.2-TI2V-5B-mlx-q8`, `544×960` cho 9:16 / `960×544` hoặc `1280×704` cho 16:9, `unipc`, `24 steps`, `guide_scale=5.0`, `shift=5.0`, giữ nguyên negative prompt tiếng Trung gốc của Wan2.2). Với cảnh hành động/chiến đấu, **luôn thêm câu khóa camera** (`"Steady locked camera, strictly NO camera rotation"`) trong prompt I2V để tránh xoay mờ.

## 3. Đồ Họa, Thương Hiệu VCH, Phụ Đề & Outro Cam Kết Phóng Tác
- **Phụ đề Boxless:** Font `BeVietnamPro-ExtraBold`, viền đen 4px + bóng nhẹ, không hộp nền đen, không nhãn tên nhân vật, đặt trong Safe Zone đáy (`Y ≤ 1375` cho 9:16; `Y ≤ 985` cho 16:9).
- **Hệ thống nhận diện kênh (`gate4_compositor.py`):** Badge đỏ **`VCH`** + **`AOV - BÌNH NGUYÊN KÝ`** góc trên trái, nhãn **`[Fan-Made]`** góc trên phải, watermark mờ **`VẠN CHUYỆN`** góc dưới phải trong Safe Zone. Tuyệt đối không gắn logo Garena/Tencent/TiMi hay giải đấu gốc.
- **Thẻ Outro Card (4–5 giây cuối):** Bắt buộc in dòng cam kết chuẩn **`[AOV Fan-Made · Dựa trên & Phóng tác]`** khẳng định tác phẩm AI phi thương mại dựa trên cốt truyện gốc và có phóng tác, xâu chuỗi tình tiết từ vũ trụ Liên Quân Mobile (Arena of Valor), tôn trọng bản quyền gốc của Tencent Games, TiMi Studio Group và Garena.
