# HARNESS CHUYỂN ĐỘNG HYBRID AI CINEMA & FACE-LOCK (VISUAL MOTION HARNESS)
*Đúc kết thực chiến trên Apple Silicon M5 Max (36 GB Unified Memory) với `Wan2.2-TI2V-5B-mlx-q8`.*

## 1. Định Luật Bắt Buộc Về VAE 16× & Gương Mặt Nhỏ (Small-Face Law)
- Model `Wan2.2-TI2V-5B` nén không gian theo hệ số `16×`.
  - **Cảnh cận mặt (`face >= 160px`, VD `s01`, `s11`):** Render I2V trực tiếp ở `1280×704` hoặc `960×544` cho gương mặt, chớp mắt, ánh nhìn và tóc bay **đạt chuẩn điện ảnh 10/10**.
  - **Cảnh trung / toàn thân (`face < 140px`, VD `s04`, `s06`, `s08`, `s09`):** VAE 16× nén mặt còn 3–5 pixel gây biến dạng méo mặt ("như ác quỷ").
- **Giải pháp chuẩn khóa cứng trong Engine:**
  1. Cảnh hành động trung/xa có mặt tướng di chuyển ổn định (`s04, s06, s08`): Chạy **`03_ENGINE/face_lock.py`** bám đầu mượt theo từng frame và hòa trộn mặt 1080p từ keyframe gốc + cân màu Lab → **BẮT BUỘC mở xem bảng phóng to `face_qc_sheet.png` (300×300 / frame)** trước Gate 4.
  2. Cảnh chiêu cuối toàn thân có phóng thu camera mạnh dễ gây lag khớp cổ (như `s09a`): Dựng **Level B 1080p gốc nguyên khối** (giữ tuyệt đối liên kết đầu–cổ–thân) + hiệu ứng phép thuật sống động (`MeteorShowerField`, cực quang, hạt ánh sáng), rồi **cắt máy sang cảnh đòn giáng trúng địch AI I2V (`s09b`)** và **zoom out toàn chiến trường (`s09c`)**.
  3. **Cấm dùng thuần Text-to-Video (T2V không ảnh gốc)** xen vào phim vì lệch tông màu neon so với bộ keyframe CGI; luôn dùng **I2V từ keyframe đã duyệt**.

## 2. Phân Cấp 4 Level Hình Ảnh (`motion_level`)
- **Level A:** `static_hold` (Outro/Disclaimer).
- **Level B:** Chuyển động camera 1080p có chủ đích (`rack_focus_drift`, `pan_right_flashback`, `slow_pull_out_firelight`, `starfall_summon_1080p`, `battlefield_epic_zoomout`, `slow_pull_out_ash`) + lớp hạt (`ember`, `firefly`, `ash`, `MeteorShowerField`). **Cấm lặp `push_in` ≥ 3 cảnh liên tiếp.**
- **Level C:** `static_hold_light_sweep` (quét ánh đuốc + khói tím ẩn dụ).
- **Level D:** AI Video I2V cục bộ (`Wan2.2-TI2V-5B-mlx-q8`, `unipc`, `24 steps`, `guide_scale=5.0`, `shift=5.0`, giữ nguyên negative prompt tiếng Trung gốc của Wan2.2). Với cảnh đánh nhau, **luôn thêm câu khóa camera** (`"Steady locked camera, strictly NO camera rotation"`) trong prompt I2V để tránh xoay mờ.

## 3. Đồ Họa & Phụ Đề Điện Ảnh
- Phụ đề **Boxless** (font `BeVietnamPro-ExtraBold`, viền đen 4px + bóng nhẹ, không hộp nền đen, không nhãn tên nhân vật), đặt trong Safe Zone đáy (`Y ≤ 985` cho 16:9; `Y ≤ 1375` cho 9:16).
- Luôn gắn watermark `[AOV Fan-Made]` góc dưới phải và thẻ Outro + Disclaimer phi thương mại 4–5 giây cuối.
