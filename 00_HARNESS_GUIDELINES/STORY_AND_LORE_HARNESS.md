# HARNESS CỐT TRUYỆN & BIÊN TẬP — VẠN CHUYỆN · AOV - BÌNH NGUYÊN KÝ
*Hệ sinh thái **VẠN CHUYỆN (`VCH`)** · Series **`AOV - BÌNH NGUYÊN KÝ`** (`[Fan-Made]`): Trụ 1 là Lore sử thi tướng Athanor, Trụ 2 mở rộng mô phỏng điện ảnh AI CGI những khoảnh khắc đại chiến kinh điển của các đội tuyển thi đấu (100% dựng lại bằng AI, tuyệt đối không lấy footage phát sóng gốc hay logo giải đấu có bản quyền).*

## 1. Bám sát Lore Gốc (Canon Fidelity) — Cấm Đọc Kiểu Wikipedia
- Tra cứu lore chuẩn tại `01_LORE_MAP/aov_heroes_master.json` và đối chiếu nguồn chính thức trước khi viết kịch bản.
- **95% Kịch tâm lý & Hành động / ≤ 5% Dẫn truyện:** Tuyệt đối không mở đầu kiểu *"Xin chào các bạn, hôm nay ta tìm hiểu tiểu sử..."*. Đẩy khán giả vào thẳng biến cố bước ngoặt (In-Media-Res) của tướng ngay giây `00:00`.
- **Tạo hình trưởng thành, thần thái bí hiểm & nguy hiểm:** Nhân vật phải giữ đúng đặc điểm nhận diện cốt lõi của tướng (tóc, phụ kiện, trang phục, cánh/vũ khí, bộ chiêu thức), có khí chất điện ảnh nghiêm túc — không làm kiểu chibi/nhí nhảnh rẻ tiền.
- **Đúng chất tướng trong chiến đấu:** Tướng đánh xa (Pháp sư/Xạ thủ) phải giữ khoảng cách tầm xa 8–15m, không áp sát chém tay đôi; lính thường phải có đội hình thực tế (2 cận chiến + 1 đánh xa/pháp sư tuyến sau).

## 2. Cấu Trúc 5 Hồi Cô Đọng & Bản Đồ Cài – Trả (Setup & Payoff)
- **Hook (`00:00 – 00:12`):** Xung đột bùng nổ ngay lập tức + thẻ Hook hiện trước `2.0s` (không lộ kết sớm).
- **Cài – Trả chặt chẽ:** Mọi chi tiết đầu tập (đạo cụ bị dẫm nát, lời khinh miệt của phản diện, vệt khói khả nghi) đều phải có cú trả giá ở cao trào và kết mở.
- **Đẩy cao trào bằng cắt đa góc máy (`3-Beat Climax`):** Không giữ 1 góc máy suốt chiêu cuối! Luôn cắt liên hoàn: **Triệu hồi/Tung chiêu → Cận cảnh đòn trúng địch nổ sóng xung kích → Zoom out mở toàn cảnh chiến trường**.
- **Cắt gọn hậu quả, tuyệt đối không lê thê:** Hồi 4 giải quyết hậu quả chỉ gói gọn `7–9 giây` sắc bén rồi chuyển thẳng sang **Kết mở vũ trụ (`s11`)** với câu thoại kiệm lời (≤ 12 từ) → **Cắt đen đột ngột**!

## 3. Quy Tắc Thoại & Giọng Đọc (`gemini-3.8-flash-tts`)
- Mọi câu thoại ngắn, sắc, tự nhiên theo phương ngữ miền Nam (`≤ 22 từ/câu`, mật độ ~100–130 từ/phút).
- Phân tách rõ rệt âm sắc theo `02_CAST/cast.json` (tối thiểu 3–4 giọng khác nhau về độ trầm/sáng); khóa cố định 1 model TTS (`gemini-3.8-flash-tts`), **cấm `asetrate`/`atempo`**, nghe kiểm tra từng file WAV rồi mới dàn lại timeline (`Real-TTS Retiming`).
- **Hình vào trước tiếng (`≥ 0.30s`):** Khi cắt sang cảnh mới, hình phải lên trước rồi giọng mới cất lên.

## 4. Liên Hoàn Theo Season Playlist & Dấu Vết Thứ Tự (`aov-lore-continuity`)
- **1 Tướng = 1 Short Lore gốc · 1 Season = 1 Playlist hoàn chỉnh:** Nhân vật xuất hiện ở ≥ 2 Season (`🔁` như `Veera`, `Maloch`, `Richter`, `Rourke`, `Capheny`, `Valhein`, `Bonnie`, `Lorion`, `Eland'orr`, `Ilumia`, `Aleister`, `Errol`) dùng chung **1 video duy nhất** được add vào cả các Playlist liên quan.
- **Kiểm tra trước khi viết kịch bản:** Chạy `python3 .agents/skills/aov-lore-continuity/scripts/continuity_check.py <hero_slug>` để lấy đúng vị trí Playlist, **Dấu vết hồi đáp (`Incoming Clues`)**, **Dấu vết mở đường (`Outgoing Breadcrumbs`)** và **Khóa thứ tự thời gian (`Causal Locks`)**.
- **Quy tắc Kết mở theo loại tập:**
  - *Tập đơn tuyến (1 Season):* Hồi đáp chi tiết tập đứng ngay trước và cài Hook dẫn thẳng sang tập đứng ngay sau.
  - *Tập cầu nối dùng chung (`🔁`):* **BẮT BUỘC dùng Kết mở vũ trụ trung tính** (cấm đọc số tập, tên Season, hay chỉ đích danh 1 tập kế tiếp cố định), chỉ cài chi tiết canon đa tuyến để thả vào Playlist nào cũng khớp nhịp tự nhiên.
- **Khối Continuity bắt buộc trong `SCRIPT.md`:** Ghi rõ Season(s) + vị trí, loại Kết mở, cảnh cài dấu vết Incoming/Outgoing và xác nhận không vi phạm khóa thời gian trước khi trình user duyệt.
