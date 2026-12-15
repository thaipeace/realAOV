# HARNESS CỐT TRUYỆN & BIÊN TẬP — VẠN CHUYỆN · AOV - BÌNH NGUYÊN KÝ
*Hệ sinh thái **VẠN CHUYỆN (`VCH`)** · Series **`AOV - BÌNH NGUYÊN KÝ`** (`[Fan-Made · Dựa trên & Phóng tác]`): Trụ 1 là Lore sử thi trình diễn trọn vẹn **124 / 124 tướng gốc Athanor** xuyên suốt **18 Season Playlist liền mạch**; Trụ 2 mở rộng mô phỏng điện ảnh AI CGI những khoảnh khắc đại chiến kinh điển của các đội tuyển thi đấu (100% dựng lại bằng AI, tuyệt đối không lấy footage phát sóng gốc hay logo giải đấu có bản quyền).*

## 1. Triết Lý Biên Tập: Trình Diễn Trọn `124/124` Tướng & Cam Kết Dựa Trên – Phóng Tác
- **Mục tiêu #1 — Trình diễn trọn vẹn từng vị tướng (`124 / 124`):** Mỗi vị tướng gốc của đại lục Athanor đều có **1 tập Short AI Cinema showcase riêng** để tỏa sáng bản sắc, tạo hình và bộ chiêu thức đặc trưng *(chỉ loại trừ 5 nhân vật Collab bản quyền ngoài là `Superman`, `The Flash`, `Wonder Woman`, `Charlotte`, `Wiro` và gộp `flowborn-2` vào `flowborn`)*.
- **Mục tiêu #2 — Xâu chuỗi kịch bản liền mạch (`18 Season Playlist`):** Gán ghép, kết nối 124 vị tướng theo dòng thời gian thành 18 Season chính danh (`S1` → `S9`) không còn tướng dư/ẩn.
- **Minh bạch `[Fan-Made · Dựa trên & Phóng tác]`:**
  - Luôn bám nền tảng tiểu sử gốc tại `01_LORE_MAP/aov_heroes_master.json`. Với nhóm **46 tướng có `lore` trống** hoặc **3 tướng dữ liệu lỗi** (`chaugnar`, `kilgroth`, `annette`), tổng hợp từ `profile` + cross-lore các tướng liên quan + đối chiếu canon chính thức.
  - **Chủ động phóng tác tình tiết, nhịp cắt cảnh, thoại điện ảnh và cầu nối kịch bản** để các tập gắn kết chặt chẽ nhưng không phá vỡ cốt lõi nhân vật.
  - Mọi video, Outro Card và Mô tả xuất bản BẮT BUỘC hiển thị rõ cam kết **`[AOV Fan-Made · Dựa trên & Phóng tác]`** để người xem hiểu đúng tinh thần tác phẩm.
- **95% Kịch tâm lý & Hành động / ≤ 5% Dẫn truyện (Cấm đọc kiểu Wikipedia):** Tuyệt đối không mở đầu kiểu *"Xin chào các bạn, hôm nay ta tìm hiểu tiểu sử..."*. Đẩy khán giả vào thẳng biến cố bước ngoặt (In-Media-Res) của tướng ngay giây `00:00`.
- **Tạo hình trưởng thành, thần thái điện ảnh:** Giữ đúng đặc điểm nhận diện cốt lõi của tướng (tóc, phụ kiện, trang phục, cánh/vũ khí, bộ chiêu thức), có khí chất nghiêm túc — không làm kiểu chibi/nhí nhảnh rẻ tiền.
- **Đúng chất tướng trong chiến đấu:** Tướng đánh xa (Pháp sư/Xạ thủ) phải giữ khoảng cách tầm xa 8–15m, không áp sát chém tay đôi; lính thường phải có đội hình thực tế (2 cận chiến + 1 đánh xa/pháp sư tuyến sau).

## 2. Cấu Trúc 5 Hồi Cô Đọng & Bản Đồ Cài – Trả (Setup & Payoff)
- **Hook (`00:00 – 00:12`):** Xung đột bùng nổ ngay lập tức + thẻ Hook hiện trước `1.5s` (9:16) / `2.0s` (16:9), không lộ kết sớm.
- **Cài – Trả chặt chẽ:** Mọi chi tiết đầu tập (đạo cụ bị dẫm nát, lời khinh miệt của phản diện, vệt khói khả nghi) đều phải có cú trả giá ở cao trào và kết mở.
- **Đẩy cao trào bằng cắt đa góc máy (`3-Beat Climax`):** Không giữ 1 góc máy suốt chiêu cuối! Luôn cắt liên hoàn: **Triệu hồi/Tung chiêu → Cận cảnh đòn trúng địch nổ sóng xung kích → Zoom out mở toàn cảnh chiến trường**.
- **Cắt gọn hậu quả, tuyệt đối không lê thê:** Hồi 4 giải quyết hậu quả chỉ gói gọn `7–9 giây` sắc bén rồi chuyển thẳng sang **Kết mở vũ trụ (`s11`)** với câu thoại kiệm lời (`≤ 12 từ`) → **Cắt đen đột ngột**!

## 3. Quy Tắc Thoại & Giọng Đọc (`gemini-3.8-flash-tts`)
- Mọi câu thoại ngắn, sắc, tự nhiên theo phương ngữ miền Nam (`≤ 18–22 từ/câu`, mật độ ~100–130 từ/phút).
- Phân tách rõ rệt âm sắc theo `02_CAST/cast.json` (tối thiểu 3–4 giọng khác nhau về độ trầm/sáng); khóa cố định 1 model TTS (`gemini-3.8-flash-tts`), **cấm `asetrate`/`atempo`**, nghe kiểm tra từng file WAV rồi mới dàn lại timeline (`Real-TTS Retiming`).
- **Hình vào trước tiếng (`≥ 0.25s` với 9:16; `≥ 0.30s` với 16:9):** Khi cắt sang cảnh mới, hình phải lên trước rồi giọng mới cất lên.

## 4. Liên Hoàn 18 Season Playlist (`124/124` Tướng Gốc) & Dấu Vết Thứ Tự (`aov-lore-continuity`)
- **1 Tướng = 1 Short Showcase gốc · 18 Season Playlist chính danh (`S1` → `S9`):** Nhân vật xuất hiện ở ≥ 2 Season (`🔁` — `18` tập cầu nối dùng chung: `Veera`, `Maloch`, `Edras`, `Tamyn`, `Marja`, `Ilumia`, `Aleister`, `Mganga`, `Eland'orr`, `Errol`, `Richter`, `Lorion`, `Rourke`, `Capheny`, `Valhein`, `Violet`, `Bonnie`, `Ryoma`) chỉ sản xuất **1 video duy nhất** rồi add chung vào mọi Playlist liên quan (tiết kiệm 22 lần quay).
- **Kiểm tra bắt buộc trước khi viết kịch bản:** Chạy `python3 .agents/skills/aov-lore-continuity/scripts/continuity_check.py <hero_slug>` để lấy đúng vị trí Playlist, **Dấu vết hồi đáp (`Incoming Clues`)**, **Dấu vết mở đường (`Outgoing Breadcrumbs`)** và **Khóa thứ tự thời gian (`52 Causal Locks`)**.
- **Quy tắc Kết mở theo loại tập:**
  - *Tập đơn tuyến (1 Season):* Hồi đáp chi tiết tập đứng ngay trước và cài Hook dẫn thẳng sang tập đứng ngay sau.
  - *Tập cầu nối dùng chung (`🔁`):* **BẮT BUỘC dùng Kết mở vũ trụ trung tính** (cấm đọc số tập, tên Season, hay chỉ đích danh 1 tập kế tiếp cố định), chỉ cài chi tiết canon đa tuyến để thả vào Playlist nào cũng khớp nhịp tự nhiên.
- **Checklist Bắt Buộc Trong `SCRIPT.md` Trước Khi Xin Duyệt:**
  1. Khối **Bản Đồ Liên Hoàn Season Playlist** (Season(s) + vị trí, loại Kết mở, cảnh cài Incoming/Outgoing, xác nhận không vi phạm `causal_locks`).
  2. Nguồn nền tảng canon + ghi chú ngắn phần **phóng tác điện ảnh** (nhất là với nhóm 46 tướng lore trống).
  3. Xác nhận tướng nằm trong danh sách `124` tướng gốc AOV (không thuộc 5 Collab cấm).
  4. Xác nhận không chứa từ khóa mạo danh (`official`, `chính thức`...) trong tiêu đề/thoại.
