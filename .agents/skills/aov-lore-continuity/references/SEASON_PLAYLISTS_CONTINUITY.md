# Cẩm Nang Tính Liên Hoàn 18 Season Playlist & Dấu Vết Thứ Tự (`SEASON_PLAYLISTS_CONTINUITY.md`)

Tài liệu tham chiếu chi tiết cho skill `aov-lore-continuity` (Schema v2.0 — phủ trọn **124 / 124 tướng gốc AOV**). Nguồn dữ liệu cấu trúc nằm tại [`resources/season_playlists.json`](../resources/season_playlists.json) và được tra cứu tự động bằng [`scripts/continuity_check.py`](../scripts/continuity_check.py).

---

## 1. Kiến Trúc Cốt Lõi & Cam Kết Dựa Trên – Phóng Tác

- **Mục tiêu #1 — Trình diễn trọn vẹn `124/124` tướng gốc AOV:** Mỗi vị tướng gốc đại lục Athanor có **1 tập Short AI Cinema showcase duy nhất** (không bỏ sót bất kỳ tướng gốc nào; chỉ loại trừ 5 tướng Collab bản quyền ngoài là `Superman`, `The Flash`, `Wonder Woman`, `Charlotte`, `Wiro` và gộp bản ghi trùng `flowborn-2` vào `flowborn`).
- **Mục tiêu #2 — Xâu chuỗi liền mạch thành 18 Season Playlist chính danh (`S1` → `S9`):** Toàn bộ 124 tướng đều có vị trí rõ ràng trong mạch truyện xuyên suốt đại lục — không còn nhóm "tướng dư / ngoại truyện ẩn".
- **Cam kết Dựa Trên & Phóng Tác:** Các tập phim **dựa trên nền tảng tiểu sử gốc của Liên Quân Mobile (Arena of Valor)** nhưng **chủ động phóng tác tình tiết, thoại điện ảnh và cầu nối kịch bản** để kết nối 124 vị tướng thành trải nghiệm xem liền lạc. Mọi video, Outro Card và Mô tả đăng tải BẮT BUỘC công khai rõ tinh thần **`[Fan-Made · Dựa trên & Phóng tác]`**.
- **Tập Cầu Nối Dùng Chung (`🔁 Shared Bridge Hero` — 18 tướng):** Khi 2+ Season chia sẻ cùng một nhân vật, **chính video gốc đó sẽ được thêm vào tất cả các Season Playlist liên quan** — tiết kiệm 22 lần quay trùng.

---

## 2. Bộ Quy Tắc Cài "Dấu Vết Thứ Tự" Trong Kịch Bản (Breadcrumb Rules)

### 2.1. Đối với Tập Đơn Tuyến *(chỉ nằm trong 1 Season Playlist chính)*
1. **Dấu vết hồi đáp (`Incoming Clues`) ở Hook / Hồi 1:** Nhắc tinh tế (qua đạo cụ, địa danh, 1 câu thoại ≤ 12 từ hoặc khung hình lướt qua) tới hệ quả trực tiếp từ tập đứng trước trong Playlist — **không giải thích kiểu Wikipedia**.
2. **Dấu vết dự báo (`Outgoing Breadcrumbs`) ở Hồi 4 / Kết mở (`s09/s11`):** Thả đúng 1 tín hiệu thị giác hoặc câu thoại sắc lạnh mở thẳng sang tập đứng ngay sau trong Playlist.

### 2.2. Đối với Tập Cầu Nối Dùng Chung (`🔁` — nằm trong ≥ 2 Season Playlist)
Đây là quy tắc **BẮT BUỘC** để video không bị "lệch nhịp" khi xem ở Playlist khác:
1. **CẤM tuyệt đối:**
   - Không đọc tên hoặc hiển thị chữ *"Tập tiếp theo: [Tên 1 tướng cố định]"* hay *"Season X — Tập Y"* ở thoại/subtitle/outro.
   - Không tự khẳng định một sự kiện xảy ra **SAU** vị trí sớm nhất của nhân vật này trong bất kỳ Playlist nào!
2. **BẮT BUỘC làm:**
   - **Khóa trục tâm điểm vào chính biến cố canon của tướng đó.**
   - **Cài dấu vết đa tuyến tinh tế (`Multi-Arc Motifs`):** Mỗi chi tiết nhỏ đều có thật trong canon của nhân vật, và khán giả ở từng Playlist sẽ tự nhận ra ý nghĩa riêng:
     - `Edras (11596)` *(S2A, S7A, S9)*: Tàn hồn ánh sáng–hắc ám lặng lẽ dõi theo Athanor (mở S2A, trao thần lực cho Bright ở S7A, trở lại đối đầu Evita ở S9).
     - `Veera` *(S2A, S2B, S3A, S6A; cameo S1)*: Khói tím bướm đêm + nụ cười mỉm lạnh lẽo nhìn bản đồ Athanor.
     - `Maloch` *(S2A, S3A, S8B; cameo S1)*: Tiếng gầm Ma Vương giương đôi cánh kiêu hãnh dẫn quân trồi lên từ Vực Thẳm.
     - `Marja` *(S2A, S2D)*: Bình thản nuôi trùng bóng tối bằng máu mình trong Ngục U Ảnh chờ ngày phán xét.
     - `Ilumia` *(S2A, S7A)*: Ngai vàng Điện Cloud lạnh lẽo nhìn xuống bàn cờ Athanor.
     - `Aleister` *(S2B, S7B)*: Nụ cười mưu sĩ thách thức trí tuệ cả Athanor.
     - `Mganga` *(S2D, S3B)*: Tiếng cười vu độc rải bóng tối khắp đại lục.
     - `Eland'orr` *(S3A, S4A)* · `Richter` *(S4A, S6B)* · `Errol` *(S4A, S8B)* · `Lorion` *(S4B, S6A)* · `Rourke` *(S1, S5)* · `Capheny` *(S5, S6A)* · `Valhein` *(S6A, S8A)* · `Violet` *(S6A, S9)* · `Bonnie` *(S6A, S8A)* · `Ryoma` *(S8B, S8C)* · `Tamyn` *(S2A, S9)*.
   - **Kết mở Vũ trụ Trung tính (`Neutral Universe Cliffhanger`):** Chỉ dùng 1 câu thoại ngắn (≤ 12 từ) mang tuyên ngôn bản chất nhân vật → Cắt đen đột ngột!

---

## 3. Bảng 18 Season Playlist Phủ Trọn `124 / 124` Tướng Gốc AOV

| Ưu tiên | Mã | Tên Season Playlist | Thứ tự tập chuẩn *(✅ đã làm · 🔁 add chung · 🆕 làm mới)* | Mới / Tổng |
| :-: | :-: | :--- | :--- | :-: |
| **#1** | `S1` | **Vương Quốc Norman: Thanh Gươm & Hoa Hồng Thép** | `Arthur`✅ → `Thane`✅ → `Nakroth`✅ → `Arduin`✅ → `Florentino`✅ → `Astrid`✅ → `Rourke`✅ | 0 / 7 *(100% ✅)* |
| **#2** | `S2A` | **Khởi Nguyên Thần Ma: Edras, Volkath & Bốn Bóng Hồng Đọa Lạc** | `Edras`🆕 → `Tamyn`🆕 → `Volkath`🆕 → `Marja`🆕 → `Kahlii`🆕 → `Ilumia`🆕 → `Veera`🆕 → `Maloch`🆕 | 8 / 8 |
| **#3** | `S2B` | **Thánh Chiến Tháp Quang Minh: Lôi Thần, Thiên Sứ & Thánh Hỏa** | `Veera`🔁 → `Aleister`🆕 → `Tulen`🆕 → `Yorn`🆕 → `Alice`🆕 → `Lauriel`🆕 → `Xeniel`🆕 → `Jinna`🆕 → `Ignis`🆕 | 8 / 9 |
| **#4** | `S2C` | **Quân Đoàn Vực Thẳm: Phẫn Nộ Phương Bắc & Điệp Viên Norman** | `Gildur`🆕 → `Taara`🆕 → `Ormarr`🆕 → `Preyta`🆕 → `Natalya`🆕 → `Omen`🆕 → `Zephys`🆕 → `Enzo`🆕 → `Raz`🆕 | 9 / 9 |
| **#5** | `S2D` | **Hậu Trường Vực Hỗn Mang: Trùng Độc, Vu Thuật & Ác Quỷ** | `Marja`🔁 → `Kriknak`🆕 → `Mganga`🆕 → `Mina`🆕 → `Zip`🆕 → `Grakk`🆕 | 5 / 6 |
| **#6** | `S3A` | **Rừng Nguyên Sinh Afata: Giấc Ngủ Ngàn Năm & Tổ Thụ Bình Minh** | `Maloch`🔁 → `Tel'Annas`🆕 → `Zill`🆕 → `Lumburr`🆕 → `Eland'orr`🆕 → `Krixi`✅ → `Y'bneth`🆕 → `Baldum`🆕 → `Krizzix`🆕 → `Veera`🔁 → `Helen`✅ | 7 / 11 |
| **#7** | `S3B` | **Hoang Dã & Biển Sâu Afata: Linh Thú, Tinh Linh & Hải Quái** | `Mganga`🔁 → `Lindis`🆕 → `Arum`🆕 → `Aya`🆕 → `Erin`🆕 → `Dyadia`🆕 → `TeeMee`🆕 → `Zuka`🆕 → `Kil'Groth`🆕 → `Cresht`🆕 → `Chaugnar`🆕 → `Slimz`🆕 | 11 / 12 |
| **#8** | `S4A` | **Trường Thành Norman: Phù Thủy Carano & Thợ Săn Quỷ Đời Đầu** | `D'Arcy`🆕 → `Sephera`🆕 → `Keera`🆕 → `Annette`🆕 → `Errol`🆕 → `Richter`🆕 → `Eland'orr`🔁 | 6 / 7 |
| **#9** | `S4B` | **Đêm Carano Bốc Cháy: Hắc Dạ Trỗi Dậy & Thiên Mệnh** | `Lorion`🆕 → `Iggy`🆕 → `Dirak`🆕 → `Paine`🆕 → `Liliana`🆕 → `Heino`🆕 → `Ata`🆕 | 7 / 7 |
| **#10** | `S5` | **Thành Phố Cơ Khí Mildar: Xưởng Rèn Moren & Những Kẻ Ở Lại** | `Omega`🆕 → `Skud`🆕 → `Moren`🆕 → `Elsu`🆕 → `Rourke`✅🔁 → `Fennik`🆕 → `Celica`🆕 → `Wisp`🆕 → `Max`🆕 → `Roxie`🆕 → `Biron`🆕 → `Capheny`🆕 | 11 / 12 |
| **#11** | `S6A` | **Hội Ám Hoàng: Mạng Lưới Kazell & Bóng Ma Gia Tộc Videl** | `Valhein`✅ → `Violet`🆕 → `Quillen`🆕 → `Amily`🆕 → `Veera`🔁 → `Lorion`🔁 → `Veres`🆕 → `Thorne`🆕 → `Allain`🆕 → `Butterfly`🆕 → `Capheny`🔁 → `Bonnie`🆕 → `Goverra`🆕 → `Ishar`🆕 | 10 / 14 |
| **#12** | `S6B` | **Đêm Thảm Sát Trang Viên Kazell** | `Stuart`🆕 → `Kaine`🆕 → `Richter`🔁 → `Sinestrea`🆕 → `Dextra`🆕 | 4 / 5 |
| **#13** | `S7A` | **Tiểu Đội Ánh Sáng & Bí Mật Thánh Sơn** | `Edras`🔁 → `Ilumia`🔁 → `Bright`🆕 → `Laville`🆕 → `Rouie`🆕 → `Zata`🆕 → `Teeri`🆕 | 5 / 7 |
| **#14** | `S7B` | **Cơn Bão Cát Đế Quốc Helios: Phục Quốc & Thần Địa** | `Aleister`🔁 → `Azzen'Ka`🆕 → `Murad`🆕 → `Yena`🆕 → `Bijan`🆕 | 4 / 5 |
| **#15** | `S8A` | **Dị Tượng Biển Sâu: Bờ Biển Norman & Thành Bang Losane** | `Valhein`✅🔁 → `Bonnie`🔁 → `Dolia`🆕 → `Billow`🆕 | 2 / 4 |
| **#16** | `S8B` | **Đảo Sương Mù: Long Ấn, Phản Đồ & Kiếm Khách Lữ Hành** | `Maloch`🔁 → `Tachi`🆕 → `Airi`🆕 → `Hayate`🆕 → `Aoi`🆕 → `Errol`🔁 → `Ryoma`🆕 | 5 / 7 |
| **#17** | `S8C` | **Vương Quốc Rồng: Kiếm Họa, Ngai Vàng & Võ Lâm Thần Thoại** | `Ryoma`🔁 → `Yan`🆕 → `Yue`🆕 → `Bolt Baron`🆕 → `Ming`🆕 → `Qi`🆕 → `Lữ Bố`🆕 → `Điêu Thuyền`🆕 → `Triệu Vân`🆕 → `Ngộ Không`🆕 → `Toro`🆕 | 10 / 11 |
| **#18** | `S9` | **Khe Nứt Truy Nguyên & Hậu Duệ Khởi Nguyên (Đại Kết Cục)** | `Edras`🔁 → `Tamyn`🔁 → `Violet`🔁 → `Evita`🆕 → `Flowborn`🆕 | 2 / 5 |

- **Tổng hợp:** **18 Season chính danh** · **146 slot phát** · **124 tập video độc lập (`10` đã xong, `114` tập mới)** · **18 tập cầu nối `🔁`** (tiết kiệm 22 lần quay trùng).
- **6 mục loại trừ rõ ràng:** 5 tướng Collab bản quyền ngoài (`Superman`, `The Flash`, `Wonder Woman`, `Charlotte`, `Wiro`) + 1 bản ghi trùng (`flowborn-2` gộp vào `flowborn`).

---

## 4. Các Khóa Thứ Tự Thời Gian Tuyệt Đối (`52` Khóa Nhân – Quả)

1. **`Arthur` → `Thane` → `Arduin` / `Florentino` → `Astrid` → `Rourke`** (`S1` — đã hoàn tất 100%).
2. **`Edras` → `Volkath` → `Marja` → `Ilumia`** (`S2A`): Edras là đạo sư đời đầu, bị Volkath đánh ngã; Marja giúp Volkath *trước* chiến tranh rồi bị Ilumia trả thù tình khi lên ngôi.
3. **`Veera` → `Aleister`** (`S2B`): Chính sự mê hoặc của Veera kéo Aleister rời Tháp Quang Minh.
4. **`Gildur` → `Taara`**, **`Marja` → `Kriknak`**, **`Mganga` → `Lindis`** (`S2C`/`S2D`/`S3B`).
5. **`Tel'Annas` → `Eland'orr` & `Krixi`**, **`Veera` → `Helen`** (`S3A`).
6. **`D'Arcy` → `Sephera` → `Keera`** & **`D'Arcy` → `Errol` → `Richter`** (`S4A`).
7. **`Lorion` → `Iggy` → `Dirak` → `Paine`** (`S4B`).
8. **`Omega` → `Skud` → `Moren` → `Elsu` / `Max`** & **`Rourke` → `Celica` → `Wisp`** (`S5`).
9. **`Quillen` → `Amily` → `Veres` → `Allain`** & **`Capheny` → `Bonnie` → `Goverra` / `Billow`** (`S6A`/`S8A`).
10. **`Stuart` → `Kaine` → `Sinestrea` → `Dextra`** (`S6B`).
11. **`Edras` → `Bright`** (`S7A`) & **`Azzen'Ka` → `Murad`** (`S7B`).
12. **`Maloch` → `Airi` → `Hayate` / `Aoi`** (`S8B`) & **`Yue` → `Bolt Baron`**, **`Qi` → `Lữ Bố`**, **`Ngộ Không` → `Toro`** (`S8C`).
13. **`Violet` → `Evita` → `Flowborn`** (`S9`).
14. **Cảnh báo nhầm tên canon:** Mẹ của `Aoi` (quý tộc Okka tên Yena trong lore `aoi`) là nhân vật **khác** với `Yena` của Đế quốc Helios — tuyệt đối không trộn hai nhân vật này!

---

## 5. Cảnh Báo Chất Lượng Dữ Liệu `aov_heroes_master.json`

- **Lỗi crawl dữ liệu:**
  - `chaugnar`: Mục `lore` dính bài hướng dẫn lên đồ (build guide) → bắt buộc tra nguồn canon gốc.
  - `kilgroth`: Nửa sau mục `lore` dính gameplay tip tiếng Anh → chỉ dùng phần truyện đầu (Biển Máu, Taara đóng băng, Cresht cứu).
  - `annette`: Mục `lore` rất ngắn và lẫn tiếng Indonesia → kết hợp `profile` + tra thêm nguồn canon gốc.
- **Nhóm 46 tướng có `lore` trống trong JSON (chỉ có `profile`):** Khi viết tập chính cho bất kỳ tướng nào trong nhóm này (vd: `Edras`, `Tamyn`, `Volkath`, `Veera`, `Tulen`, `Yorn`, `Lauriel`, `Xeniel`, `Taara`, `Zuka`, `Moren`, `Violet`, `Murad`, `Azzen'Ka`, `Hayate`, `Evita`, `Flowborn`...), bắt buộc tổng hợp từ `profile` + cross-lore các tướng liên quan + đối chiếu canon chính thức, sau đó **phóng tác tình tiết điện ảnh** nhất quán với cam kết `[Fan-Made · Dựa trên & Phóng tác]`.
