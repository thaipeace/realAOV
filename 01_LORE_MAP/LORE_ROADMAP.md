# LỘ TRÌNH SERIES LORE AOV AI CINEMA — MÔ HÌNH SEASON PLAYLIST (`01_LORE_MAP/LORE_ROADMAP.md`)

Kiến trúc vũ trụ **`VẠN CHUYỆN · AOV - BÌNH NGUYÊN KÝ`**:
- **1 Tướng = 1 Short Lore chuẩn duy nhất** (bám 100% canon trong `01_LORE_MAP/aov_heroes_master.json`, chỉ phóng tác tình tiết).
- **1 Season = 1 Playlist hoàn chỉnh.** Các tập cầu nối (`🔁`) xuất hiện trong ≥ 2 Season Playlist dùng chung 1 video duy nhất và bắt buộc dùng **Kết mở vũ trụ trung tính** theo skill [aov-lore-continuity](file:///Users/thainguyendev/projects/realAOV/.agents/skills/aov-lore-continuity/SKILL.md).
- Tra cứu dấu vết thứ tự từng tướng trước khi viết kịch bản:
  `python3 .agents/skills/aov-lore-continuity/scripts/continuity_check.py <hero_slug>`

---

## Các Tập Đã Sản Xuất (Mốc Cố Định Vũ Trụ)

| Tập | Tướng chính | Season Playlist chứa tập này | Trạng thái |
| :-: | :--- | :--- | :--- |
| **EP01** | **Krixi** *(Tinh Linh Thiên Nhiên)* | `S3` `[4/8]` | ✅ **Gate 6 Production hoàn tất** *(16:9 & 9:16)* |
| **EP02** | **Nakroth** *(Lưỡi Đao Phán Xét)* | `S1` `[3/7]` | ✅ **Gate 6 Production hoàn tất** *(9:16)* |
| **EP03** | **Valhein** *(Thợ Săn Quỷ)* | `🔁 S6A` `[1/11]`, `S8A` `[1/4]` | ✅ **Gate 6 Production hoàn tất** *(9:16)* |
| **EP04** | **Arthur** *(Thanh Gươm Chính Nghĩa)* | `S1` `[1/7]` | ✅ **Gate 6 Production hoàn tất** *(9:16)* |
| **EP05** | **Helen** *(Thần Rừng Hộ Mệnh)* | `S3` `[8/8]` | ✅ **Gate 6 Production hoàn tất** *(9:16)* |
| **EP06** | **Thane** *(Thanh Gươm Anh Dũng)* | `S1` `[2/7]` | ✅ **Gate 6 Production hoàn tất** *(9:16)* |
| **EP07** | **Arduin** *(Linh Hồn Phẫn Nộ)* | `S1` `[4/7]` | ✅ **Gate 6 Production hoàn tất** *(9:16)* |
| **EP08** | **Florentino** *(Tay Kiếm Hào Hoa)* | `S1` `[5/7]` | ✅ **Gate 6 Production hoàn tất** *(9:16)* |
| **EP09** | **Astrid** *(Nữ Kiếm Sư Hoa Hồng)* | `S1` `[6/7]` | ✅ **Gate 6 Production hoàn tất** *(9:16)* |
| **EP10** | **Rourke** *(Lão Tướng Lạc Quan)* | `🔁 S1` `[7/7]`, `S5` `[3/6]` | ✅ **Gate 6 Production hoàn tất** *(9:16)* |

---

## Thứ Tự Sản Xuất Các Season Playlist (Theo Thời Gian & Độ Hợp Lý)

| Ưu tiên | Mã | Tên Season Playlist | Thứ tự tập trong Playlist (`✅` đã làm · `🔁` add chung · `🆕` làm mới) | Tiến độ |
| :-: | :-: | :--- | :--- | :-: |
| **#1** | **`S1`** | **Vương Quốc Norman — Thanh Gươm & Hoa Hồng Thép** | `Arthur`✅ → `Thane`✅ → `Nakroth`✅ → `Arduin`✅ → `Florentino`✅ → `Astrid`✅ → `Rourke`✅ | **7 / 7** *(🎉 HOÀN TẤT 100% PRODUCTION!)* |
| **#2** | **`S2`** | **Thần Ma Phân Ly — Tháp Quang Minh & Vực Hỗn Mang** | `Marja`🆕 → `Kahlii`🆕 → `Ilumia`🆕 → `Veera`🆕 → `Aleister`🆕 → `Maloch`🆕 → `Jinna`🆕 → `Ignis`🆕 | **0 / 8** |
| **#3** | **`S3`** | **Rừng Nguyên Sinh Afata — Giấc Ngủ Ngàn Năm & Tổ Thụ** | `Maloch`🔁 → `Tel'Annas`🆕 → `Eland'orr`🆕 → `Krixi`✅ → `Baldum`🆕 → `Krizzix`🆕 → `Veera`🔁 → `Helen`✅ | **2 / 8** *(chỉ còn 4 tập mới)* |
| **#4** | **`S4`** | **Trường Thành Norman, Thợ Săn Quỷ Đời Đầu & Đêm Carano** | `D'Arcy`🆕 → `Keera`🆕 → `Errol`🆕 → `Richter`🆕 → `Eland'orr`🔁 → `Lorion`🆕 → `Iggy`🆕 → `Dirak`🆕 → `Paine`🆕 | **0 / 9** |
| **#5** | **`S5`** | **Thành Phố Cơ Khí Mildar — Xưởng Rèn Moren** | `Skud`🆕 → `Elsu`🆕 → `Rourke`✅🔁 → `Celica`🆕 → `Roxie`🆕 → `Capheny`🆕 | **1 / 6** |
| **#6** | **`S6A`** | **Hội Ám Hoàng & Mạng Lưới Kazell** | `Valhein`✅ → `Quillen`🆕 → `Amily`🆕 → `Veera`🔁 → `Lorion`🔁 → `Veres`🆕 → `Allain`🆕 → `Butterfly`🆕 → `Capheny`🔁 → `Bonnie`🆕 → `Ishar`🆕 | **1 / 11** |
| **#7** | **`S6B`** | **Đêm Thảm Sát Trang Viên Kazell** | `Stuart`🆕 → `Kaine`🆕 → `Richter`🔁 → `Sinestrea`🆕 → `Dextra`🆕 | **0 / 5** |
| **#8** | **`S7`** | **Tiểu Đội Ánh Sáng & Cơn Bão Cát Helios** | `Ilumia`🔁 → `Bright`🆕 → `Laville`🆕 → `Rouie`🆕 → `Zata`🆕 → `Teeri`🆕 → `Aleister`🔁 → `Yena`🆕 | **0 / 8** |
| **#9** | **`S8A`** | **Dị Tượng Biển Sâu — Norman & Losane** | `Valhein`✅🔁 → `Bonnie`🔁 → `Dolia`🆕 → `Billow`🆕 | **1 / 4** |
| **#10** | **`S8B`** | **Đảo Sương Mù — Long Ấn & Phản Đồ** | `Maloch`🔁 → `Airi`🆕 → `Aoi`🆕 → `Errol`🔁 | **0 / 4** |
| **#11** | **`S8C`** | **Vương Quốc Rồng — Ngai Vàng & Võ Lâm** | `Yue`🆕 → `Bolt Baron`🆕 → `Ming`🆕 → `Qi`🆕 → `Lữ Bố`🆕 → `Điêu Thuyền`🆕 | **0 / 6** |
| **#12** | **`INTERLUDE`** | **Ngoại Truyện & Tập Đệm Hậu Trường** | `Kriknak`, `Mganga`, `Zip`, `Aya`, `Erin`, `Kil'Groth`, `Arum`, `TeeMee`, `Alice`, `Fennik`, `Yan` | **0 / 11** |

---

## Tập Cầu Nối Dùng Chung (`🔁 Shared Bridge Heroes`)

Các tập sau xuất hiện trong ≥ 2 Season Playlist (12 tập cầu nối dùng chung, tiết kiệm 14 lần quay — **bắt buộc Kết mở vũ trụ trung tính**):
- **3 Seasons:** `Maloch` *(S2, S3, S8B)* · `Veera` *(S2, S3, S6A)*
- **2 Seasons:** `Valhein` ✅ *(S6A, S8A)* · `Ilumia` *(S2, S7)* · `Aleister` *(S2, S7)* · `Eland'orr` *(S3, S4)* · `Richter` *(S4, S6B)* · `Rourke` *(S1, S5)* · `Lorion` *(S4, S6A)* · `Errol` *(S4, S8B)* · `Capheny` *(S5, S6A)* · `Bonnie` *(S6A, S8A)*
