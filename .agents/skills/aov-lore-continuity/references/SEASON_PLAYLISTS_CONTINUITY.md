# Cẩm Nang Tính Liên Hoàn Season Playlist & Dấu Vết Thứ Tự (`SEASON_PLAYLISTS_CONTINUITY.md`)

Tài liệu tham chiếu chi tiết cho skill `aov-lore-continuity`. Nguồn dữ liệu cấu trúc nằm tại [`resources/season_playlists.json`](../resources/season_playlists.json) và được tra cứu tự động bằng [`scripts/continuity_check.py`](../scripts/continuity_check.py).

---

## 1. Kiến Trúc Cốt Lõi: 1 Tướng = 1 Short Gốc | 1 Season = 1 Playlist

- **Mỗi tướng chỉ sản xuất 1 tập Short Lore chuẩn duy nhất** (ví dụ: `EP01 Krixi`, `EP02 Nakroth`, `EP03 Valhein`, `EP04 Arthur`, `EP05 Helen`, `EP06 Thane`...).
- **Mỗi Season là một Playlist hoàn chỉnh** kể trọn vẹn một tuyến truyện có Mở đầu → Phát triển → Cao trào → Kết cục/Chuyển giao.
- **Tập Cầu Nối Dùng Chung (`🔁 Shared Bridge Hero`):** Nếu 2 hoặc nhiều Season chia sẻ cùng một nhân vật (vd: `Veera`, `Maloch`, `Richter`, `Rourke`, `Capheny`, `Valhein`, `Bonnie`, `Lorion`, `Eland'orr`, `Ilumia`, `Aleister`, `Errol`), **chính video gốc đó sẽ được thêm vào tất cả các Season Playlist liên quan** — tuyệt đối không quay 2 tập trùng lặp.

---

## 2. Bộ Quy Tắc Cài "Dấu Vết Thứ Tự" Trong Kịch Bản (Breadcrumb Rules)

### 2.1. Đối với Tập Đơn Tuyến *(chỉ nằm trong 1 Season Playlist chính)*
1. **Dấu vết hồi đáp (`Incoming Clues`) ở Hook / Hồi 1:** Nhắc tinh tế (qua đạo cụ, địa danh, 1 câu thoại ≤ 12 từ hoặc khung hình lướt qua) tới hệ quả trực tiếp từ tập đứng trước trong Playlist — **không giải thích kiểu Wikipedia**.
   - *Ví dụ (`Astrid` sau `Arduin` & `Florentino` trong S1):* Mở cảnh bằng tin báo thảm bại Arctica và cờ Hoa Hồng đẫm máu (trả dấu vết từ `Arduin`), còn cách nàng xoay cổ tay rút kiếm *Embertrail* mang dáng dấp kiếm thuật tinh chuẩn từ `Florentino` nhưng dứt khoát và rực lửa hơn.
   - *Ví dụ (`Bonnie` sau `Capheny` trong S6A):* Mở đầu bằng ánh lửa cháy rực trên đường chân trời từ vụ nổ Xưởng Vũ Khí Videl (khớp đúng cảnh nổ cuối tập `Capheny`).
2. **Dấu vết dự báo (`Outgoing Breadcrumbs`) ở Hồi 4 / Kết mở (`s09/s11`):** Thả đúng 1 tín hiệu thị giác hoặc câu thoại sắc lạnh mở thẳng sang tập đứng ngay sau trong Playlist.

### 2.2. Đối với Tập Cầu Nối Dùng Chung (`🔁` — nằm trong ≥ 2 Season Playlist)
Đây là quy tắc **BẮT BUỘC** để video không bị "lệch nhịp" khi xem ở Playlist khác:
1. **CẤM tuyệt đối:**
   - Không đọc tên hoặc hiển thị chữ *"Tập tiếp theo: [Tên 1 tướng cố định]"* hay *"Season X — Tập Y"* ở thoại/subtitle/outro.
   - Không tự khẳng định một sự kiện xảy ra **SAU** vị trí sớm nhất của nhân vật này trong bất kỳ Playlist nào!
2. **BẮT BUỘC làm:**
   - **Khóa trục tâm điểm vào chính biến cố canon của tướng đó.**
   - **Cài dấu vết đa tuyến tinh tế (`Multi-Arc Motifs`):** Mỗi chi tiết nhỏ đều có thật trong canon của nhân vật, và khán giả ở từng Playlist sẽ tự nhận ra ý nghĩa riêng:
     - `Veera` *(S2, S3, S6A; cameo ở S1)*: Khói tím bướm đêm + nụ cười mỉm lạnh lẽo nhìn về bản đồ Athanor (ở S1 khán giả nghĩ tới bẫy băng hỏa Arduin & móng tay Nakroth; ở S2 nghĩ tới Aleister & Maloch; ở S3 nghĩ tới vụ tập kích Payna; ở S6A nghĩ tới khế ước máu với Veres!).
     - `Richter` *(S4, S6B; cameo ở S3 qua Eland'orr)*: Hình ảnh gã lính đánh thuê cầm chùm quân bài đồng đội bên đống lửa trại với lời thề *"Ta chiến đấu nơi bóng tối giáng xuống"* (khớp hoàn hảo cả khi nối sang `Eland'orr` ở S4 lẫn khi nối sang cứu `Kaine` ở S6B!).
     - `Capheny` *(S5, S6A)*: Kết bằng cảnh Xưởng Videl bốc cháy phía sau lưng và Capheny phóng về phía bình minh Mildar (ở S5 là cái kết trọn vẹn "về nhà"; ở S6A là phát súng mở màn thẳng sang thảm họa cô nhi viện của `Bonnie`!).
     - `Rourke` *(S1, S5)*: Kết bằng cảnh lão tướng vác nỏ máy cười vang bảo vệ thị trấn biên giới bên tuyến thương mại rừng Verno (ở S1 chốt hành trình từ Norman sang Tân Liên Hiệp; ở S5 dẫn tự nhiên sang việc tha cho băng Cú Đêm của `Celica`!).
   - **Kết mở Vũ trụ Trung tính (`Neutral Universe Cliffhanger`):** Chỉ dùng 1 câu thoại ngắn (≤ 12 từ) mang tuyên ngôn bản chất nhân vật → Cắt đen đột ngột!

---

## 3. Bảng 11 Season Playlist & Ma Trận Tập Dùng Chung

| Ưu tiên | Mã | Tên Season Playlist | Thứ tự tập chuẩn *(✅ đã làm · 🔁 add chung · 🆕 làm mới)* | Mới / Tổng |
| :-: | :-: | :--- | :--- | :-: |
| **#1** | `S1` | **Vương Quốc Norman: Thanh Gươm & Hoa Hồng Thép** | `Arthur`✅ → `Thane`🆕 → `Nakroth`✅ → `Arduin`🆕 → `Florentino`🆕 → `Astrid`🆕 → `Rourke`🆕 | 5 / 7 |
| **#2** | `S2` | **Thần Ma Phân Ly: Tháp Quang Minh & Vực Hỗn Mang** | `Marja`🆕 → `Kahlii`🆕 → `Ilumia`🆕 → `Veera`🆕 → `Aleister`🆕 → `Maloch`🆕 → `Jinna`🆕 → `Ignis`🆕 | 8 / 8 |
| **#3** | `S3` | **Rừng Nguyên Sinh Afata: Giấc Ngủ Ngàn Năm & Tổ Thụ** | `Maloch`🔁 → `Tel'Annas`🆕 → `Eland'orr`🆕 → `Krixi`✅ → `Baldum`🆕 → `Krizzix`🆕 → `Veera`🔁 → `Helen`✅ | 4 / 8 |
| **#4** | `S4` | **Trường Thành Norman, Thợ Săn Quỷ Đời Đầu & Đêm Carano** | `D'Arcy`🆕 → `Keera`🆕 → `Errol`🆕 → `Richter`🆕 → `Eland'orr`🔁 → `Lorion`🆕 → `Iggy`🆕 → `Dirak`🆕 → `Paine`🆕 | 8 / 9 |
| **#5** | `S5` | **Thành Phố Cơ Khí Mildar: Xưởng Rèn Moren** | `Skud`🆕 → `Elsu`🆕 → `Rourke`🔁 → `Celica`🆕 → `Roxie`🆕 → `Capheny`🆕 | 5 / 6 |
| **#6** | `S6A` | **Hội Ám Hoàng & Mạng Lưới Kazell** | `Valhein`✅ → `Quillen`🆕 → `Amily`🆕 → `Veera`🔁 → `Lorion`🔁 → `Veres`🆕 → `Allain`🆕 → `Butterfly`🆕 → `Capheny`🔁 → `Bonnie`🆕 → `Ishar`🆕 | 7 / 11 |
| **#7** | `S6B` | **Đêm Thảm Sát Trang Viên Kazell** | `Stuart`🆕 → `Kaine`🆕 → `Richter`🔁 → `Sinestrea`🆕 → `Dextra`🆕 | 4 / 5 |
| **#8** | `S7` | **Tiểu Đội Ánh Sáng & Cơn Bão Cát Helios** | `Ilumia`🔁 → `Bright`🆕 → `Laville`🆕 → `Rouie`🆕 → `Zata`🆕 → `Teeri`🆕 → `Aleister`🔁 → `Yena`🆕 | 6 / 8 |
| **#9** | `S8A` | **Dị Tượng Biển Sâu: Norman & Losane** | `Valhein`✅🔁 → `Bonnie`🔁 → `Dolia`🆕 → `Billow`🆕 | 2 / 4 |
| **#10** | `S8B` | **Đảo Sương Mù: Long Ấn & Phản Đồ** | `Maloch`🔁 → `Airi`🆕 → `Aoi`🆕 → `Errol`🔁 | 2 / 4 |
| **#11** | `S8C` | **Vương Quốc Rồng: Ngai Vàng & Võ Lâm** | `Yue`🆕 → `Bolt Baron`🆕 → `Ming`🆕 → `Qi`🆕 → `Lữ Bố`🆕 → `Điêu Thuyền`🆕 | 6 / 6 |
| **#12** | `INTERLUDE` | **Ngoại Truyện & Tập Đệm Hậu Trường** | `Kriknak`, `Mganga`, `Zip`, `Aya`, `Erin`, `Kil'Groth`, `Arum`, `TeeMee`, `Alice`, `Fennik`, `Yan` | 11 |

---

## 4. Các Khóa Thứ Tự Thời Gian Tuyệt Đối (Không Được Vi Phạm Trong Kịch Bản)

1. **`Florentino` → `Astrid`:** Trong tập `Florentino`, Astrid VẪN LÀ cháu gái Công tước (chưa kế vị, cha & anh trai còn sống).
2. **`Arduin` → `Astrid` → `Rourke`:** Arduin tử trận ở Arctica kéo theo cha anh Astrid hy sinh → Astrid lên Nữ Công Tước → Rourke cầm thư tiến cử của Nữ Công Tước Astrid sang Tân Liên Hiệp.
3. **`Tel'Annas` → `Eland'orr` & `Krixi`:** Phát tên xuyên tim Volkath tạo ra tà khí → Eland'orr hỏng Đèn Linh Hồn khi thanh tẩy tà khí đó; còn Krixi giữ rừng trong giấc ngủ 1.000 năm của Nữ Vương.
4. **`D'Arcy` → `Keera` & `Errol` → `Richter`:** D'Arcy đánh bại Lorion trước khi Sephera cứu Keera; Errol gặp D'Arcy khi Tướng Edmond còn sống, rồi Edmond mất mới khiến Errol hóa điên và bị Richter truy bắt.
5. **`Lorion` → `Iggy` → `Dirak` → `Paine`:** Lorion hồi sinh → thu nạp Iggy → Đêm Carano Bốc Cháy (Dirak bị nhốt rồi phá trận trùng giờ Paine phá lời nguyền dẫn Chiến Hồn ra cứu).
6. **`Skud` → `Elsu` & `Rourke` → `Celica`:** Skud phá Pháo Đài Giả Kim buộc Moren về Mildar trước khi gặp Elsu; Rourke tha băng Cú Đêm trước khi Celica về Mildar.
7. **`Quillen` → `Amily` → `Veres` → `Allain`:** Amily đào tẩu 3 năm trước là nỗi ám ảnh đẩy Veres ký khế ước máu với Veera, sau đó Veres mới dẫn quân truy sát Allain.
8. **`Capheny` → `Bonnie` → `Billow`:** Capheny nổ tung Xưởng Videl → bão & vụ nổ đánh sập cô nhi viện Ramboat của Bonnie → Valhein cứu Bonnie về Công hội → SAU ĐÓ Billow mất kiểm soát mới tập kích Valhein & Bonnie!
9. **`Stuart` → `Kaine` → `Sinestrea` → `Dextra`:** Mắt trái Stuart chỉ bị thương khi Kaine đấm trúng đêm thảm sát trang viên Kazell; Kaine không biết Sinestrea còn sống.
10. **Cảnh báo nhầm tên canon:** Mẹ của `Aoi` (quý tộc Okka tên Yena trong lore `aoi`) là nhân vật **khác** với `Yena` của Đế quốc Helios — tuyệt đối không trộn hai nhân vật này!

---

## 5. Cảnh Báo Chất Lượng Dữ Liệu `aov_heroes_master.json`

- **Lỗi crawl dữ liệu:**
  - `chaugnar`: Mục `lore` dính bài hướng dẫn lên đồ (build guide) → bắt buộc tra nguồn canon gốc.
  - `kilgroth`: Nửa sau mục `lore` dính gameplay tip tiếng Anh → chỉ dùng phần truyện đầu (Biển Máu, Taara, Cresht).
  - `annette`: Mục `lore` chỉ có 2 dòng và dính tiếng Indonesia → dùng `profile` + tra thêm nguồn gốc.
- **Nhóm tướng quan trọng bị trống `lore` (mới có `profile`):** `veera`, `volkath`, `11596` (Edras), `lauriel`, `tulen`, `yorn`, `violet`, `murad`, `azzenka`, `hayate`, `tachi`, `ybneth`, `sephera`, `liliana`, `mina`, `taara`, `zephys`, `omen`, `moren`, `max`, `wisp`, `goverra`, `thorne`, `raz`, `preyta`, `lindis`, `gildur`, `biron`, `ryoma`, `tamyn`, `evita`, `zill`, `cresht`, `slimz`, `natalya`, `enzo`. Khi viết tập chính cho bất kỳ tướng nào trong nhóm này, bắt buộc tổng hợp từ `profile` + các đoạn họ xuất hiện trong lore tướng khác + đối chiếu canon chính thức trước khi chốt kịch bản.
