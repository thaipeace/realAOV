# Học từ dự án AOV Film Factory — Từ ý tưởng đến nhân vật 3D có khung xương

> Tài liệu học tập: kể lại hành trình từ đầu đến giờ, giải thích từng khái niệm, các quyết định, những lần phải sửa lại, cách làm cụ thể và thành quả.
> Đọc kèm [TDD.md](TDD.md) (tài liệu kỹ thuật, tra cứu nhanh). File này thiên về **hiểu vì sao**.
>
> **Lưu ý trung thực:** phần đầu hành trình (cốt truyện, tập thử v1, video AI) được viết lại từ bản tóm tắt, nên chi tiết nhỏ có thể không chính xác tuyệt đối. Phần 3D/rig về sau được kiểm chứng trực tiếp bằng lệnh và ảnh render.

---

## Mục lục

1. [Bức tranh tổng thể](#1-bức-tranh-tổng-thể)
2. [Hành trình theo thời gian](#2-hành-trình-theo-thời-gian)
3. [Khái niệm cần nắm](#3-khái-niệm-cần-nắm)
4. [Cách làm từng bước (quy trình hiện tại)](#4-cách-làm-từng-bước-quy-trình-hiện-tại)
5. [Những lần sai và bài học](#5-những-lần-sai-và-bài-học)
6. [Thành quả đến hiện tại](#6-thành-quả-đến-hiện-tại)
7. [Việc tiếp theo và cách tự học thêm](#7-việc-tiếp-theo-và-cách-tự-học-thêm)
8. [Bảng thuật ngữ](#8-bảng-thuật-ngữ)

---

## 1. Bức tranh tổng thể

**Mục tiêu:** làm phim ngắn fan-made về tướng Liên Quân (AOV) theo phong cách live-action, **chi phí 0 đồng**, phải **đánh nhau thật** chứ không phải ảnh chuyển động hay nhân vật múa tại chỗ.

**Ý tưởng cốt lõi sau nhiều lần thử:**

> Đừng nhờ AI "tưởng tượng" ra cả đoạn video. Hãy dựng cho mỗi nhân vật một **mô hình 3D có khung xương**, rồi **ra lệnh cho khung xương cử động**. Khi có xương, muốn nhân vật làm gì cũng điều khiển được, và LLM/script cũng dễ xử lý hơn.

Vì sao hợp lý? Video AI sinh ra "một cảnh trông giống thật" nhưng bạn **không điều khiển được**: không biết chân bước lúc nào, kiếm chém đúng lúc nào. Khung xương thì ngược lại: mỗi khớp là một con số, mỗi chuyển động là một chuỗi số theo thời gian. Máy tính xử lý và lặp lại rất tốt.

```text
Ý tưởng  →  Ảnh nhân vật  →  Mô hình 3D  →  Gắn xương  →  Chuyển động  →  Render  →  Phim
```

---

## 2. Hành trình theo thời gian

### Chặng 1 — Gom cốt truyện
- Yêu cầu: lấy toàn bộ cốt truyện của các nhân vật làm nền.
- Kết quả: cơ sở dữ liệu `lore/` gồm 130 tướng (`aov_heroes_master.json`), các cuộc xung đột lớn (`epic_conflicts.json`) và công cụ tra cứu (`lore_lookup.py`).
- **Học được:** có "nguồn sự thật" về cốt truyện trước khi viết kịch bản giúp các tập phim nhất quán.

### Chặng 2 — Tập thử v1: ảnh tĩnh + giọng đọc
- Ghép ảnh, hiệu ứng Ken Burns (zoom/lướt nhẹ trên ảnh), giọng Edge-TTS, âm thanh từ `game sound/`, ghép bằng FFmpeg (`factory_engine.py`).
- **Phản hồi của bạn:** *"Phim gì chỉ có hình chuyển hình thôi hả! Tôi tưởng là 2 nhân vật đánh nhau thật sự chứ?"*
- **Học được:** kỳ vọng của người xem quyết định thiết kế. "Chạy được" chưa phải "đúng thứ cần làm".

### Chặng 3 — Thử video AI (ảnh → video)
- Dùng mô hình ảnh-sang-video (LTX-Video) trên Hugging Face ZeroGPU, chọn **giải pháp miễn phí** vì chưa có thu nhập.
- Kết quả: clip ngắn, nhân vật **múa, đứng im một chỗ**, hình hơi "cao su".
- **Phản hồi của bạn:** *"Nói thật phim quá xấu... Không có cách nào để nó di chuyển chân thực hơn sao. Hãy brainstorm trước, đừng code ẩu."*
- **Học được:** (1) video AI thuần túy không đủ cho cảnh hành động dài, có trọng lượng; (2) khi chất lượng không đạt, **dừng lại bàn bạc** trước khi viết thêm code.

### Chặng 4 — Brainstorm và chuyển hướng sang rig
- Bạn nêu ý: *"Muốn một video dài trọn vẹn chân thực nên dùng xương build từng nhân vật một. Có rig rồi muốn làm gì cũng dễ."*
- Quyết định: **làm khung xương cho từng nhân vật**, bước đầu với Murad và Nakroth. Làm xong bước 1 rồi mới tính tiếp.
- **Học được:** đổi hướng sớm rẻ hơn cố cứu hướng sai.

### Chặng 5 — Khung xương 2D (rigging_engine)
- Tải ảnh toàn thân chuẩn, dùng **MediaPipe** nhận diện 33 điểm cơ thể, vẽ khung xương lên ảnh và xuất bản đồ **OpenPose** (dùng cho ControlNet sau này) cùng `skeleton.json`.
- Với Murad (mặt người) nhận diện tốt. Với **Nakroth (mũ kín mặt)** máy không nhận ra, phải đặt khớp bằng tay.

### Chặng 6 — Dọn thư mục
- Bạn thấy `characters/` bừa bộn → mỗi tướng một thư mục riêng (`characters/murad/`, `characters/nakroth/`), cập nhật `catalog.json` và các script theo.
- **Học được:** quy ước thư mục cố định ngay từ đầu giúp tự động hoá (script biết tìm tệp ở đâu).

### Chặng 7 — Thử làm GLB: lần đầu thất bại
- Tôi tạo GLB "2.5D": lấy ảnh dán lên một **cái hộp** kèm xương vẽ trang trí.
- Bạn mở bằng Babylon.js và phát hiện: *"Nó chỉ là cái hộp chữ nhật dán hình lên thôi. Không phải mô hình 3D."*
- **Bạn đúng hoàn toàn.** Tôi đã mô tả nó như một mô hình 3D thật trong khi thực chất chỉ là 8 đỉnh, 12 tam giác.
- **Học được:** kiểm tra kết quả bằng công cụ độc lập (Babylon) lộ ra lỗi mà tự đánh giá bỏ sót. Đừng gọi thứ gì đó là "3D" nếu chưa đo (đếm đỉnh/mặt).

### Chặng 8 — Lưới 3D thật bằng TRELLIS.2
- Thử nhiều dịch vụ ảnh→3D trên Hugging Face: nhiều cái lỗi (stable-fast-3d, TripoSR, TRELLIS bản cũ). **Microsoft TRELLIS.2** chạy được.
- Murad: **80.239 đỉnh, 99.325 tam giác**, vân PBR nướng sẵn. Nakroth: 83.258 đỉnh, 96.339 tam giác.
- Cái giá: kết quả **không có xương, không có chuyển động** (đã kiểm tra: 0 animations, 0 skins). Khung xương cũ nằm trong GLB hộp đã mất khi thay.

### Chặng 9 — Gắn xương và tạo chuyển động trong Blender
- Winget và trang chủ Blender đều báo 403 → tải bản **portable** từ mirror.
- Viết script Blender chạy không giao diện: dựng bộ xương, tự tính **trọng số da**, tạo 3 chuyển động (Idle, Walk, Attack), xuất GLB.
- Render thử: chân bước và tay vung được. Nhưng khi chém, **lưỡi kiếm kéo giãn và vạt váy bị rách** theo.
- Sửa: thêm xương vũ khí riêng (cổ tay → mũi kiếm), giới hạn vùng ảnh hưởng của xương vũ khí. Kiếm cứng hơn, nhưng vạt váy vẫn méo vì lưới vốn đã dính.

### Chặng 10 — Bạn tìm ra nguyên nhân gốc
- Bạn nhận xét: *lỗi dính là do ảnh gốc hai tay hai kiếm đè lên chân; phải tìm ảnh hai tay dang rộng, vung kiếm lên trên, không có gì đè nhau. Nên làm lại từ bước căn bản.*
- Đây là bước ngoặt: tôi đã cố **vá ở khâu rig** trong khi nguyên nhân nằm ở **khâu đầu vào (ảnh)**. Bạn chỉ ra đúng chỗ.
- **Học được:** *"Rác vào thì rác ra"*. Lỗi ở thượng nguồn thì sửa ở hạ nguồn chỉ là vá tạm.

### Chặng 11 — Làm lại bằng ảnh T-pose, lặp 3 vòng
| Vòng | Thay đổi | Vấn đề còn lại |
|---|---|---|
| v1 | Dang tay, kiếm giơ lên | Áo choàng sát hai chân; chân khép |
| v2 | Bỏ áo choàng, chân hơi tách | Bạn: *"sợ di chuyển vẫn dính, dang rộng nữa nhé"* |
| v3 | Chân dang rộng kiểu chữ V ngược, có khoảng trống rõ | Đạt. Dùng ảnh Nakroth làm tham chiếu dáng chân |
- Nakroth làm cùng kiểu: dang tay, hai lưỡi hái giơ lên, chân rộng, không áo choàng.
- Máy nhận khung xương Murad tự động tốt; Nakroth vẫn phải nhập khớp tay, đã kiểm tra bằng ảnh phủ.

### Chặng 12 — Chạm trần hạn mức GPU
- Khi chạy TRELLIS cho ảnh mới: *"You have exceeded your free ZeroGPU quota"*. Thử cả có token lẫn ẩn danh đều không được.
- Phải chờ khoảng 24 giờ. Trong lúc chờ: hoàn thiện ảnh, khung xương, tài liệu.
- **Học được:** tài nguyên miễn phí có hạn mức; phải **tiết kiệm lượt chạy**, chỉ gửi ảnh đã kiểm tra kỹ.

### Chặng 13 — Tài liệu
- `docs/TDD.md` (kỹ thuật) và file này (học tập).
- Trong lúc viết, phát hiện token Hugging Face bị **ghi cứng trong mã**, và đọc nhầm khoá `.env`. Đã sửa; token cũng từng lộ qua chat nên nên tạo lại.

---

## 3. Khái niệm cần nắm

### 3.1 Vì sao video AI "múa" và không kiểm soát được
Mô hình ảnh→video đoán khung hình tiếp theo từ hình ảnh, **không biết** xương, trọng lượng hay va chạm. Nên: chuyển động ngắn, lặp, nhân vật dễ trôi tại chỗ, tay chân méo. Muốn kiểm soát → cần cấu trúc rõ ràng bên dưới (xương).

### 3.2 Rig (khung xương) và skinning (gán da)
- **Rig / armature:** cây xương có quan hệ cha-con. Xoay xương cha kéo xương con theo (xoay vai thì cả cánh tay xoay).
- **Skinning:** gán mỗi đỉnh của lưới (da, giáp) vào một hay vài xương kèm **trọng số** (0–1). Đỉnh ở giữa khuỷu có thể 50% xương cánh tay trên, 50% cẳng tay → gập mượt.
- **Weight painting:** trọng số tinh chỉnh bằng tay. Ta dùng **tự tính theo khoảng cách** vì lưới AI không kín nên cách tự động của Blender (bone-heat) thất bại.

```text
trọng số ~ 1 / (khoảng cách tới đoạn xương)^4   → gần xương nào, bám xương đó
```

### 3.3 Mesh, đỉnh, tam giác, texture, PBR
- **Mesh:** tập hợp đỉnh (vertex) nối thành tam giác (face).
- **Texture:** ảnh dán lên bề mặt; **UV** là bản đồ cho biết điểm nào của ảnh dán vào đâu.
- **PBR:** vật liệu mô phỏng ánh sáng thật (độ nhám, kim loại).
- *Phép thử "có phải 3D thật không":* đếm đỉnh/mặt. Hộp = 8/12. Nhân vật thật = hàng chục nghìn.

### 3.4 glTF / GLB
- Định dạng "JPEG của 3D": một tệp `.glb` chứa mesh + texture + xương + animation.
- `animations` trong tệp = các chuyển động; `skins` = liên kết xương-lưới. Cả hai bằng 0 nghĩa là **tĩnh**.

### 3.5 Keyframe, action, NLA
- **Keyframe:** ghi tư thế ở vài thời điểm; máy tự nội suy giữa chúng.
- **Action:** một chuỗi keyframe (Idle, Walk, Attack).
- **NLA track:** cách xếp nhiều action để bộ xuất glTF ghi ra hết.

### 3.6 Hệ trục toạ độ
- glTF: **Y hướng lên**. Blender: **Z hướng lên**. Khi nhập glTF, `(x, y, z) → (x, −z, y)`.
- Mặt trước nhân vật nhìn về **−Y** trong Blender.
- Sai trục là nguyên nhân phổ biến của "nhân vật nằm ngang / quay ngược".

### 3.7 Ghép khớp 2D lên lưới 3D
Khung xương phát hiện trên **ảnh 2D** (toạ độ 0–1). Lưới 3D từ TRELLIS nằm trong khối đơn vị. Muốn ghép: dùng **khung bao vật thể** trong ảnh làm thước chuyển đổi (tỉ lệ chiều cao), rồi lấy độ sâu Y từ chính lưới. Sai khung bao 2–3% là khớp lệch thấy rõ.

### 3.8 T-pose và quy tắc "không chồng lấn"
Bộ sinh 3D chỉ dựng được **phần nhìn thấy**; chỗ hai bộ phận chạm nhau trong ảnh sẽ **dính liền** trong lưới. Do đó ảnh đầu vào phải:
- dang tay, vũ khí giơ lên;
- chân dang rộng, có khoảng trống;
- không áo choàng hay vải rủ sát chân;
- nền trơn, không bóng sàn.

### 3.9 ZeroGPU và hạn mức
Hugging Face cho dùng GPU miễn phí theo **giây mỗi ngày**. Mỗi lần TRELLIS tốn ~120 giây. Hết hạn mức thì chờ ~24 giờ. Đó là ràng buộc thiết kế thật, không phải lỗi.

### 3.10 ControlNet / OpenPose (bước sau)
- **OpenPose map:** hình que màu thể hiện tư thế.
- **ControlNet:** bắt mô hình ảnh sinh ra hình **đúng tư thế** đó. Dự định dùng để "thật hoá" khung hình render từ rig — giữ chuyển động đúng của rig mà vẫn có vẻ ngoài live-action.

### 3.11 Mocap và retarget
- **Mocap:** dữ liệu chuyển động thu từ người thật.
- **Retarget:** áp chuyển động đó lên bộ xương khác. Chuyển động keyframe tay của ta còn cứng; áp clip mocap miễn phí là cách tự nhiên hơn.

### 3.12 Tuân thủ bản quyền
Dự án có quy tắc cứng: âm thanh miễn phí bản quyền, nhân vật là bản diễn giải gốc, nhãn `[Fan-Made]`, không logo chính thức, tuyên bố phi thương mại, kiểm tra bằng `verify_compliance.py` trước khi render. Đây là một phần của thiết kế, không phải thêm sau.

---

## 4. Cách làm từng bước (quy trình hiện tại)

```text
1. Ảnh T-pose  →  2. Khung xương 2D  →  3. Lưới 3D  →  4. Rig + chuyển động  →  5. Kiểm tra  →  6. Xem
```

| Bước | Việc | Lệnh / tệp |
|---|---|---|
| 1 | Tạo ảnh concept T-pose theo quy tắc §3.8, lưu `characters/<id>/fullbody.jpg` | tạo ảnh (AI) |
| 2 | Nhận diện khung xương, ghi mũi vũ khí và khung bao | `detect_skeleton_tpose.py <id>` |
| 3 | Ảnh → lưới 3D (tốn hạn mức GPU) | `build_trellis_3d.py <id>` |
| 4 | Tạo xương, trọng số, chuyển động, xuất GLB | `blender --background --python rig_character_blender.py -- <id>` |
| 5 | Render ảnh từng chuyển động để soi lỗi | `blender --background --python preview_rigged.py -- <id>` |
| 6 | Xem trong trình duyệt | `generate_3d_viewer.py` → mở `viewer_3d.html` |

**Mẹo kiểm tra từng bước (đã làm trong dự án):**
- Sau bước 2: mở `rigged.jpg` xem khớp có nằm đúng người không.
- Sau bước 3: đếm đỉnh/mặt bằng `trimesh`, kiểm tra `animations/skins`.
- Sau bước 4: render ảnh và **nhìn tận mắt**; đừng chỉ tin lệnh chạy "thành công".

---

## 5. Những lần sai và bài học

| # | Sai lầm | Hậu quả | Bài học |
|---|---|---|---|
| 1 | Tập thử chỉ ảnh chuyển ảnh | Không đúng kỳ vọng "đánh nhau thật" | Làm rõ kỳ vọng sớm |
| 2 | Tin video AI sẽ đủ tốt | Clip múa tại chỗ | Thử nhỏ trước, đừng đầu tư sâu |
| 3 | Gọi hộp 2.5D là "3D" | Mất lòng tin, tốn lượt làm lại | Đo số liệu (đỉnh/mặt) trước khi kết luận |
| 4 | Thay GLB bằng lưới TRELLIS làm mất khung xương cũ | Mô hình mới tĩnh | Kiểm tra thành phần nào mất khi thay |
| 5 | Vá rig khi lỗi ở ảnh đầu vào | Mất thời gian, vẫn méo | Tìm **nguyên nhân gốc** (bạn chỉ ra) |
| 6 | Khung bao tự động bị bóng sàn làm sai | Khớp lệch vài % | Đo tay phần quan trọng, kiểm bằng ảnh phủ |
| 7 | Tên action có hậu tố `_<rig>` mà script xem thử tìm tên trơn | Ảnh xem thử không có chuyển động (tưởng là lỗi rig) | Đọc kỹ danh sách tên thực tế |
| 8 | `$` và dấu nháy bị PowerShell làm hỏng trong lệnh một dòng | Lệnh lỗi khó hiểu | Ghi script ra tệp |
| 9 | In emoji ra console Windows | `UnicodeEncodeError` | `sys.stdout.reconfigure(encoding="utf-8")` |
| 10 | Ghi cứng token trong mã | Rủi ro lộ bí mật | Đọc từ `.env`, tạo lại token |
| 11 | Nói đã viết tài liệu tiếng Việt nhưng là tiếng Anh | Bạn phải nhắc | Kiểm tra lại đầu ra so với lời khẳng định |
| 12 | Chạy TRELLIS ngay khi chưa chắc ảnh tốt | Tiêu hao hạn mức | Duyệt ảnh trước, chạy GPU sau |

---

## 6. Thành quả đến hiện tại

**Đã có:**
- Cơ sở dữ liệu cốt truyện 130 tướng.
- Bộ máy ghép phim (`factory_engine.py`): TTS, SFX, BGM, FFmpeg + khung tuân thủ bản quyền.
- Cấu trúc thư mục nhân vật gọn gàng, `catalog.json`.
- Cơ chế **Duo Token Failover** (`HF_TOKEN` + `HF_TOKEN_2`) tự động đổi token khi một tài khoản cạn ZeroGPU.
- Quy trình tự động hoàn chỉnh: ảnh T-pose → khung xương MediaPipe/manual → lưới 3D TRELLIS.2 → rig Blender → xem thử.
- **Mô hình 3D thực thụ sạch hoàn toàn (T-pose rộng, không dính hình học):**
  - **Murad:** 91.699 đỉnh, 97.627 mặt tam giác, 20 xương + vũ khí. Đã rig và chạy mượt Idle, Walk, Attack (chân bước sạch, không rách vạt váy/kiếm).
  - **Nakroth:** 86.737 đỉnh, 97.185 mặt tam giác, 20 xương + vũ khí. Đã rig và chạy mượt Idle, Walk, Attack.
- Trình xem 3D trực quan [viewer_3d.html](file:///c:/projects/aovfilmfactory/viewer_3d.html) hỗ trợ đổi qua lại cả 2 tướng, chọn chuyển động (Idle / Walk / Attack), xoay 360 độ và kiểm tra chi tiết.
- Bộ tài liệu: [TDD.md](TDD.md) và [learning.md](learning.md).

**Chưa có (việc tiếp theo):**
- Mocap (áp các clip hành động thật để động tác mượt hơn nữa).
- Dàn dựng trận đấu (vị trí đối đầu, góc máy quay).
- Render + ControlNet cho vẻ ngoài live-action điện ảnh.
- Ghép tập phim hoàn chỉnh bằng `factory_engine.py`.

---

## 7. Việc tiếp theo và cách tự học thêm

### Việc tiếp theo (theo thứ tự)
1. Thử nghiệm áp clip chuyển động mocap thực tế (đi bộ, lướt đao, chém liên hoàn) lên bộ xương của Murad & Nakroth.
2. Dàn dựng cảnh giao tranh giữa 2 nhân vật (vị trí chạm vũ khí, thời điểm né đòn).
3. Đặt góc máy quay động (cinematic dynamic camera) trong Blender.
4. Render các góc phối cảnh + lớp OpenPose/depth map → đưa qua ControlNet để tạo khung hình điện ảnh live-action chân thật.
5. Ghép tập phim hoàn chỉnh kèm thoại Edge-TTS, hiệu ứng âm thanh từ `game sound/`, và kiểm tra tuân thủ bản quyền `verify_compliance.py`.

### Cách tự học thêm (tài nguyên miễn phí)
| Chủ đề | Gợi ý |
|---|---|
| Blender cơ bản, rigging | Blender Fundamentals (kênh YouTube chính thức Blender), học Armature và Weight Paint |
| Python trong Blender | Tài liệu `bpy` trên docs.blender.org; thử `blender --background --python` |
| glTF | Đặc tả glTF 2.0 (khronos.org), công cụ xem glTF-Viewer, Babylon Sandbox |
| MediaPipe Pose | Tài liệu Google AI Edge — Pose Landmarker |
| ControlNet / OpenPose | Hướng dẫn ControlNet trên Hugging Face Diffusers |
| Mocap miễn phí | Mixamo (cần tài khoản Adobe), các bộ dữ liệu CMU/AMASS (xem điều khoản dùng) |

### Bài tập nhỏ để hiểu sâu
1. Mở `rig_character_blender.py`, đổi góc vung đùi trong Walk từ 30° sang 50°, chạy lại và xem ảnh render.
2. Thay hệ số mũ `^4` của trọng số bằng `^2`, quan sát vải/vai biến dạng khác thế nào.
3. Dùng `trimesh` đếm đỉnh/mặt của vài file GLB, tập nhận ra lưới "thật" và "giả".
4. Vẽ thử một ảnh T-pose bằng tay (hoặc AI), kiểm tra bằng quy tắc §3.8 trước khi gửi TRELLIS.

---

## 8. Bảng thuật ngữ

| Thuật ngữ | Nghĩa ngắn |
|---|---|
| AOV | Arena of Valor (Liên Quân Mobile) |
| Fan-made | Sản phẩm người hâm mộ làm, phi thương mại, không "chính thức" |
| Rig / Armature | Bộ khung xương điều khiển nhân vật |
| Skinning | Gán da/lưới vào xương |
| Trọng số (weight) | Mức một đỉnh bám theo một xương |
| Mesh | Lưới đa giác của mô hình 3D |
| Vertex / Face | Đỉnh / mặt tam giác |
| Texture / UV | Ảnh dán / bản đồ dán ảnh |
| PBR | Vật liệu mô phỏng ánh sáng vật lý |
| GLB / glTF | Định dạng 3D (một tệp chứa tất cả) |
| Keyframe / Action | Khung then chốt / chuỗi chuyển động |
| NLA | Cách xếp nhiều action của Blender |
| T-pose | Tư thế dang tay chuẩn để dựng 3D |
| MediaPipe | Thư viện nhận diện tư thế của Google |
| OpenPose | Dạng bản đồ khung xương dùng cho ControlNet |
| ControlNet | Kỹ thuật ép mô hình ảnh theo tư thế cho trước |
| TRELLIS.2 | Mô hình ảnh→3D của Microsoft (chạy trên HF Space) |
| ZeroGPU | GPU miễn phí theo hạn mức của Hugging Face |
| Mocap / Retarget | Thu chuyển động người thật / áp lên bộ xương khác |
| Headless | Chạy phần mềm không mở giao diện |
| Edge-TTS | Đọc văn bản thành giọng nói miễn phí của Microsoft Edge |
| Ken Burns | Hiệu ứng zoom/lướt chậm trên ảnh tĩnh |
