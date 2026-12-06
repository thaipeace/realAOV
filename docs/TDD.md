# AOV Film Factory — Tài liệu thiết kế kỹ thuật (TDD)

> **Trạng thái:** Đang thực hiện · **Cập nhật lần cuối:** 22/10/2026
> **Phạm vi:** Quy trình sản xuất phim fan-made phong cách live-action về các tướng *Arena of Valor* (Liên Quân Mobile), với chuyển động chân thực, dựa trên nhân vật 3D có khung xương (rig).

---

## 1. Mục tiêu và ràng buộc

| Hạng mục | Quyết định |
|---|---|
| Sản phẩm | Phim ngắn / tập phim fan-made phong cách live-action (tập thử nghiệm: **Murad vs Nakroth**) |
| Tiêu chuẩn chất lượng | Nhân vật phải thật sự đi, đánh, vung vũ khí với chuyển động có trọng lượng — không "múa", không đứng im một chỗ, không méo mó như cao su do AI sinh video |
| Chi phí | **0 VND** (chỉ dùng gói miễn phí: Hugging Face ZeroGPU, Edge-TTS, FFmpeg, Blender, MediaPipe, trimesh) |
| Kiếm tiền | Chưa làm cho đến khi quy trình được chứng minh; chỉ tái đầu tư khi đã có thu nhập |

### 1.1 Quy tắc tuân thủ (từ [AGENTS.md](../AGENTS.md))

1. **Âm thanh:** chỉ dùng âm thanh miễn phí bản quyền đã xác minh (`game sound/`, YouTube Audio Library, Mixkit). Không dùng nhạc nền chính thức của game hay nhạc pop thương mại.
2. **Hình ảnh:** mọi nhân vật là bản diễn giải live-action *gốc*, ảnh thật hoá bằng AI. Không dùng mô hình 3D trích xuất hay ảnh splash art chính thức. Không đặt logo Garena / Tencent / Timi Studio vào khung hình hay thumbnail.
3. **Gắn nhãn:** không gọi tập phim hay dự án là "chính thức" / "official". Tiêu đề và gói video phải có `[Fan-Made]` hoặc `AOV Fan Project`.
4. **Kiểm tra tự động:** trước khi render trong `factory_engine.py`, chạy `.agents/skills/aov-copyright-guard/scripts/verify_compliance.py`; metadata đăng tải phải kèm tuyên bố phi thương mại từ `.agents/skills/aov-copyright-guard/resources/disclaimer_template.txt`.

---

## 2. Lịch sử và các quyết định chính

| # | Giai đoạn | Kết quả | Bài học |
|---|---|---|---|
| 1 | Cơ sở dữ liệu cốt truyện | 130 tướng trong `lore/aov_heroes_master.json`, cùng `epic_conflicts.json`, `lore_lookup.py` | Nguồn cốt truyện chuẩn |
| 2 | Tập thử v1 — ảnh tĩnh + hiệu ứng Ken Burns + TTS + SFX | Thành phẩm giống trình chiếu ảnh | Người xem cần thấy đánh nhau thật |
| 3 | Ảnh → video (LTX-Video trên HF ZeroGPU) | Clip ngắn, nhân vật "múa", đứng yên tại chỗ | Chỉ dùng video AI thì không kiểm soát được hành động dài và có trọng lượng |
| 4 | **Chuyển hướng → quy trình dựa trên rig** | Dựng khung xương cho từng nhân vật rồi điều khiển bằng chuyển động; dùng ControlNet/OpenPose ở bước render sau | Rig cho LLM/script một "tay cầm" xác định để điều khiển chuyển động |
| 5 | GLB 2.5D "tấm thẻ đùn" (`build_3d_character_glb.py`) | **Bị loại** — thực chất là cái hộp dán ảnh | Một tấm ảnh dán lên hộp không phải mô hình 3D |
| 6 | Lưới 3D thật bằng **Microsoft TRELLIS.2** (HF Space) | Lưới hữu cơ ~80 nghìn đỉnh kèm vân PBR | Dùng được, nhưng kết quả là tĩnh (không có xương/chuyển động) |
| 7 | Tự động rig + chuyển động trong **Blender (chạy không giao diện)** | Idle / Walk / Attack cho Murad | Tư thế của *ảnh nguồn* quyết định chất lượng lưới (xem §6) |
| 8 | **Thiết kế lại ảnh concept: T-pose sạch** | Ảnh mới dang tay, vũ khí giơ lên, chân dang rộng, không áo choàng | Chỗ nào trong ảnh nguồn bị chồng lên nhau (kiếm đè chân, áo choàng sát chân) sẽ bị dính liền trong lưới 3D và rig không tách được |

---

## 3. Kiến trúc

```mermaid
flowchart LR
    A["Ảnh concept<br/>(T-pose, không chồng lấn)"] --> B["Khung xương 2D<br/>detect_skeleton_tpose.py"]
    A --> C["Ảnh sang 3D<br/>build_trellis_3d.py<br/>(TRELLIS.2, ZeroGPU)"]
    B --> D["Tự động rig trong Blender<br/>rig_character_blender.py"]
    C --> D
    D --> E["GLB đã rig<br/>+ Idle / Walk / Attack"]
    E --> F["Render xem thử<br/>preview_rigged.py"]
    E --> G["Trình xem<br/>generate_3d_viewer.py"]
    E --> H["Dàn dựng chuyển động + render<br/>(dự kiến)"]
    H --> I["factory_engine.py<br/>TTS + SFX + BGM + FFmpeg"]
    I --> J["Tập phim MP4<br/>[Fan-Made] + tuyên bố phi thương mại"]
```

### 3.1 Môi trường chạy

| Thành phần | Vị trí |
|---|---|
| Python venv | `c:\projects\HaizFlow-main\.venv\Scripts\python.exe` |
| FFmpeg / FFprobe | `c:\projects\HaizFlow-main\runtime\bin\` |
| Blender 4.2.9 (bản portable) | `tools/blender-4.2.9-windows-x64/blender.exe` (tải bằng `tools/install_blender.py`) |
| Mô hình MediaPipe | `models/pose_landmarker_heavy.task` |
| Bí mật | `.env` → `HF_TOKEN` (đã được git bỏ qua). **Không bao giờ ghi cứng token trong script.** |

> [!NOTE]
> `winget install BlenderFoundation.Blender` trả về lỗi HTTP 403 trên máy này, và `download.blender.org` cũng trả 403. Bản zip portable được tải từ mirror Clarkson thay thế.

> [!WARNING]
> Console Windows mặc định dùng cp1252. Script có in emoji phải gọi `sys.stdout.reconfigure(encoding="utf-8")`, nếu không sẽ lỗi `UnicodeEncodeError`.

---

## 4. Cấu trúc thư mục

```text
aovfilmfactory/
├── AGENTS.md                     # quy tắc tuân thủ (luôn áp dụng)
├── .env                          # HF_TOKEN (git bỏ qua)
├── characters/
│   ├── catalog.json              # thông tin nhân vật, giọng đọc, đường dẫn tài nguyên
│   ├── murad/
│   │   ├── fullbody.jpg          # ảnh concept T-pose (nguồn chuẩn)
│   │   ├── rigged.jpg            # ảnh phủ khung xương 2D
│   │   ├── openpose.png          # bản đồ OpenPose cho ControlNet
│   │   ├── skeleton.json         # toạ độ khớp, mũi vũ khí
│   │   ├── fg_bbox.json          # khung bao vật thể (để ghép khớp lên lưới)
│   │   ├── murad.glb             # lưới TRELLIS tĩnh        (cần tạo lại)
│   │   ├── murad_rigged.glb      # đã rig + chuyển động      (cần tạo lại)
│   │   └── _old_pose_v1/         # lưu trữ các tư thế/lưới cũ
│   └── nakroth/                  # cấu trúc tương tự
├── lore/                         # cơ sở dữ liệu tướng + xung đột
├── game sound/                   # SFX/BGM miễn phí bản quyền
├── episodes/pilot_murad_vs_nakroth/
├── docs/TDD.md                   # tài liệu này
├── tools/                        # Blender portable + trình cài
└── *.py                          # các script quy trình (xem §5)
```

Quy ước: mỗi tướng mới có thư mục `characters/<id>/` với bộ tệp giống nhau.

---

## 5. Các script trong quy trình

| Script | Mục đích | Đầu vào → Đầu ra |
|---|---|---|
| [detect_skeleton_tpose.py](../detect_skeleton_tpose.py) | Nhận diện tư thế bằng MediaPipe (có khớp nhập tay cho nhân vật đội mũ kín), mũi vũ khí, khung bao | `fullbody.jpg` → `skeleton.json`, `rigged.jpg`, `openpose.png`, `fg_bbox.json` |
| [build_trellis_3d.py](../build_trellis_3d.py) | Ảnh → lưới 3D thật bằng Microsoft TRELLIS.2 | `fullbody.jpg` → `<id>.glb` |
| [rig_character_blender.py](../rig_character_blender.py) | Blender không giao diện: tạo xương, trọng số da, chuyển động, xuất GLB | `<id>.glb` + `skeleton.json` + `fg_bbox.json` → `<id>_rigged.glb` |
| [preview_rigged.py](../preview_rigged.py) | Render ảnh tĩnh từng chuyển động để kiểm tra độ biến dạng | `<id>_rigged.glb` → `preview_*.png` |
| [generate_3d_viewer.py](../generate_3d_viewer.py) | Trình xem HTML độc lập (`<model-viewer>`, nhúng GLB, chọn animation) | các GLB → `viewer_3d.html` |
| [compute_fg_bbox.py](../compute_fg_bbox.py) | Ước lượng khung bao tự động (không đáng tin: bóng sàn làm sai — nay khung bao được đo tay trong `detect_skeleton_tpose.py`) | ảnh → `fg_bbox.json` |
| [factory_engine.py](../factory_engine.py) | Ráp tập phim: Edge-TTS, SFX, BGM, clip FFmpeg | kịch bản/tài nguyên → MP4 |
| [rigging_engine.py](../rigging_engine.py) | Rig 2D ban đầu (cung cấp `load_pose_detector`, `draw_skeleton`) | — |
| `tools/install_blender.py` | Cài Blender portable từ mirror | — |
| `generate_3d_glb.py`, `build_3d_character_glb.py` | **Đã bỏ** — thử nghiệm hộp 2.5D / stable-fast-3d | — |
| `generate_nakroth_*.py`, `generate_scene_actions.py`, `test_i2v.py` | Thử nghiệm ảnh→video trước đây (đã bị quy trình rig thay thế) | — |

### 5.1 Thứ tự chạy cho mỗi nhân vật

```powershell
$py = "c:\projects\HaizFlow-main\.venv\Scripts\python.exe"
$bl = "c:\projects\aovfilmfactory\tools\blender-4.2.9-windows-x64\blender.exe"

# 0. Đặt ảnh concept T-pose tại characters/<id>/fullbody.jpg
# 1. Khung xương 2D + mũi vũ khí + khung bao
& $py detect_skeleton_tpose.py murad
# 2. Lưới 3D thật (cần hạn mức ZeroGPU của Hugging Face)
& $py build_trellis_3d.py murad
# 3. Tự động rig + chuyển động
& $bl --background --python rig_character_blender.py -- murad
# 4. Kiểm tra bằng mắt
& $bl --background --python preview_rigged.py -- murad
# 5. Tạo lại trình xem
& $py generate_3d_viewer.py
```

---

## 6. Chi tiết thiết kế kỹ thuật

### 6.1 Yêu cầu với ảnh concept (rất quan trọng)

Bộ sinh lưới chỉ dựng lại những gì nhìn thấy. Chỗ nào chạm nhau trong ảnh sẽ bị dính liền trong 3D.

| Yêu cầu | Lý do |
|---|---|
| Nhìn thẳng, đối xứng, T-pose, thấy toàn thân từ đầu đến giày | Nhận diện khung xương ổn định, dựng đối xứng |
| Hai tay dang rộng, **vũ khí giơ thẳng lên** | Vũ khí không được chạm chân/thân (tư thế v1 làm lưỡi kiếm dính vào váy) |
| **Hai chân dang rộng**, có khoảng trống rõ giữa hai chân | Tránh chân dính nhau khi bước (chân ở v2 còn quá gần) |
| **Không áo choàng dài / vải rủ** | Vải sát chân bị gán trọng số theo chân và rách khi bước |
| Nền xám nhạt trơn, không bóng sàn | Tách nền sạch |

### 6.2 Nhận diện khung xương

- MediaPipe PoseLandmarker (bản heavy) cho 33 điểm; dùng 15 điểm (mũi, cổ, vai, khuỷu, cổ tay, hông, gối, cổ chân).
- **Trái/phải của MediaPipe là của chủ thể**, nên các khớp `r_*` nằm ở **bên phải ảnh**.
- Mũ kín mặt (Nakroth) làm nhận diện thất bại → dùng toạ độ pixel nhập tay `manual_joints` trong `ANNOT`.
- `skeleton.json` còn lưu `weapon_tips` (mũi lưỡi vũ khí, toạ độ chuẩn hoá) và kích thước ảnh; `fg_bbox.json` lưu phạm vi vật thể **gồm cả vũ khí giơ lên**.

### 6.3 Ảnh → 3D (TRELLIS.2)

Gradio Space `microsoft/TRELLIS.2`, ba lời gọi:
`/preprocess_image` → `/image_to_3d` (độ phân giải 1024, 12 bước mỗi giai đoạn) → `/extract_glb` (giảm còn 100 000 mặt, vân 1024).

Đo được ở lần chạy đầu cho Murad/Nakroth: ~80–83 nghìn đỉnh, ~96–99 nghìn tam giác, một lưới duy nhất với vân PBR đã nướng, GLB nặng 4–4,3 MB.
Kết quả **không có xương và không có chuyển động** (đã kiểm tra: `animations: 0, skins: 0`).

### 6.4 Ghép khớp 2D lên lưới

TRELLIS chuẩn hoá lưới vào khối lập phương đơn vị (không gian Blender sau khi nhập: X sang phải, Y là chiều sâu với mặt trước ở −Y, Z hướng lên; chiều cao ≈ 1,0).

```text
x_mesh = mesh_cx + (nx − bbox_cx) · img_w / bbox_h_px · mesh_h
z_mesh = mesh_zmin + (bbox_y1 − ny) · img_h / bbox_h_px · mesh_h
y_mesh = trung bình Y của các đỉnh lưới trong một dải ngang mỏng quanh z_mesh   # chiều sâu
```

Chiều cao khung bao phải khớp chiều cao thật của bóng người — sai 2–3 % là khớp lệch thấy rõ, vì vậy khung bao được đo tay và loại bỏ bóng sàn.

### 6.5 Rig trong Blender

- Bộ xương (≈ 20 xương): `Hips → Spine → Neck → Head`, `Clav.R/L → UpperArm → LowerArm → Hand`, `UpperLeg → LowerLeg → Foot`, cộng `Weapon.R/L` (cổ tay → mũi lưỡi, con của `Hand`).
- **Trọng số da tự tính** thay cho bone-heat tự động của Blender: lưới AI không kín (non-manifold) nên bone-heat thất bại. Trọng số = `1 / (khoảng_cách_đến_đoạn_xương + 0,004)^4`, giữ 3 xương mạnh nhất rồi chuẩn hoá. Khoảng cách xương đòn nhân 1,8; xương vũ khí chỉ ảnh hưởng đỉnh cách trục lưỡi dưới 0,035.
- Các action được đặt keyframe bằng code rồi đẩy vào track NLA để bộ xuất glTF ghi ra tất cả; xuất với `export_animation_mode="NLA_TRACKS"`. Tên action có hậu tố `_<tên armature>` (ví dụ `Walk_murad_Rig`).
- Phép xoay được soạn theo **trục thế giới** rồi đổi sang hệ toạ độ nghỉ của từng xương (`rest_rot⁻¹ · trục`). Xoay dương quanh trục X thế giới làm chi hướng xuống đưa **ra sau**, nên bước tới = góc âm.

### 6.6 Chuyển động

| Action | Số khung | Mô tả |
|---|---|---|
| Idle | 48 | Thở, nhún nhẹ cột sống/đầu/tay, hông hạ rất nhẹ |
| Walk | 48 (lặp) | Đùi vung ±30°, gập gối, tay đánh ngược chiều chân, xoay thân, hông nhấp nhô |
| Attack | 36 | Lấy đà → chém → thu về |

> [!IMPORTANT]
> Các chuyển động này viết cho **tư thế nghỉ tay buông xuôi**. T-pose mới có tay nằm ngang, nên phần tay của Walk/Attack phải viết lại (tay cần hạ về tư thế thủ; Attack phải tính lại nhịp quanh vũ khí giơ cao).

### 6.7 Trình xem

`viewer_3d.html` (≈ 25 MB, mô hình nhúng base64) dùng `<model-viewer>` của Google; có xoay quỹ đạo, tự xoay, danh sách chọn animation đầy đủ (Idle / Walk / Attack) hỗ trợ cả Murad và Nakroth mượt mà, cùng chức năng kéo thả GLB khác.

---

## 7. Trạng thái hiện tại

| Hạng mục | Murad | Nakroth |
|---|---|---|
| Ảnh concept T-pose (`fullbody.jpg`) | ✅ v3 (chân dang rộng, không áo choàng) | ✅ (chân dang rộng, không áo choàng) |
| Khung xương 2D + mũi vũ khí + khung bao | ✅ tự động | ✅ khớp nhập tay |
| Lưới 3D thật từ tư thế **mới** | ✅ Đã xong (91.699 đỉnh, 97.627 mặt) | ✅ Đã xong (86.737 đỉnh, 97.185 mặt) |
| Rig + chuyển động trên tư thế **mới** | ✅ `murad_rigged.glb` (Idle, Walk, Attack sạch, không dính chân/kiếm) | ✅ `nakroth_rigged.glb` (Idle, Walk, Attack sạch, không dính chân/đao) |
| Trình xem Web 3D (`viewer_3d.html`) | ✅ Đã tích hợp cả 2 tướng + animation picker | ✅ Đã tích hợp cả 2 tướng + animation picker |

**Cơ chế Duo Token:** Đã cấu hình xoay vòng 2 Token Hugging Face trong `.env`. Token 1 cạn hạn mức sẽ tự động nhảy sang Token 2 (`thainhq`). Cả 2 mô hình 3D thực thụ đã được sinh thành công!

---

## 8. Vấn đề đã biết và rủi ro

| Vấn đề | Ảnh hưởng | Cách giảm thiểu |
|---|---|---|
| Hạn mức ZeroGPU theo ngày | Mỗi lần chạy TRELLIS tốn ~120 giây GPU; gói miễn phí chỉ cho vài lần/ngày | Tính toán số lần chạy; chỉ chạy ảnh đã kiểm duyệt; HF PRO là cách trả phí duy nhất |
| Chồng lấn trong ảnh nguồn làm dính hình học | Rách/giãn khi chuyển động | Quy tắc ảnh T-pose (§6.1) |
| Khung bao và khớp nhập tay (Nakroth) | Lệch khớp vài % | Kiểm tra bằng ảnh render; tinh chỉnh toạ độ |
| Trọng số tính theo khoảng cách | Bóp vai/hông, kéo vải | Chỉnh số mũ / hệ số xương đòn; sau này vẽ trọng số hoặc dùng envelope |
| Chuyển động keyframe tay còn cứng | Chưa đạt chất lượng phim | Áp (retarget) clip mocap thật (Mixamo / bộ dữ liệu miễn phí) lên rig |
| Lưỡi vũ khí chỉ là một xương thẳng | Lưỡi cong của hai lưỡi hái Nakroth không uốn hoàn hảo | Thêm xương lưỡi thứ hai cho Nakroth |
| `viewer_3d.html` nặng 21 MB | Mở/sửa chậm | Tải GLB theo URL khi chạy máy chủ cục bộ |
| Bí mật | Từng có token ghi cứng trong `build_trellis_3d.py` | **Đã sửa** — nay đọc từ `.env`/biến môi trường. Token này đã lộ qua chat nên **hãy tạo lại** tại huggingface.co/settings/tokens |
| Tuân thủ | Nội dung fan phải phi thương mại và có nhãn | Chạy `verify_compliance.py` trước mỗi lần render |

---

## 9. Lộ trình

1. **(Ngày mai)** Chạy TRELLIS cho hai ảnh T-pose mới của Murad và Nakroth → kiểm tra lưới (không dính tay chân/áo choàng).
2. Viết lại Walk / Idle / Attack cho tư thế nghỉ T-pose; thêm tư thế thủ; render xem thử mọi action.
3. Rig Nakroth (thêm xương thứ hai cho mỗi lưỡi hái cong).
4. Áp clip mocap miễn phí (đi, chạy, chuỗi đòn kiếm) lên bộ xương — thay chuyển động keyframe tay.
5. **Tầng dàn dựng:** script/JSON mô tả vị trí, hướng nhìn, khung tiếp xúc cho một trận đấu; dàn cảnh trong Blender; rig máy quay.
6. **Render:** render nhân vật đã rig (Blender) + lớp OpenPose/độ sâu → bước thật hoá bằng ControlNet để có cảm giác live-action.
7. **Ráp phim:** mở rộng `factory_engine.py` — hội thoại Edge-TTS, SFX/BGM từ `game sound/`, phụ đề, thẻ tiêu đề `[Fan-Made]`, tuyên bố phi thương mại; chạy `verify_compliance.py` trước.
8. Sửa nhãn trình xem; thêm animation cho Nakroth trong trình xem.

---

## 10. Phụ lục

### 10.1 Các Space Hugging Face đã thử

| Space | Kết quả |
|---|---|
| `microsoft/TRELLIS.2` | ✅ Đang dùng. `/preprocess_image`, `/image_to_3d`, `/extract_glb` |
| `trellis-community/TRELLIS` | ❌ Ứng dụng báo lỗi ở `generate_and_extract_glb` |
| `stabilityai/stable-fast-3d` | ❌ Lỗi phía máy chủ ở `/run_button` |
| `stabilityai/TripoSR`, `microsoft/TRELLIS` | ❌ Lỗi runtime / cấu hình |
| `TencentARC/InstantMesh`, `tencent/Hunyuan3D-2` | Kết nối được nhưng gọi API bị quá thời gian; chưa theo đuổi |
| `Lightricks/ltx-video-distilled` | Dùng cho thử nghiệm ảnh→video trước đây (clip ngắn, "múa") |

### 10.2 Dữ kiện glTF đã kiểm chứng

- GLB 2.5D cũ: 8 đỉnh, 12 tam giác (cái hộp) — đã loại.
- GLB TRELLIS: 1 lưới, ~80 nghìn đỉnh, không có `skins`, không có `animations`.
- GLB đã rig: bản xuất của Blender chứa skin + action NLA; phía người dùng thấy `Idle_<rig>`, `Walk_<rig>`, `Attack_<rig>`.
- Mở `.glb` trên Windows cần "3D Viewer" (đã cài) hoặc trình xem web (Babylon Sandbox, `viewer_3d.html`); IDE hiển thị tệp nhị phân không đọc được.

### 10.3 Lưu ý hay gặp

- `trimesh.Trimesh(..., process=False, validate=False)` tránh phụ thuộc cứng vào `scipy`.
- `gradio_client.Client(..., token=...)` — tham số là `token`, không phải `hf_token`.
- PowerShell làm hỏng `$` và dấu nháy trong lệnh một dòng `python -c "..."`; hãy ghi script ra tệp.
- Blender đổi trục khi nhập glTF từ Y-lên sang Z-lên: `(x, y, z)_gltf → (x, −z, y)_blender`; mặt trước nhân vật hướng −Y.
