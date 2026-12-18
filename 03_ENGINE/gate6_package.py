"""Gate 6 — Production Packaging (`03_ENGINE/gate6_package.py`).

ONLY runs when Gate 5 passes 8/8 (including valid human signoff).
Exports:
  - Production Master MP4 + copy in 06_RENDERED_VIDEOS/ (or 06_RENDERED_SHORTS/)
  - Clean Vietnamese .srt subtitles
  - 1280x720 YouTube Thumbnail (high contrast, 2-5 words, avoids bottom-right timestamp corner)
  - PUBLISH_PACKAGE_<EP>.md (titles, description, YouTube chapters, AI disclosure, non-commercial disclaimer)
  - release_manifest_gate6.json (SHA-256 checksums)
"""
from __future__ import annotations

import shutil
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from core import Episode, GateError, find_font, rel, save_json, sha256_file
from gate5_qa import run_gate5


def _fmt_srt(sec: float) -> str:
    ms = int(round(sec * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _fmt_ch(sec: float) -> str:
    s = int(round(sec))
    m, s = divmod(s, 60)
    return f"{m:02d}:{s:02d}"


def _build_srt(ep: Episode, out_srt: Path) -> None:
    blocks = []
    idx = 1
    for sc in ep.data["scenes"]:
        for ln in sc.get("lines", []):
            st = float(ln["start"])
            en = st + float(ln["duration"]) + 0.12
            blocks.append(f"{idx}\n{_fmt_srt(st)} --> {_fmt_srt(en)}\n{ln['text']}\n")
            idx += 1
    out_srt.write_text("\n".join(blocks), encoding="utf-8")


def _build_thumbnail(ep: Episode, out_jpg: Path) -> None:
    pub = ep.data.get("publish", {})
    ch = {**ep.channel["channel"], **(ep.data.get("branding") or {})}
    is_vert = int(ep.channel["canvas"]["height"]) > int(ep.channel["canvas"]["width"])
    src_img = ep.resolve_path(pub.get("thumbnail_source", ep.data["scenes"][1]["image"]))
    bgr = cv2.imread(str(src_img))
    tw, th = (1080, 1920) if is_vert else (1280, 720)
    ih, iw = bgr.shape[:2]
    sc = max(tw / iw, th / ih)
    r = cv2.resize(bgr, (int(round(iw * sc)), int(round(ih * sc))), interpolation=cv2.INTER_LANCZOS4)
    x0, y0 = (r.shape[1] - tw) // 2, (r.shape[0] - th) // 2
    crop = r[y0 : y0 + th, x0 : x0 + tw]

    f = np.clip((crop.astype(np.float32) - 128.0) * 1.12 + 128.0, 0, 255)
    if is_vert:
        # Subtle top & lower-middle dark gradient for crisp vertical cover readability
        yg_top = np.clip((0.26 - np.linspace(0.0, 1.0, th, dtype=np.float32)) / 0.26, 0.0, 1.0)[:, None, None]
        yg_bot = np.clip((np.linspace(0.0, 1.0, th, dtype=np.float32) - 0.56) / 0.36, 0.0, 1.0)[:, None, None]
        f = f * (1.0 - 0.45 * yg_top - 0.62 * yg_bot)
    else:
        xg = np.clip((0.68 - np.linspace(0.0, 1.0, tw, dtype=np.float32)) / 0.68, 0.0, 1.0)[None, :, None]
        yg_bot = np.clip((np.linspace(0.0, 1.0, th, dtype=np.float32) - 0.50) / 0.45, 0.0, 1.0)[:, None, None]
        f = f * (1.0 - 0.52 * yg_bot * (0.45 + 0.55 * xg))

    img = Image.fromarray(cv2.cvtColor(np.clip(f, 0, 255).astype(np.uint8), cv2.COLOR_BGR2RGB)).convert("RGBA")
    lay = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
    dr = ImageDraw.Draw(lay)
    fp = find_font(True)

    # Top-left VCH red badge + series_name ("AOV - BÌNH NGUYÊN KÝ") + Top-right [Fan-Made]
    badge_h = 44 if is_vert else 38
    lf = ImageFont.truetype(fp, round(badge_h * 0.62))
    sf = ImageFont.truetype(fp, round(badge_h * 0.52))
    lt = str(ch.get("logo_text", "VCH"))
    lb = dr.textbbox((0, 0), lt, font=lf)
    lw_t, lh_t = lb[2] - lb[0], lb[3] - lb[1]
    bw = lw_t + round(badge_h * 0.90)
    mx, my = (42, 48) if is_vert else (38, 32)
    logo_rgb = tuple(ch.get("logo_color_rgb", [214, 30, 38]))
    dr.rounded_rectangle((mx, my, mx + bw, my + badge_h), radius=9, fill=(*logo_rgb, 235))
    dr.text((mx + (bw - lw_t) / 2 - lb[0], my + (badge_h - lh_t) / 2 - lb[1]), lt, font=lf, fill=(255, 255, 255, 255))
    dr.text((mx + bw + 14, my + badge_h / 2), str(ch.get("series_name", "AOV - BÌNH NGUYÊN KÝ")), font=sf, anchor="lm",
            fill=(255, 255, 255, 240), stroke_width=2, stroke_fill=(0, 0, 0, 180))
    acc_raw = ep.data.get("theme_accent_rgb", [115, 255, 175])
    acc_bright = (min(255, int(acc_raw[0]) + 25), min(255, int(acc_raw[1]) + 35), min(255, int(acc_raw[2]) + 30))
    tag_f = ImageFont.truetype(fp, round(badge_h * 0.48))
    dr.text((tw - mx, my + badge_h / 2), str(ch.get("tag", "[Fan-Made]")), font=tag_f, anchor="rm",
            fill=(*acc_bright, 235), stroke_width=2, stroke_fill=(0, 0, 0, 180))

    lines = pub.get("thumbnail_lines", ["ĐỪNG CHỌC", "VÀO RỪNG"])
    kicker = pub.get("thumbnail_kicker", f"{ch.get('name', 'VẠN CHUYỆN')} · {ch.get('series_name', 'AOV - BÌNH NGUYÊN KÝ')}")
    if is_vert:
        font_sub = ImageFont.truetype(fp, 30)
        y_cursor = 1140
        max_line_w = tw - 96
        for i, txt in enumerate(lines):
            fsize = 92
            font_big = ImageFont.truetype(fp, fsize)
            while fsize > 48:
                bb = dr.textbbox((0, 0), txt, font=font_big, stroke_width=6)
                if bb[2] - bb[0] <= max_line_w:
                    break
                fsize -= 4
                font_big = ImageFont.truetype(fp, fsize)
            col = (255, 255, 255, 255) if i == 0 else (*acc_bright, 255)
            dr.text((tw // 2 + 4, y_cursor + 5), txt, font=font_big, anchor="mm", fill=(0, 0, 0, 230))
            dr.text((tw // 2, y_cursor), txt, font=font_big, anchor="mm", fill=col, stroke_width=6, stroke_fill=(6, 12, 10, 255))
            y_cursor += 110
        dr.text((tw // 2, y_cursor + 18), kicker, font=font_sub, anchor="mm", fill=(255, 224, 135, 245), stroke_width=3, stroke_fill=(8, 12, 10, 240))
    else:
        font_sub = ImageFont.truetype(fp, 24)
        max_line_w = int(tw * 0.68)
        y_cursor = 485 if len(lines) <= 2 else 435
        for i, txt in enumerate(lines):
            fsize = 64
            font_big = ImageFont.truetype(fp, fsize)
            while fsize > 38:
                bb = dr.textbbox((0, 0), txt, font=font_big, stroke_width=5)
                if bb[2] - bb[0] <= max_line_w:
                    break
                fsize -= 4
                font_big = ImageFont.truetype(fp, fsize)
            col = (255, 255, 255, 255) if i == 0 else (*acc_bright, 255)
            dr.text((44, y_cursor + 4), txt, font=font_big, fill=(0, 0, 0, 225))
            dr.text((40, y_cursor), txt, font=font_big, fill=col, stroke_width=5, stroke_fill=(6, 12, 10, 255))
            y_cursor += fsize + 14
        dr.text((42, y_cursor + 12), kicker, font=font_sub, fill=(255, 226, 145, 245), stroke_width=3, stroke_fill=(8, 12, 10, 240))

    final = Image.alpha_composite(img, lay).convert("RGB")
    final.save(str(out_jpg), quality=94)


def run_gate6(ep: Episode) -> dict[str, Any]:
    g5 = run_gate5(ep, skip_render=True)
    if g5["status"] != "PASS_READY_FOR_GATE6":
        raise GateError(f"Gate 6 BLOCKED: Gate 5 status is {g5['status']}. Run `signoff` after reviewing Staging first!")

    ep.prod_dir.mkdir(parents=True, exist_ok=True)
    ep.rendered_out_dir.mkdir(parents=True, exist_ok=True)

    is_vert = int(ep.channel["canvas"]["height"]) > int(ep.channel["canvas"]["width"])
    master_name = f"{ep.ep_id}_{ep.slug}_FanMade.mp4"
    prod_mp4 = ep.prod_dir / master_name
    out_mp4 = ep.rendered_out_dir / master_name
    srt_path = ep.prod_dir / f"{ep.ep_id}_{ep.slug}.srt"
    thumb_path = ep.prod_dir / (f"{ep.ep_id}_cover_1080x1920.jpg" if is_vert else f"{ep.ep_id}_thumbnail_1280x720.jpg")
    pkg_md = ep.prod_dir / f"PUBLISH_PACKAGE_{ep.ep_id}.md"

    shutil.copy2(ep.staging_mp4, prod_mp4)
    shutil.copy2(ep.staging_mp4, out_mp4)
    _build_srt(ep, srt_path)
    _build_thumbnail(ep, thumb_path)

    # Build YouTube Chapters from act transitions
    chapters, seen_acts = [], set()
    for sc in ep.data["scenes"]:
        act = sc.get("act", sc["id"])
        if act not in seen_acts and sc.get("beat_type") != "ending":
            seen_acts.add(act)
            chapters.append(f"{_fmt_ch(float(sc['start']))} {act}")

    pub_cfg = ep.channel["publish"]
    ep_pub = ep.data.get("publish", {})
    alt_titles = ep_pub.get("alt_titles", [ep.data["title"]])
    pinned = ep_pub.get("pinned_comment", "Theo bạn, ai là kẻ đứng sau mảnh ấn ký Vực Hỗn Mang? Bình luận tên vị tướng bạn muốn xem ở tập tiếp theo!")
    hashtags = " ".join(pub_cfg["default_hashtags"])

    ch = {**ep.channel["channel"], **(ep.data.get("branding") or {})}
    plat_label = "TIKTOK / SHORTS / REELS (9:16)" if is_vert else "YOUTUBE (16:9)"
    cover_label = "Ảnh bìa dọc 1080×1920" if is_vert else "Thumbnail 1280×720"
    pkg_text = f"""# GÓI XUẤT BẢN {plat_label} — {ch.get('name', 'VẠN CHUYỆN')} · {ch.get('series_name', 'AOV - BÌNH NGUYÊN KÝ')} ({ep.ep_id})
- **Master MP4:** `{rel(out_mp4)}`
- **{cover_label}:** `{rel(thumb_path)}`
- **Phụ đề SRT:** `{rel(srt_path)}`

## 1. Phương án Tiêu đề (Bắt buộc nhãn `[Fan-Made]`)
""" + "\n".join(f"- **PA {i+1}:** `{t}`" for i, t in enumerate(alt_titles)) + f"""

## 2. Mô tả / Caption (Copy trực tiếp)
```text
{ep_pub.get('summary', ep.data['title'])}

⏱️ Mốc thời gian (Chapters):
{chr(10).join(chapters)}

{pub_cfg['ai_disclosure']}

{pub_cfg['disclaimer_vi']}

{hashtags}
```

## 3. Bình luận ghim (Kéo tương tác vũ trụ AOV)
> {pinned}

## 4. Checklist Khai Báo Nền Tảng Trước Khi Đăng
- [x] Watermark chuẩn hệ sinh thái **`VCH` · `AOV - BÌNH NGUYÊN KÝ` · `VẠN CHUYỆN`** + nhãn **`[Fan-Made]`**
- [x] Đã công khai cam kết **`[AOV Fan-Made · Dựa trên & Phóng tác]`** trên Outro Card & Mô tả xuất bản
- [x] 100% âm thanh sạch bản quyền (BGM tự tổng hợp + SFX Mixkit + Gemini TTS)
- [ ] Bật cờ **"Nội dung do AI tạo / chỉnh sửa (AI-generated content)"** trên TikTok / YouTube Studio / Meta Reels
"""
    pkg_md.write_text(pkg_text, encoding="utf-8")

    manifest = {
        "episode_id": ep.ep_id,
        "packaged_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "title": ep.data["title"],
        "files": {
            "production_mp4": {"path": rel(prod_mp4), "sha256": sha256_file(prod_mp4)},
            "rendered_mp4": {"path": rel(out_mp4), "sha256": sha256_file(out_mp4)},
            "srt": {"path": rel(srt_path), "sha256": sha256_file(srt_path)},
            "thumbnail": {"path": rel(thumb_path), "sha256": sha256_file(thumb_path)},
            "publish_package": {"path": rel(pkg_md), "sha256": sha256_file(pkg_md)},
        },
    }
    save_json(ep.prod_dir / "release_manifest_gate6.json", manifest)
    print(f"[Gate 6 OK] Production packaged -> {rel(out_mp4)}")
    print(f"            Thumbnail -> {rel(thumb_path)}")
    print(f"            Publish Package -> {rel(pkg_md)}")
    return manifest
