"""Head-Tracked High-Res Keyframe Face-Lock Engine (`03_ENGINE/face_lock.py`).

Eliminates 16x VAE small-face melting on medium/wide AI Video I2V shots by tracking
the character's head/upper-body anchor across frames and seamlessly Lab-color-blending
the razor-sharp 1080p keyframe face onto every animated frame + generating a zoomed
4-frame Face QC inspection sheet.
"""
from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np

from core import Episode


def _fit_cover(bgr: np.ndarray, w: int, h: int) -> np.ndarray:
    ih, iw = bgr.shape[:2]
    scale = max(w / iw, h / ih)
    nw, nh = int(round(iw * scale)), int(round(ih * scale))
    r = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LANCZOS4)
    x0, y0 = (nw - w) // 2, (nh - h) // 2
    return r[y0 : y0 + h, x0 : x0 + w]


def _smooth_1d(arr: np.ndarray, sigma: float = 2.5) -> np.ndarray:
    k = int(sigma * 3) * 2 + 1
    xs = np.arange(k) - k // 2
    kern = np.exp(-0.5 * (xs / sigma) ** 2)
    kern /= kern.sum()
    return np.convolve(np.pad(arr, k // 2, mode="edge"), kern, mode="valid")


def _match_lab(src_bgr: np.ndarray, dst_bgr: np.ndarray, mask01: np.ndarray) -> np.ndarray:
    ring = (mask01 > 0.10) & (mask01 < 0.85)
    if ring.sum() < 40:
        ring = mask01 > 0.3
    s_lab = cv2.cvtColor(src_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    d_lab = cv2.cvtColor(dst_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    out = s_lab.copy()
    for ch in range(3):
        sm, ss = s_lab[:, :, ch][ring].mean(), s_lab[:, :, ch][ring].std() + 1e-4
        dm, ds = d_lab[:, :, ch][ring].mean(), d_lab[:, :, ch][ring].std() + 1e-4
        ratio = np.clip(ds / ss, 0.82, 1.22)
        out[:, :, ch] = (s_lab[:, :, ch] - sm) * (0.45 + 0.55 * ratio) + (0.35 * sm + 0.65 * dm)
    return cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


def run_facelock(ep: Episode, only_scene: str | None = None) -> Path | None:
    W = int(ep.channel["canvas"]["width"])
    H = int(ep.channel["canvas"]["height"])
    fps = float(ep.channel["canvas"]["fps"])
    out_dir = ep.draft_dir / "assets" / "i2v_facelock"
    out_dir.mkdir(parents=True, exist_ok=True)
    ep.staging_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for sc in ep.data["scenes"]:
        fl = sc.get("face_lock")
        if not fl:
            continue
        sid = sc["id"]
        if only_scene and sid != only_scene:
            continue
        kf_path = ep.resolve_path(sc["image"])
        raw_vid = ep.draft_dir / "assets" / "i2v" / f"{sid}.mp4"
        if not raw_vid.exists():
            print(f"  [SKIP] {sid}: raw I2V not found at {raw_vid}")
            continue

        kf = _fit_cover(cv2.imread(str(kf_path)), W, H)
        cap = cv2.VideoCapture(str(raw_vid))
        max_f = int(fl.get("max_frame", 999))
        skip_set = set(int(x) for x in fl.get("skip_frames", []))
        frames = []
        raw_idx = 0
        while raw_idx < max_f:
            ok, fr = cap.read()
            if not ok:
                break
            if raw_idx not in skip_set:
                frames.append(_fit_cover(fr, W, H))
            raw_idx += 1
        cap.release()

        face_specs = [{"label": sid, "ellipse": fl["ellipse"], "track_box": fl["track_box"]}]
        for ex in fl.get("extra_faces", []):
            face_specs.append({"label": f"{sid}_{ex.get('label', 'bg')}", "ellipse": ex["ellipse"], "track_box": ex["track_box"]})

        tracks = []
        for fs in face_specs:
            cx, cy, rx, ry = fs["ellipse"]
            bx1, by1, bx2, by2 = fs["track_box"]
            tx1, ty1, tx2, ty2 = int(bx1 * W), int(by1 * H), int(bx2 * W), int(by2 * H)
            ref_gray = cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY)
            tmpl = ref_gray[ty1:ty2, tx1:tx2]
            th, tw = tmpl.shape[:2]

            dxs = np.zeros(len(frames), dtype=np.float32)
            dys = np.zeros(len(frames), dtype=np.float32)
            scs = np.ones(len(frames), dtype=np.float32)
            cur_x, cur_y, cur_s = float(tx1), float(ty1), 1.0
            pad = 95
            c0x, c0y = tx1 + tw * 0.5, ty1 + th * 0.5

            min_corr = float(fl.get("min_corr", 0.55))
            for i in range(1, len(frames)):
                g = cv2.cvtColor(frames[i], cv2.COLOR_BGR2GRAY)
                sx1, sy1 = max(0, int(cur_x - pad)), max(0, int(cur_y - pad))
                sx2, sy2 = min(W, int(cur_x + tw * cur_s + pad)), min(H, int(cur_y + th * cur_s + pad))
                search = g[sy1:sy2, sx1:sx2]
                best_val, best_x, best_y, best_s = -1.0, cur_x, cur_y, cur_s
                for ds in (-0.04, -0.02, 0.0, 0.02, 0.04):
                    cand_s = float(np.clip(cur_s + ds, 0.78, 1.25))
                    cw, ch = max(16, int(round(tw * cand_s))), max(16, int(round(th * cand_s)))
                    if cw >= search.shape[1] or ch >= search.shape[0]:
                        continue
                    res = cv2.matchTemplate(search, cv2.resize(tmpl, (cw, ch), interpolation=cv2.INTER_AREA), cv2.TM_CCOEFF_NORMED)
                    _, mval, _, mloc = cv2.minMaxLoc(res)
                    if mval > best_val:
                        best_val, best_x, best_y, best_s = mval, sx1 + mloc[0], sy1 + mloc[1], cand_s
                if best_val >= min_corr:
                    cur_x, cur_y, cur_s = best_x, best_y, best_s
                dxs[i] = (cur_x + tw * cur_s * 0.5) - c0x
                dys[i] = (cur_y + th * cur_s * 0.5) - c0y
                scs[i] = cur_s

            dxs, dys, scs = _smooth_1d(dxs, 2.5), _smooth_1d(dys, 2.5), _smooth_1d(scs, 3.0)
            fcx, fcy, frx, fry = cx * W, cy * H, rx * W, ry * H
            mask_kf = np.zeros((H, W), dtype=np.float32)
            cv2.ellipse(mask_kf, (int(fcx), int(fcy)), (int(frx), int(fry)), 0, 0, 360, 1.0, -1)
            k_blur = max(15, int(frx * 0.36) | 1)
            mask_kf = np.clip(cv2.GaussianBlur(mask_kf, (k_blur, k_blur), 0) * 1.12, 0.0, 1.0)
            tracks.append({"label": fs["label"], "c0x": c0x, "c0y": c0y, "fcx": fcx, "fcy": fcy, "fry": fry, "dxs": dxs, "dys": dys, "scs": scs, "mask_kf": mask_kf, "qc_crops": []})

        out_path = out_dir / f"{sid}.mp4"
        writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
        qc_idxs = [0, len(frames) // 3, (2 * len(frames)) // 3, len(frames) - 1]

        for i, fr in enumerate(frames):
            comp = fr.copy()
            for tr in tracks:
                s, dx, dy = float(tr["scs"][i]), float(tr["dxs"][i]), float(tr["dys"][i])
                c0x, c0y = tr["c0x"], tr["c0y"]
                M = np.array([[s, 0.0, c0x + dx - s * c0x], [0.0, s, c0y + dy - s * c0y]], dtype=np.float32)
                kf_w = cv2.warpAffine(kf, M, (W, H), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT_101)
                m_w = cv2.warpAffine(tr["mask_kf"], M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                kf_cm = _match_lab(kf_w, comp, m_w)
                a = m_w[:, :, None]
                comp = np.clip(kf_cm.astype(np.float32) * a + comp.astype(np.float32) * (1.0 - a), 0, 255).astype(np.uint8)
            writer.write(comp)
            if i in qc_idxs:
                for tr in tracks:
                    rad = int(max(135, tr["fry"] * 2.4))
                    cx_i = int(np.clip(tr["fcx"] + tr["dxs"][i], rad, W - rad))
                    cy_i = int(np.clip(tr["fcy"] + tr["dys"][i], rad, H - rad))
                    crop = cv2.resize(comp[max(0, cy_i - rad) : min(H, cy_i + rad), max(0, cx_i - rad) : min(W, cx_i + rad)], (300, 300), interpolation=cv2.INTER_AREA)
                    cv2.putText(crop, f"{tr['label']} F{i}", (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4)
                    cv2.putText(crop, f"{tr['label']} F{i}", (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (120, 255, 190), 2)
                    tr["qc_crops"].append(crop)

        writer.release()
        for tr in tracks:
            rows.append(np.hstack(tr["qc_crops"]))
            print(f"  [FACE-LOCK OK] {tr['label']} -> {out_path} (dx=[{tr['dxs'].min():.0f},{tr['dxs'].max():.0f}], sc=[{tr['scs'].min():.2f},{tr['scs'].max():.2f}])", flush=True)

    if rows:
        qc_path = ep.staging_dir / "face_qc_sheet.png"
        cv2.imwrite(str(qc_path), np.vstack(rows))
        print(f"[FACE QC SHEET] Saved zoomed 4-frame inspection grid -> {qc_path}")
        return qc_path
    return None
