"""Shared Core Utilities for AOV AI Cinema Factory (`03_ENGINE/core.py`)."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ENGINE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = ENGINE_DIR.parent
CAST_PATH = PROJECT_ROOT / "02_CAST" / "cast.json"
FFMPEG = str(PROJECT_ROOT / "tools" / "bin" / "ffmpeg")
FFPROBE = str(PROJECT_ROOT / "tools" / "bin" / "ffprobe")
PYTHON_MLX = str(PROJECT_ROOT / "tools" / "venv_video" / "bin" / "python")


class GateError(RuntimeError):
    """Raised when a mandatory gate check fails."""


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT.resolve()))
    except ValueError:
        return str(path)


def find_font(bold: bool = True) -> str:
    candidates = [
        ENGINE_DIR / "fonts" / ("BeVietnamPro-ExtraBold.ttf" if bold else "BeVietnamPro-Black.ttf"),
        Path("/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf"),
        Path("/Library/Fonts/Arial Unicode.ttf"),
    ]
    for c in candidates:
        if c.exists():
            return str(c)
    raise FileNotFoundError("No Vietnamese-capable TTF font found")


@dataclass
class Episode:
    factory_root: Path
    ep_id: str
    channel: dict[str, Any]
    data: dict[str, Any]

    @property
    def draft_dir(self) -> Path:
        return self.factory_root / "materialAndDraft" / self.ep_id

    @property
    def staging_dir(self) -> Path:
        return self.factory_root / "staging" / self.ep_id

    @property
    def prod_dir(self) -> Path:
        return self.factory_root / "production" / self.ep_id

    @property
    def json_path(self) -> Path:
        return self.draft_dir / "episode.json"

    @property
    def tts_dir(self) -> Path:
        return self.draft_dir / "audio" / "tts"

    @property
    def master_audio(self) -> Path:
        return self.draft_dir / "audio" / "master_mix.wav"

    @property
    def slug(self) -> str:
        return self.data.get("slug", self.ep_id)

    @property
    def staging_mp4(self) -> Path:
        return self.staging_dir / f"{self.ep_id}_{self.slug}_staging.mp4"

    @property
    def rendered_out_dir(self) -> Path:
        return PROJECT_ROOT / self.channel["format"]["rendered_dir"]

    def resolve_path(self, rel_or_abs: str) -> Path:
        p = Path(rel_or_abs)
        if p.is_absolute():
            return p
        cand_draft = self.draft_dir / p
        if cand_draft.exists():
            return cand_draft
        return PROJECT_ROOT / p

    def reload(self) -> None:
        self.data = load_json(self.json_path)


def load_episode(factory_root: Path, ep_id: str) -> Episode:
    ch_path = factory_root / "_engine" / "channel_config.json"
    if not ch_path.exists():
        raise GateError(f"Missing channel_config.json at {ch_path}")
    channel = load_json(ch_path)
    ep_json = factory_root / "materialAndDraft" / ep_id / "episode.json"
    if not ep_json.exists():
        raise GateError(f"Missing episode.json at {ep_json}")
    return Episode(factory_root=factory_root, ep_id=ep_id, channel=channel, data=load_json(ep_json))
