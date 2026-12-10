#!/usr/bin/env python3
"""Entrypoint for factory916 (9:16 Vertical AOV Lore AI Shorts)."""
import sys
from pathlib import Path

FACTORY_ROOT = Path(__file__).resolve().parent.parent
ENGINE_DIR = FACTORY_ROOT.parent / "03_ENGINE"
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

from cli import main_for_factory

if __name__ == "__main__":
    main_for_factory(FACTORY_ROOT)
