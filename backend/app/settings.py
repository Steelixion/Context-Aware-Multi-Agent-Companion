"""Loads config/companion.toml (or the file named by DC_CONFIG).

Plain dicts on purpose: the vision process receives the settings through multiprocessing, and the
pure drowsiness classes take only the section they need, so tests can pass small dicts.
"""
from __future__ import annotations

import os
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PATH = ROOT / "config" / "companion.toml"
REQUIRED = ("tcn", "vision", "ui", "calibration", "readiness", "gate", "agent", "safety_layer", "tts", "llm", "budget")


def resolve(path: str | Path) -> Path:
    """A config path relative to the repository root (absolute paths are kept)."""
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def load(path: str | Path | None = None) -> dict:
    p = Path(path or os.getenv("DC_CONFIG") or DEFAULT_PATH)
    with open(p, "rb") as fh:
        cfg = tomllib.load(fh)
    missing = [s for s in REQUIRED if s not in cfg]
    if missing:
        raise ValueError(f"{p}: missing section(s) {', '.join(missing)}")
    cfg["_path"] = str(p)
    return cfg
