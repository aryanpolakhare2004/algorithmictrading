"""Loads config/settings.yaml into a plain dict, resolved relative to the repo root."""

from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
SETTINGS_PATH = REPO_ROOT / "config" / "settings.yaml"


def load_settings(path: Path = SETTINGS_PATH) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        settings = yaml.safe_load(f)
    settings["cache_dir"] = str(REPO_ROOT / settings["cache_dir"])
    settings["paper_state_path"] = str(REPO_ROOT / settings["paper_state_path"])
    settings["report_dir"] = str(REPO_ROOT / settings["report_dir"])
    return settings
