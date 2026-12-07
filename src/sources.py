"""Read sources.json: the categories and where their photos come from."""

import json
from pathlib import Path

SOURCES = Path(__file__).resolve().parent.parent / "sources.json"


def load_categories():
    """Return {category: {"food101": [...], "food101_n": int, "web": {...}}}."""
    with open(SOURCES, encoding="utf-8") as f:
        return json.load(f)["categories"]
