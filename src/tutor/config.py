from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]  # .../adaptive-tutor (src/tutor/config.py -> up 3)
CONFIG_PATH = ROOT / "configs" / "config.yaml"


def load_config(path=CONFIG_PATH):
    """Load config.yaml and turn every path under `paths` into an absolute Path."""
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["paths"] = {k: ROOT / v for k, v in cfg["paths"].items()}
    return cfg
