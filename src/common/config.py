# A typed loader so every future module resolves paths relative to the workspace root cleanly

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_config(config_path: Path | str | None = None) -> dict[str, Any]:
    path = Path(config_path) if config_path else PROJECT_ROOT / "configs" / "config.yaml"
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # Resolve configured paths relative to PROJECT_ROOT
    resolved_paths = {}
    for key, rel_path in cfg.get("paths", {}).items():
        p = Path(rel_path)
        resolved_paths[key] = str(p if p.is_absolute() else (PROJECT_ROOT / p))
    cfg["resolved_paths"] = resolved_paths
    return cfg