import json
import os
import tempfile
from pathlib import Path
from typing import Any


def write_json_atomic(path: Path | str, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, prefix=f".{path.name}.", suffix=".tmp",
            mode="w", encoding="utf-8", delete=False,
        ) as stream:
            staged = Path(stream.name)
            json.dump(value, stream, indent=2, allow_nan=False)
        os.replace(staged, path)
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)

