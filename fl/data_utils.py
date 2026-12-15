from __future__ import annotations

from pathlib import Path


def resolve_dataset_dir(data_root: Path, dataset_name: str) -> Path:
    """Find dataset directory case-insensitively (e.g. data/Abilene vs data/ABILENE on Linux)."""
    data_root = Path(data_root)
    for candidate in (dataset_name, dataset_name.upper(), dataset_name.lower(), dataset_name.capitalize()):
        path = data_root / candidate
        if path.is_dir():
            return path

    if data_root.is_dir():
        for child in data_root.iterdir():
            if child.is_dir() and child.name.lower() == dataset_name.lower():
                return child

    return data_root / dataset_name.upper()
