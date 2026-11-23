"""Paths and defaults shared across neuronlab."""

from __future__ import annotations

import os
from pathlib import Path

DEFAULT_MODEL = os.environ.get("NEURONLAB_MODEL", "mlx-community/Qwen3.5-4B-MLX-8bit")

# How much freed GPU memory MLX may keep for reuse. Its default is larger than a 16 GB machine's free memory, and
# grading allocates many different sizes, so the pile keeps growing until macOS swaps and starts killing processes.
# A small pool costs no measurable speed.
CACHE_LIMIT_GB = float(os.environ.get("NEURONLAB_CACHE_GB", "2"))

# Checkpoints the app offers. Same architecture and base model (Qwen/Qwen3.5-4B), so neuron indices, recipes and
# published norms carry over; each keeps its own screens, sweeps and catalogs. 4-bit is about half the memory and
# faster; 8-bit is closer to the original weights.
MODEL_CHOICES = [
    {"id": "mlx-community/Qwen3.5-4B-MLX-8bit", "label": "Qwen3.5-4B · 8-bit", "size_gb": 5.2},
    {"id": "mlx-community/Qwen3.5-4B-MLX-4bit", "label": "Qwen3.5-4B · 4-bit", "size_gb": 3.1},
]

PACKAGE_DIR = Path(__file__).parent
BUILTIN_RECIPES_DIR = PACKAGE_DIR / "data" / "recipes"
BUILTIN_PACKS_DIR = PACKAGE_DIR / "data" / "packs"
BUILTIN_CORPORA_DIR = PACKAGE_DIR / "data" / "corpora"
# Published per-layer residual medians (from neuronary.org), so doses match other tools exactly.
BUILTIN_NORMS_DIR = PACKAGE_DIR / "data" / "norms"


def home() -> Path:
    """Workspace for user recipes, packs and cached artifacts (override with NEURONLAB_HOME)."""
    path = Path(os.environ.get("NEURONLAB_HOME", Path.home() / ".neuronlab"))
    path.mkdir(parents=True, exist_ok=True)
    return path


def user_recipes_dir() -> Path:
    path = home() / "recipes"
    path.mkdir(parents=True, exist_ok=True)
    return path


def user_packs_dir() -> Path:
    path = home() / "packs"
    path.mkdir(parents=True, exist_ok=True)
    return path


def model_dir(model_id: str) -> Path:
    """Per-model artifact directory (calibration, catalogs, screens, sweeps, atlases)."""
    path = home() / "models" / model_id.replace("/", "__")
    path.mkdir(parents=True, exist_ok=True)
    return path


def _settings_path() -> Path:
    return home() / "settings.json"


def preferred_model() -> str:
    """The model to load: NEURONLAB_MODEL if set, else the one last picked in the app, else the default."""
    import json

    if "NEURONLAB_MODEL" in os.environ:
        return DEFAULT_MODEL
    try:
        return json.loads(_settings_path().read_text()).get("model") or DEFAULT_MODEL
    except (OSError, ValueError):
        return DEFAULT_MODEL


def set_preferred_model(model_id: str) -> None:
    import json

    try:
        settings = json.loads(_settings_path().read_text())
    except (OSError, ValueError):
        settings = {}
    settings["model"] = model_id
    _settings_path().write_text(json.dumps(settings, indent=2))
