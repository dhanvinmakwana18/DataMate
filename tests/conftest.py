"""Root pytest configuration.

Adds ``backend/`` to ``sys.path`` so backend tests can import modules
using their short package names (e.g. ``from api.main import app``,
``from core.container import ApplicationContainer``).
"""

import sys
from pathlib import Path

_BACKEND_DIR = Path(__file__).resolve().parent.parent / "backend"
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))
