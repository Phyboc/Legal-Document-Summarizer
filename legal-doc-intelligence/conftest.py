"""Put the package root on ``sys.path`` when pytest runs from a clean checkout.

The suite is run both as ``python -m pytest legal-doc-intelligence/tests`` from
the repository root and as ``python -m pytest tests`` from this directory. pytest
adds the test file's own directory to ``sys.path``, not this package root, so the
``from src...`` imports in the tests would otherwise need either an editable
install or a ``sys.path`` insert at the top of every test module.
"""
import sys
from pathlib import Path

_PKG_ROOT = Path(__file__).resolve().parent
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))
