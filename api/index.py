import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from app.server import app  # noqa: E402,F401
