"""Entry point of the tosviz2d app."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from app import create_app

if __name__ == "__main__":
    create_app().run(debug=True)
