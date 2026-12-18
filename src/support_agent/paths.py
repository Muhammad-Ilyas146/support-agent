import os
from pathlib import Path

# The repository's data/ folder by default; set DATA_DIR when the package is installed
# elsewhere (the Docker image sets it to /app/data).
DATA_DIR = Path(os.environ.get("DATA_DIR", Path(__file__).resolve().parents[2] / "data"))
