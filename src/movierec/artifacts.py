"""Layout of an exported model directory, shared by `export` and `inference`."""

from pathlib import Path

SIGNATURE = "serving_default"
METADATA_FILE = "metadata.json"

SCANN_DIR = Path("retrieval/scann")
BRUTE_DIR = Path("retrieval/brute")
RANKING_DIR = Path("ranking/pointwise")
