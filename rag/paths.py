"""Project paths. Everything is resolved from this file, so commands work from any cwd."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "scifact"
MODELS_DIR = ROOT / "models"
CACHE_DIR = ROOT / "cache"
RESULTS_DIR = ROOT / "results"

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
EMBED_DIR = MODELS_DIR / "all-MiniLM-L6-v2"
RERANK_DIR = MODELS_DIR / "ms-marco-MiniLM-L6-v2"
