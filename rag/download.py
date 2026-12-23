"""One-time downloads, so a fresh clone can reproduce the setup.

    .venv/bin/python -m rag.download

Fetches the two Hugging Face models (safetensors weights + tokenizer/config only, no ONNX/TF copies)
and the BEIR SciFact zip into data/scifact/. Re-running skips what already exists.
"""
from __future__ import annotations

import sys
import urllib.request
import zipfile
from pathlib import Path

from rag.paths import DATA_DIR, EMBED_DIR, EMBED_MODEL, RERANK_DIR, RERANK_MODEL, ROOT

SCIFACT_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
WEIGHT_FILES = [
    "config*.json", "modules.json", "sentence_bert_config.json", "special_tokens_map.json",
    "tokenizer*.json", "vocab.txt", "model.safetensors", "1_Pooling/config.json",
]


def fetch_models() -> None:
    from huggingface_hub import snapshot_download

    for repo, target in [(EMBED_MODEL, EMBED_DIR), (RERANK_MODEL, RERANK_DIR)]:
        snapshot_download(repo_id=repo, local_dir=str(target), allow_patterns=WEIGHT_FILES)
        print("model ready:", target)


def fetch_scifact() -> None:
    if (DATA_DIR / "corpus.jsonl").exists():
        print("SciFact already present:", DATA_DIR)
        return
    tmp = ROOT / "data" / "scifact.zip"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(SCIFACT_URL, tmp)
    with zipfile.ZipFile(tmp) as zf:
        for name in zf.namelist():  # the archive is untrusted: refuse absolute or escaping paths
            if name.startswith("/") or ".." in Path(name).parts:
                raise SystemExit(f"unsafe path in archive: {name}")
        zf.extractall(ROOT / "data")
    tmp.unlink()
    print("SciFact ready:", DATA_DIR)


if __name__ == "__main__":
    fetch_scifact()
    fetch_models()
    sys.exit(0)
