"""Note -> 384 numbers with a small transformer encoder (sentence-transformers, CPU).

The encoder runs in its own process: on macOS, PyTorch and xgboost each load their own OpenMP library, and a process
that uses both crashes (exit 139), whichever loads first.
"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

EMBED_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"


def embed_texts(texts: list[str], cache: Path) -> np.ndarray:
    """One vector per text. Computed once in a separate process, then read from cache."""
    # shortcut: the cache is trusted if its length matches; delete it after changing the notes or the sample.
    if cache.exists() and len(vectors := np.load(cache)) == len(texts):
        return vectors
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "texts.json"
        src.write_text(json.dumps(texts))
        subprocess.run([sys.executable, "-m", "copilot.embed", str(src), str(cache)], check=True)
    return np.load(cache)


if __name__ == "__main__":  # the separate process: python -m copilot.embed texts.json out.npy
    from sentence_transformers import SentenceTransformer

    texts = json.loads(Path(sys.argv[1]).read_text())
    model = SentenceTransformer(EMBED_MODEL, device="cpu")
    np.save(sys.argv[2], model.encode(texts, batch_size=64, show_progress_bar=True))
