"""Level 1 indexing, run once: chunk the 10-K files and embed the chunks (CPU, a few minutes)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from finagent.config import DATA_DIR, RAW_DIR  # noqa: E402
from finagent.ingest import build_chunks  # noqa: E402
from finagent.retriever import CHUNKS_PATH, EMB_PATH, embed  # noqa: E402

chunks = build_chunks(RAW_DIR, DATA_DIR / "manifest.json", CHUNKS_PATH)
kinds = {}
for c in chunks:
    kinds[c["kind"]] = kinds.get(c["kind"], 0) + 1
print(f"{len(chunks)} chunks {kinds}")
np.save(EMB_PATH, embed([c["text"] for c in chunks]))
print(f"embeddings -> {EMB_PATH}")
