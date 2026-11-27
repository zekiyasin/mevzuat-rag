"""Text -> vector with BAAI/bge-m3, run locally.

Why bge-m3: multilingual with strong Turkish retrieval quality, open weights
(no API cost, no data leaves the machine), 8k-token window, 1024-dim vectors.
bge-m3 needs no query prefix (unlike e5's "query: "/"passage: ").
"""

from functools import lru_cache

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

MODEL_NAME = "BAAI/bge-m3"


@lru_cache(maxsize=1)
def model() -> SentenceTransformer:
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    m = SentenceTransformer(MODEL_NAME, device=device)
    m.max_seq_length = 1024  # our chunks are < 1.7k chars; a shorter window is faster
    return m


def embed(texts: list[str], batch_size: int = 16, progress: bool = False) -> np.ndarray:
    # normalize -> unit vectors, so cosine similarity == dot product
    return model().encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=progress,
        convert_to_numpy=True,
    )


def embed_query(query: str) -> np.ndarray:
    return embed([query])[0]
