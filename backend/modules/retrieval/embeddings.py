"""
Local sentence embeddings for thesis chunks (dense retrieval).

Model: BAAI/bge-small-en-v1.5 (384 dimensions, ~130 MB ONNX file), run with
onnxruntime on the CPU. The thesis text NEVER leaves the computer: the only
network use is a one-time download of the public model files (nothing about
the thesis is sent), after which everything works offline.

How a text becomes a vector:
  1. the tokenizer turns it into word-piece ids (at most 512, longer text is cut;
     a chunk is at most 2000 characters, which fits);
  2. the model outputs one 384-number vector per token;
  3. BGE uses the vector of the first token ([CLS]) as the sentence vector;
  4. the vector is scaled to length 1 (L2 normalisation), so the cosine
     similarity of two texts is simply their dot product.

Queries get BGE's documented instruction prefix for short-query -> passage
search (see the model card). Nothing here is tuned on any evaluation set.

Why onnxruntime directly and not the `fastembed` wrapper: fastembed imports a
native helper (mmh3) for its sparse models at import time, and Windows Smart
App Control blocks that DLL on some machines. We only need the dense model,
which is ~40 lines with onnxruntime + tokenizers (the same libraries fastembed
uses underneath).

Similarity is NOT proof: a high cosine only means "talks about similar things".
"""

import logging
import threading
from pathlib import Path

from backend.config import settings
from backend.shared.safe_logging import describe_exception

logger = logging.getLogger(__name__)

MODEL_REPO = "BAAI/bge-small-en-v1.5"
# Pinned revision: the same files, and therefore the same vectors, on every machine.
MODEL_REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
MODEL_ID = "bge-small-en-v1.5@5c38ec7"          # stored next to every vector
MODEL_FILES = ("onnx/model.onnx", "tokenizer.json")
DIMENSIONS = 384
MAX_TOKENS = 512
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
BATCH_SIZE = 16


class EmbeddingsUnavailable(RuntimeError):
    """The model is switched off, missing and not downloadable, or failed to load."""


def model_dir() -> Path:
    return Path(settings.retrieval_embeddings_model_dir).resolve()


def download_model(target: Path | None = None) -> Path:
    """Fetch the pinned public model files (no thesis data is sent)."""
    from huggingface_hub import hf_hub_download

    target = target or model_dir()
    target.mkdir(parents=True, exist_ok=True)
    for name in MODEL_FILES:
        hf_hub_download(MODEL_REPO, name, revision=MODEL_REVISION, local_dir=target)
    return target


class Embedder:
    def __init__(self, folder: Path):
        import numpy as np
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self._np = np
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.enable_truncation(MAX_TOKENS)
        self.tokenizer.enable_padding()
        options = ort.SessionOptions()
        options.log_severity_level = 3
        self.session = ort.InferenceSession(str(folder / "onnx" / "model.onnx"), options,
                                            providers=["CPUExecutionProvider"])
        self._inputs = {item.name for item in self.session.get_inputs()}
        self._lock = threading.Lock()          # one inference at a time keeps memory flat

    def _embed(self, texts: list[str]):
        np = self._np
        out = []
        for start in range(0, len(texts), BATCH_SIZE):
            encoded = self.tokenizer.encode_batch(texts[start:start + BATCH_SIZE])
            ids = np.array([e.ids for e in encoded], dtype=np.int64)
            feeds = {"input_ids": ids,
                     "attention_mask": np.array([e.attention_mask for e in encoded], dtype=np.int64)}
            if "token_type_ids" in self._inputs:
                feeds["token_type_ids"] = np.zeros_like(ids)
            with self._lock:
                hidden = self.session.run(None, feeds)[0]
            cls = hidden[:, 0, :]
            norms = np.linalg.norm(cls, axis=1, keepdims=True)
            out.append(cls / np.maximum(norms, 1e-12))
        if not out:
            return np.zeros((0, DIMENSIONS), dtype=np.float32)
        return np.vstack(out).astype(np.float32)

    def embed_passages(self, texts: list[str]):
        return self._embed([text if text.strip() else " " for text in texts])

    def embed_query(self, text: str):
        return self._embed([QUERY_PREFIX + text])[0]


_embedder: Embedder | None = None
_failed = False
_load_lock = threading.Lock()


def get_embedder() -> Embedder:
    """The shared model, loaded on first use. Raises EmbeddingsUnavailable."""
    global _embedder, _failed
    if not settings.retrieval_embeddings_enabled:
        raise EmbeddingsUnavailable("switched off (RETRIEVAL_EMBEDDINGS_ENABLED=false)")
    if _embedder is not None:
        return _embedder
    with _load_lock:
        if _embedder is not None:
            return _embedder
        if _failed:
            raise EmbeddingsUnavailable("the model failed to load earlier; restart to retry")
        folder = model_dir()
        try:
            if not all((folder / name).is_file() for name in MODEL_FILES):
                logger.info("Downloading the local embedding model %s (one time, ~130 MB)...", MODEL_REPO)
                download_model(folder)
            _embedder = Embedder(folder)
        except Exception as error:
            _failed = True
            logger.warning("Embedding model unavailable; search falls back to BM25 only. %s",
                           describe_exception(error))
            raise EmbeddingsUnavailable("model could not be loaded") from error
    return _embedder


def reset_for_tests() -> None:
    global _embedder, _failed
    _embedder, _failed = None, False
