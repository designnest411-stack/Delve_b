"""MiniLM embeddings compatible with existing 384-dimensional pgvector rows."""
import hashlib
import tarfile
import tempfile
from functools import lru_cache
from pathlib import Path
from threading import Lock

import httpx

_MODEL = "all-MiniLM-L6-v2"
_URL = f"https://chroma-onnx-models.s3.amazonaws.com/{_MODEL}/onnx.tar.gz"
_DIGEST = "913d7300ceae3b2dbc2c50d1de4baacab4be7b9380491c27fab7418616a16ec3"
_FILES = {
    "model.onnx": "4f148ba8ae9c2c7fbee4af2b132db8d06c6a6545b47fc83bbb98c3d22b8393e6",
    "tokenizer.json": "da0e79933b9ed51798a3ae27893d3c5fa4a201126cef75586296df9b4d2c62a0",
}


def _hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def model_path() -> Path:
    cache = Path.home() / ".cache" / "chroma" / "onnx_models" / _MODEL / "onnx"
    if all((cache / f).is_file() and _hash(cache / f) == sha for f, sha in _FILES.items()):
        return cache

    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        archive = Path(tmp) / "model.tar.gz"
        with httpx.stream("GET", _URL, timeout=60) as response, archive.open("wb") as output:
            response.raise_for_status()
            for chunk in response.iter_bytes():
                output.write(chunk)
        if _hash(archive) != _DIGEST:
            raise ValueError("Invalid MiniLM archive")
        with tarfile.open(archive) as bundle:
            for name, digest in _FILES.items():
                stage = Path(tmp) / name
                with bundle.extractfile(f"onnx/{name}") as stream:
                    stage.write_bytes(stream.read())
                if _hash(stage) != digest:
                    raise ValueError("Invalid MiniLM model file")
                stage.replace(cache / name)
    return cache


@lru_cache(maxsize=1)
def _load():
    import onnxruntime as ort
    from tokenizers import Tokenizer

    path = model_path()
    tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=256)
    tokenizer.enable_padding(length=256)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    model = ort.InferenceSession(str(path / "model.onnx"), options, providers=["CPUExecutionProvider"])
    return tokenizer, model


class EmbeddingService:
    def __init__(self):
        self.lock = Lock()

    def embed(self, texts: list[str]) -> list[list[float]]:
        import numpy as np

        vectors = []
        with self.lock:
            tokenizer, model = _load()
            for start in range(0, len(texts), 8):
                batch = tokenizer.encode_batch(texts[start:start + 8])
                ids = np.asarray([x.ids for x in batch], dtype=np.int64)
                mask = np.asarray([x.attention_mask for x in batch], dtype=np.int64)
                hidden = model.run(None, {"input_ids": ids, "attention_mask": mask,
                                          "token_type_ids": np.zeros_like(ids)})[0]
                pooled = (hidden * mask[..., None]).sum(axis=1) / mask.sum(axis=1, keepdims=True)
                norms = np.linalg.norm(pooled, axis=1, keepdims=True)
                vectors.extend((pooled / np.maximum(norms, 1e-12)).tolist())
        return vectors


vector_store = EmbeddingService()
