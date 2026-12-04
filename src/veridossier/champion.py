"""Application defaults from the held-out freeze used by the bilingual notebook."""

import hashlib
import json
from functools import lru_cache
from pathlib import Path


FROZEN = json.loads(Path(__file__).with_name("champion.json").read_text())
CONFIG = FROZEN["config"]
QWEN_REPO = "ggml-org/Qwen3-1.7B-GGUF"
QWEN_REF = f"{QWEN_REPO}:Q4_K_M"
QWEN_FILENAME = "Qwen3-1.7B-Q4_K_M.gguf"
QWEN_REVISION = "daeb8e2d528a760970442092f6bf1e55c3b659eb"
QWEN_PATH = Path("models/qwen3-1.7b-q4_k_m.gguf")
E5_MODEL = "intfloat/multilingual-e5-small"
E5_SNAPSHOT = Path(FROZEN["embedding"])


def embedding_source(name: str) -> str:
    if name == E5_MODEL and E5_SNAPSHOT.is_dir():
        return str(E5_SNAPSHOT)
    return name


def embedding_revision(name: str) -> str | None:
    """Pin the Hub identifier. Explicit local snapshot paths already select their files."""
    return E5_SNAPSHOT.name if name == E5_MODEL else None


def model_sha256(path: Path) -> str:
    path = path.resolve()
    stat = path.stat()
    return _file_digest(path, stat.st_ino, stat.st_size, stat.st_ctime_ns, stat.st_mtime_ns)


@lru_cache(maxsize=8)
def _file_digest(path: Path, inode: int, size: int, ctime_ns: int, mtime_ns: int) -> str:
    """Reuse a digest across requests until the file changes or is replaced."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()
