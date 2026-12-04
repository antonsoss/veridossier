"""Cache the local embedding model used by VeriDossier retrieval."""

from __future__ import annotations

from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

try:
    from sentence_transformers import SentenceTransformer
except ImportError as exc:
    raise SystemExit("Install the retrieval dependencies before preparing the model.") from exc

from veridossier.champion import E5_MODEL, E5_SNAPSHOT
from veridossier.settings import get_settings


def main() -> None:
    """Download the configured embedding model into the local Hugging Face cache."""
    settings = get_settings()
    name = settings.embedding_model_name
    if name == E5_MODEL or Path(name).resolve() == E5_SNAPSHOT.resolve():
        from huggingface_hub import snapshot_download

        snapshot = snapshot_download(
            E5_MODEL, revision=E5_SNAPSHOT.name, cache_dir=E5_SNAPSHOT.parents[2],
            allow_patterns=["*.json", "model.safetensors", "sentencepiece.bpe.model"],
        )
        model = SentenceTransformer(snapshot, local_files_only=True)
    else:
        model = SentenceTransformer(name, local_files_only=False)
    print(f"Cached {settings.embedding_model_name}")
    print(f"Embedding dimension: {model.get_sentence_embedding_dimension()}")
    print("Set VERIDOSSIER_EMBEDDING_MODEL_AUTO_DOWNLOAD=false before zero-egress demos.")


if __name__ == "__main__":
    main()
