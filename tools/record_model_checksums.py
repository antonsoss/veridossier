"""Record approved local model checksums for zero-egress verification."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from veridossier.settings import get_settings


def main() -> None:
    args = parse_args()
    settings = get_settings()
    manifest_path = args.output or settings.model_checksum_manifest_path
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    manifest = read_manifest(manifest_path)
    models = manifest.setdefault("models", {})
    for label, path in args.model:
        model_path = Path(path).expanduser().resolve()
        if not model_path.exists() or not model_path.is_file():
            raise SystemExit(f"{model_path} is not a file.")
        models[label] = {
            "path": str(model_path),
            "sha256": sha256_file(model_path),
            "recorded_at": datetime.now(UTC).isoformat(),
        }

    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    print(f"Recorded {len(args.model)} model checksum(s) in {manifest_path}.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        nargs=2,
        action="append",
        metavar=("LABEL", "PATH"),
        required=True,
        help="Model label and local file path, for example: --model ggml-org/Qwen3-1.7B-GGUF:Q4_K_M models/qwen.gguf",
    )
    parser.add_argument("--output", type=Path, help="Optional manifest path. Defaults to runtime_data/model_checksums.json.")
    return parser.parse_args()


def read_manifest(path: Path) -> dict:
    if not path.exists():
        return {"models": {}}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SystemExit(f"{path} is not valid JSON.") from exc


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    main()
