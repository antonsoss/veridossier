"""Prepare llama.cpp/Qwen for local VeriDossier answer generation."""

from __future__ import annotations

from pathlib import Path
import shutil
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from veridossier.generation.qwen import GenerationUnavailableError, LocalQwenGenerator
from veridossier.settings import get_settings


def main() -> None:
    """Warm/download Qwen through a locally installed llama.cpp command."""
    settings = get_settings()
    command_name = settings.llama_command.split()[0]
    if command_name == "llama" and shutil.which("llama") is None and shutil.which("llama-cli"):
        settings.llama_command = "llama-cli"
        command_name = "llama-cli"
    if shutil.which(command_name) is None and not Path(command_name).exists():
        raise SystemExit(
            "llama.cpp is not installed or VERIDOSSIER_LLAMA_COMMAND is wrong.\n"
            "On macOS, install it with: brew install llama.cpp\n"
            "Or use the official installer from https://llama.app, then rerun this script."
        )

    try:
        LocalQwenGenerator(settings).prepare()
    except GenerationUnavailableError as exc:
        raise SystemExit(str(exc)) from exc

    print(f"Prepared local generation model: {settings.generation_model_ref}")
    print("Set VERIDOSSIER_GENERATION_MODEL_AUTO_DOWNLOAD=false before zero-egress demos.")


if __name__ == "__main__":
    main()
