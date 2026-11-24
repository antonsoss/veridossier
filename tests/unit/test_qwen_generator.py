"""Tests for local Qwen llama.cpp command construction."""

import json
from pathlib import Path

from veridossier.generation.qwen import LocalQwenGenerator
from veridossier.settings import Settings


def test_proposal_generation_defaults_are_pinned() -> None:
    settings = Settings()

    assert settings.generation_model_ref == "ggml-org/Qwen3-1.7B-GGUF:Q4_K_M"
    assert settings.generation_context_size == 4_096
    assert settings.generation_max_tokens == 512


def test_llama_command_runs_quiet_single_turn_generation(tmp_path: Path) -> None:
    """The local runner should not echo prompts or stay in interactive CLI mode."""
    model_path = tmp_path / "qwen.gguf"
    settings = Settings(
        llama_command="/usr/local/bin/llama",
        generation_model_path=model_path,
        generation_max_tokens=123,
    )

    command = LocalQwenGenerator(settings)._build_command("Return JSON.")

    assert command[:2] == ["/usr/local/bin/llama", "cli"]
    assert command[command.index("-m") + 1] == str(model_path)
    assert "--single-turn" in command
    assert "--simple-io" in command
    assert "--log-disable" in command
    assert "--no-display-prompt" in command
    assert "--no-show-timings" in command
    assert command[command.index("--color") + 1] == "off"
    assert command[command.index("--reasoning") + 1] == "off"
    schema = json.loads(command[command.index("--json-schema") + 1])
    assert schema["properties"]["claims"]["items"]["required"] == [
        "statement",
        "chunk_id",
        "quote_id",
        "quote",
    ]
    assert command[command.index("-n") + 1] == "123"
