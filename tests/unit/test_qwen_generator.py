"""Tests for local Qwen llama.cpp command construction."""

import json
from pathlib import Path

import pytest

from veridossier.generation.qwen import GenerationUnavailableError, LocalQwenGenerator
from veridossier.settings import Settings


@pytest.mark.parametrize("echo", ["", "full", "truncated"])
def test_reads_the_complete_model_reply(echo):
    model = LocalQwenGenerator(Settings())
    prompt = 'Read this source.\n{"answer":"Source text","claims":[]}'
    reply = '{"answer":"Réponse du modèle","claims":[]}'
    if echo:
        shown = prompt if echo == "full" else prompt[:10] + " ... (truncated)"
        reply = f"Loading model...\n> {shown}\n{reply}\n\nExiting...\n"
    assert model._parse_output(reply, prompt).answer == "Réponse du modèle"


@pytest.mark.parametrize("reply", [
    '{"answer":"Incomplete","claims":[{"statement":"Only a fragment","chunk_id":"1","quote":"Source"}',
    '{"statement":"Only a claim","chunk_id":"1","quote":"Source"}',
    '{"answer":"Missing claims"}',
    "",
])
def test_rejects_partial_or_missing_model_reply(reply):
    model = LocalQwenGenerator(Settings())
    prompt = 'Read the passage:\n{"answer":"Source text","claims":[]}'
    with pytest.raises(GenerationUnavailableError, match="complete"):
        model._parse_output(f"\n> {prompt}\n{reply}\nExiting...\n", prompt)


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
        generation_model_ref="test-model",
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
    assert command[command.index("--seed") + 1] == "42"
    assert command[command.index("--grammar-file") + 1] == "config/generation-answer.gbnf"
    assert command[command.index("-n") + 1] == "123"


def test_default_grammar_is_available_outside_the_checkout(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    settings = Settings(_env_file=None, generation_model_ref="test-model")
    command = LocalQwenGenerator(settings)._build_command("Return JSON.")
    assert Path(command[command.index("--grammar-file") + 1]).is_file()


def test_champion_rejects_different_weights_before_starting_llama(tmp_path: Path) -> None:
    path = tmp_path / "qwen.gguf"
    path.write_bytes(b"different model")
    generator = LocalQwenGenerator(Settings(_env_file=None, generation_model_path=path))
    with pytest.raises(GenerationUnavailableError, match="SHA-256"):
        generator.generate("A question")


def test_resolved_llama_command_handles_llama_fallback(monkeypatch):
    from veridossier.generation.qwen import GenerationUnavailableError

    # Case 1: llama exists
    monkeypatch.setattr("shutil.which", lambda cmd: "/usr/bin/llama" if cmd == "llama" else None)
    settings = Settings(llama_command="llama")
    assert LocalQwenGenerator(settings)._resolved_llama_command() == "llama"

    # Case 2: llama does not exist, but llama-cli exists
    monkeypatch.setattr("shutil.which", lambda cmd: "/usr/bin/llama-cli" if cmd == "llama-cli" else None)
    settings = Settings(llama_command="llama")
    assert LocalQwenGenerator(settings)._resolved_llama_command() == "llama-cli"

    # Case 3: neither exists
    monkeypatch.setattr("shutil.which", lambda cmd: None)
    settings = Settings(llama_command="llama")
    with pytest.raises(GenerationUnavailableError):
        LocalQwenGenerator(settings)._resolved_llama_command()


def test_resolved_llama_command_returns_configured_command_for_non_llama():
    settings = Settings(llama_command="/custom/path/llama")
    assert LocalQwenGenerator(settings)._resolved_llama_command() == "/custom/path/llama"
