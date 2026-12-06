"""Local Qwen generation through llama.cpp."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

from pydantic import BaseModel, ConfigDict, ValidationError

from veridossier import champion
from veridossier.domain.questions import GeneratedClaim
from veridossier.settings import Settings


class GenerationUnavailableError(RuntimeError):
    """Raised when llama.cpp or Qwen cannot produce structured output."""


class InvalidModelReply(GenerationUnavailableError):
    """The model ran, but its reply was incomplete or malformed."""


class GeneratedAnswer(BaseModel):
    """Parsed structured output produced by the local model."""

    model_config = ConfigDict(extra="forbid")
    answer: str
    claims: list[GeneratedClaim]


class LocalQwenGenerator:
    """Invoke llama.cpp locally and parse the required JSON response."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def generate(self, prompt: str) -> GeneratedAnswer:
        """Generate structured JSON with a local Qwen GGUF model."""
        command = self._build_command(prompt)
        completed = self._run(command)
        return self._parse_output(completed.stdout, prompt)

    def search_terms(self, question: str) -> str:
        """Ask the same local model for search terms, used only for retrieval."""
        prompt = (
            "/no_think\nBuild a keyword search for a document index. Output only a short list of search terms. "
            "Include names and identifiers from the question and two synonyms for the subject being asked about. "
            "Use the language of the question. Omit question words. Never supply an answer, guesses, or new names. "
            "Example: 'What is the price of Atlas?' -> 'Atlas price cost pricing'.\nQuestion: " + question
        )
        command = self._build_command(prompt, max_tokens=80, structured=False)
        lines = self._reply_text(self._run(command).stdout, prompt).splitlines()
        for line in lines:
            terms = line.strip()
            if terms and len(terms) <= 240 and not terms.endswith("?") and len(terms.split()) <= 20:
                return terms
        return ""

    def prepare(self) -> None:
        """Warm or download the configured Qwen model through llama.cpp."""
        command = self._build_command(
            'Return exactly this JSON: {"answer":"","claims":[]}',
            max_tokens=16,
        )
        self._run(command)

    def _run(self, command: list[str]) -> subprocess.CompletedProcess[str]:
        try:
            completed = subprocess.run(
                command,
                check=False,
                capture_output=True,
                stdin=subprocess.DEVNULL,
                encoding="utf-8",
                errors="replace",
                timeout=self._settings.generation_timeout_seconds,
            )
        except FileNotFoundError as exc:
            raise GenerationUnavailableError(
                "llama.cpp is not installed or VERIDOSSIER_LLAMA_COMMAND points to the wrong command."
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise GenerationUnavailableError("Local Qwen generation timed out.") from exc

        if completed.returncode != 0:
            detail = completed.stderr.strip() or completed.stdout.strip() or "Unknown llama.cpp error."
            raise GenerationUnavailableError(f"Local Qwen generation failed: {detail}")

        return completed

    def _build_command(self, prompt: str, *, max_tokens: int | None = None, structured: bool = True) -> list[str]:
        llama_command = self._resolved_llama_command()
        command = [llama_command]
        command_name = Path(llama_command).name
        if command_name == "llama":
            command.append("cli")

        command.extend(self._model_args())

        command.extend(
            [
                "--jinja",
                "--single-turn",
                "--simple-io",
                "--log-disable",
                "--no-display-prompt",
                "--no-show-timings",
                "--color",
                "off",
                "--reasoning",
                "off",
                "--seed",
                str(self._settings.generation_seed),
            ]
        )
        grammar_path = self._settings.generation_grammar_path
        if grammar_path == Path("config/generation-answer.gbnf") and not grammar_path.is_file():
            grammar_path = Path(__file__).resolve().parents[1] / "generation-answer.gbnf"
        if structured:
            if grammar_path is not None and grammar_path.exists():
                command.extend(["--grammar-file", str(grammar_path)])
            else:
                command.extend(["--json-schema", self._structured_answer_schema()])
        command.extend(
            [
                "--temp",
                str(self._settings.generation_temperature),
                "-c",
                str(self._settings.generation_context_size),
                "-n",
                str(max_tokens or self._settings.generation_max_tokens),
                "-p",
                prompt,
            ]
        )
        return command

    def _model_args(self) -> list[str]:
        settings = self._settings
        path = settings.local_generation_model
        if path is None:
            return ["-hf", settings.generation_model_ref]

        expected = settings.generation_model_checksum
        if settings.generation_model_ref == champion.QWEN_REF:
            expected = champion.FROZEN["model"]
            if settings.generation_model_auto_download and settings.generation_model_path is None and not path.is_file():
                from huggingface_hub import hf_hub_download

                try:
                    downloaded = hf_hub_download(
                        champion.QWEN_REPO, champion.QWEN_FILENAME, revision=champion.QWEN_REVISION,
                    )
                    path = Path(downloaded)
                except Exception as exc:
                    raise GenerationUnavailableError("Could not prepare the frozen Qwen model.") from exc

        if expected:
            try:
                actual = champion.model_sha256(path)
            except OSError as exc:
                raise GenerationUnavailableError(f"Cannot read the local Qwen model at {path}. See README setup.") from exc
            if actual != expected:
                raise GenerationUnavailableError(f"The Qwen model at {path} does not match the expected SHA-256.")
        return ["-m", str(path)]

    def _resolved_llama_command(self) -> str:
        """Resolve the llama.cpp command to use, handling fallback from llama to llama-cli."""
        cmd = self._settings.llama_command
        if not cmd:
            raise GenerationUnavailableError("llama.cpp command is not configured.")

        # If the configured command is exactly the string "llama" (no arguments)
        if cmd == "llama":
            if shutil.which("llama") is not None:
                return cmd
            if shutil.which("llama-cli") is not None:
                return "llama-cli"
            raise GenerationUnavailableError(
                "llama.cpp is not installed or VERIDOSSIER_LLAMA_COMMAND points to the wrong command. "
                "Try installing llama.cpp or setting VERIDOSSIER_LLAMA_COMMAND to the correct path."
            )
        # For any other configured command (including those with arguments or a path), return as-is
        return cmd

    def _structured_answer_schema(self) -> str:
        """Return a compact JSON schema for llama.cpp constrained decoding."""
        return json.dumps(
            {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "answer": {"type": "string"},
                    "claims": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {
                                "statement": {"type": "string"},
                                "chunk_id": {"type": "string"},
                                "quote_id": {"type": "string"},
                                "quote": {"type": "string"},
                            },
                            "required": ["statement", "chunk_id", "quote_id", "quote"],
                        },
                    },
                },
                "required": ["answer", "claims"],
            },
            separators=(",", ":"),
        )

    def _reply_text(self, output: str, prompt: str) -> str:
        """Strip llama.cpp's terminal prompt and footer."""
        reply = output.strip().removesuffix("Exiting...").rstrip()
        if not reply.startswith("{"):
            _, marker, echo = ("\n" + reply).partition("\n> ")
            if marker and echo.startswith(prompt):
                reply = echo[len(prompt):]
            elif marker:
                # The interactive CLI abbreviates long prompts even in single-turn mode.
                prefix, truncated, rest = echo.partition(" ... (truncated)\n")
                if truncated and prompt.startswith(prefix.rstrip("\ufffd")):
                    reply = rest
        return reply.strip()

    def _parse_output(self, output: str, prompt: str) -> GeneratedAnswer:
        try:
            return GeneratedAnswer.model_validate_json(self._reply_text(output, prompt))
        except ValidationError as exc:
            raise InvalidModelReply(
                "The local model did not return a complete, verifiable answer."
            ) from exc
