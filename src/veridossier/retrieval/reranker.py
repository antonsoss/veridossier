"""Local multilingual cross-encoder for second-stage passage ranking."""

from functools import cached_property
from pathlib import Path


class BGEReranker:
    def __init__(self, path: Path) -> None:
        self.path = path

    @cached_property
    def model(self):
        if not self.path.is_dir():
            raise FileNotFoundError(
                f"Prepare BAAI/bge-reranker-v2-m3 in {self.path} before enabling reranking."
            )
        import torch
        from sentence_transformers import CrossEncoder

        # Use relevance logits directly. Sigmoid can round distinct scores to a tie.
        return CrossEncoder(
            str(self.path.resolve()),
            local_files_only=True,
            activation_fn=torch.nn.Identity(),
            processor_kwargs={"model_max_length": 512},
            model_kwargs={"dtype": "auto"},
        )

    def score(self, query: str, passages: list[str]) -> list[float]:
        values = self.model.predict(
            [(query, text) for text in passages], batch_size=8, show_progress_bar=False
        )
        return [float(value) for value in values]
