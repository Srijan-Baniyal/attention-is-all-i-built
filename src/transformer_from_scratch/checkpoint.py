"""JSON checkpoints for model weights, vocabulary, and Adam state."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .model import Transformer, TransformerConfig
from .tokenizer import Vocabulary
from .training import NoamAdam

CHECKPOINT_VERSION = 1


def save_checkpoint(
    path: str | Path,
    model: Transformer,
    vocabulary: Vocabulary,
    optimizer: NoamAdam | None = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "format_version": CHECKPOINT_VERSION,
        "config": asdict(model.config),
        "vocabulary": vocabulary.to_dict(),
        "parameters": [parameter.data for parameter in model.parameters()],
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
    }
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary_path = Path(stream.name)
            json.dump(payload, stream, separators=(",", ":"))
            stream.write("\n")
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def load_checkpoint(
    path: str | Path,
    *,
    restore_optimizer: bool = False,
) -> tuple[Transformer, Vocabulary, NoamAdam | None]:
    path = Path(path)
    with path.open(encoding="utf-8") as stream:
        payload = json.load(stream)
    if not isinstance(payload, dict) or payload.get("format_version") != CHECKPOINT_VERSION:
        raise ValueError(f"unsupported or invalid checkpoint: {path}")

    config_data = payload.get("config")
    parameter_values = payload.get("parameters")
    vocabulary_data = payload.get("vocabulary")
    if not isinstance(config_data, dict) or not isinstance(parameter_values, list):
        raise TypeError("checkpoint model configuration must be an object and parameters must be a list")
    if not all(isinstance(value, (int, float)) for value in parameter_values):
        raise TypeError("checkpoint parameter values must be numeric")

    config = TransformerConfig(**config_data)
    model = Transformer(config)
    parameters = model.parameters()
    if len(parameters) != len(parameter_values):
        raise ValueError("checkpoint parameter count does not match model configuration")
    for parameter, value in zip(parameters, parameter_values):
        parameter.data = float(value)

    if not isinstance(vocabulary_data, dict):
        raise TypeError("checkpoint vocabulary must be an object")
    vocabulary = Vocabulary.from_dict(vocabulary_data)
    if len(vocabulary.tokens) != config.vocab_size:
        raise ValueError("checkpoint vocabulary size does not match model configuration")

    optimizer: NoamAdam | None = None
    optimizer_data = payload.get("optimizer")
    if restore_optimizer and optimizer_data is not None:
        if not isinstance(optimizer_data, dict):
            raise TypeError("checkpoint optimizer state must be an object")
        optimizer = NoamAdam(model.parameters(), d_model=config.d_model)
        optimizer.load_state_dict(optimizer_data)
    return model, vocabulary, optimizer
