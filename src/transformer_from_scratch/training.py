"""Loss, optimizer, and a small single-example training loop."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .autograd import Value, value_sum
from .model import Transformer


@dataclass
class NoamAdam:
    """Adam with the learning-rate schedule used in the original paper."""

    parameters: list[Value]
    d_model: int
    warmup_steps: int = 4000
    factor: float = 1.0
    beta1: float = 0.9
    beta2: float = 0.98
    epsilon: float = 1e-9

    def __post_init__(self) -> None:
        self.step_count = 0
        self.first_moment = [0.0 for _ in self.parameters]
        self.second_moment = [0.0 for _ in self.parameters]

    def learning_rate(self, step: int | None = None) -> float:
        step = self.step_count if step is None else step
        if step <= 0:
            return 0.0
        return self.factor * self.d_model**-0.5 * min(
            step**-0.5,
            step * self.warmup_steps**-1.5,
        )

    def zero_grad(self) -> None:
        for parameter in self.parameters:
            parameter.grad = 0.0

    def step(self) -> None:
        self.step_count += 1
        rate = self.learning_rate()
        for index, parameter in enumerate(self.parameters):
            gradient = parameter.grad
            self.first_moment[index] = (
                self.beta1 * self.first_moment[index] + (1.0 - self.beta1) * gradient
            )
            self.second_moment[index] = (
                self.beta2 * self.second_moment[index] + (1.0 - self.beta2) * gradient**2
            )
            corrected_first = self.first_moment[index] / (1.0 - self.beta1**self.step_count)
            corrected_second = self.second_moment[index] / (1.0 - self.beta2**self.step_count)
            parameter.data -= rate * corrected_first / (math.sqrt(corrected_second) + self.epsilon)

    def state_dict(self) -> dict[str, object]:
        return {
            "step_count": self.step_count,
            "first_moment": self.first_moment,
            "second_moment": self.second_moment,
            "d_model": self.d_model,
            "warmup_steps": self.warmup_steps,
            "factor": self.factor,
            "beta1": self.beta1,
            "beta2": self.beta2,
            "epsilon": self.epsilon,
        }

    def load_state_dict(self, state: dict[str, object]) -> None:
        first = state.get("first_moment")
        second = state.get("second_moment")
        if not isinstance(first, list) or not isinstance(second, list):
            raise TypeError("optimizer moments must be lists")
        if not all(isinstance(value, (int, float)) for value in [*first, *second]):
            raise TypeError("optimizer moments must contain numbers")
        if len(first) != len(self.parameters) or len(second) != len(self.parameters):
            raise ValueError("optimizer state does not match model parameter count")

        step_count = state.get("step_count")
        d_model = state.get("d_model")
        warmup_steps = state.get("warmup_steps")
        numeric_fields = [state.get(name) for name in ("factor", "beta1", "beta2", "epsilon")]
        if not isinstance(step_count, int) or not isinstance(d_model, int) or not isinstance(warmup_steps, int):
            raise TypeError("optimizer step, d_model, and warmup_steps must be integers")
        if not all(isinstance(value, (int, float)) for value in numeric_fields):
            raise TypeError("optimizer hyperparameters must be numeric")
        if d_model != self.d_model:
            raise ValueError("optimizer d_model does not match model configuration")
        self.step_count = step_count
        self.first_moment = [float(value) for value in first if isinstance(value, (int, float))]
        self.second_moment = [float(value) for value in second if isinstance(value, (int, float))]
        self.warmup_steps = warmup_steps
        self.factor, self.beta1, self.beta2, self.epsilon = [
            float(value) for value in numeric_fields if isinstance(value, (int, float))
        ]


def sequence_loss(
    model: Transformer,
    source_ids: list[int],
    target_ids: list[int],
    *,
    pad_id: int = 0,
    label_smoothing: float = 0.0,
    training: bool = True,
) -> Value:
    """Compute next-token cross entropy for one padded source/target pair."""
    if len(target_ids) < 2:
        raise ValueError("target sequence must contain at least two tokens")
    if not 0.0 <= label_smoothing < 1.0:
        raise ValueError("label_smoothing must be in [0, 1)")

    decoder_input = target_ids[:-1]
    expected = target_ids[1:]
    source_mask = [token == pad_id for token in source_ids]
    target_mask = [token == pad_id for token in decoder_input]
    logits = model(
        source_ids,
        decoder_input,
        source_padding_mask=source_mask,
        target_padding_mask=target_mask,
        training=training,
    )

    token_losses: list[Value] = []
    for token_logits, target in zip(logits, expected):
        if target == pad_id:
            continue
        maximum = max(logit.data for logit in token_logits)
        log_partition = maximum + value_sum((logit - maximum).exp() for logit in token_logits).log()
        log_probabilities = [logit - log_partition for logit in token_logits]
        negative_log_likelihood = -log_probabilities[target]
        if label_smoothing:
            uniform_loss = -value_sum(log_probabilities) / len(log_probabilities)
            negative_log_likelihood = (
                (1.0 - label_smoothing) * negative_log_likelihood
                + label_smoothing * uniform_loss
            )
        token_losses.append(negative_log_likelihood)

    if not token_losses:
        raise ValueError("target sequence has no non-padding prediction tokens")
    return value_sum(token_losses) / len(token_losses)


def train_step(
    model: Transformer,
    optimizer: NoamAdam,
    source_ids: list[int],
    target_ids: list[int],
    *,
    pad_id: int = 0,
    label_smoothing: float = 0.0,
) -> float:
    optimizer.zero_grad()
    loss = sequence_loss(
        model,
        source_ids,
        target_ids,
        pad_id=pad_id,
        label_smoothing=label_smoothing,
    )
    loss.backward()
    optimizer.step()
    return loss.data
