"""Dependency-free float-only inference kernels for trained Python models."""

from __future__ import annotations

import math
from collections.abc import Sequence

from .model import Dense, FeedForward, LayerNorm, MultiHeadAttention, Transformer

FloatVector = list[float]
FloatSequence = list[FloatVector]


def _dense(vector: FloatVector, layer: Dense) -> FloatVector:
    return [
        sum(weight.data * item for weight, item in zip(row, vector)) + bias.data
        for row, bias in zip(layer.weight, layer.bias)
    ]


def _layer_norm(vector: FloatVector, layer: LayerNorm) -> FloatVector:
    mean = sum(vector) / len(vector)
    variance = sum((item - mean) ** 2 for item in vector) / len(vector)
    scale = 1.0 / math.sqrt(variance + 1e-5)
    return [
        (item - mean) * scale * gamma.data + beta.data
        for item, gamma, beta in zip(vector, layer.gamma, layer.beta)
    ]


def _feed_forward(vector: FloatVector, layer: FeedForward) -> FloatVector:
    hidden = [max(0.0, value) for value in _dense(vector, layer.input)]
    return _dense(hidden, layer.output)


def _attention(
    queries: FloatSequence,
    key_values: FloatSequence,
    layer: MultiHeadAttention,
    *,
    causal: bool,
    padding_mask: Sequence[bool] | None,
) -> FloatSequence:
    head_size = layer.head_size
    projected_q = [_dense(vector, layer.query) for vector in queries]
    projected_k = [_dense(vector, layer.key) for vector in key_values]
    projected_v = [_dense(vector, layer.value) for vector in key_values]
    results: FloatSequence = []

    for query_index, query in enumerate(projected_q):
        combined: FloatVector = []
        for head in range(layer.n_heads):
            start = head * head_size
            valid_indices = [
                index for index in range(len(key_values))
                if (padding_mask is None or not padding_mask[index])
                and (not causal or index <= query_index)
            ]
            if not valid_indices:
                raise ValueError("attention mask leaves a query with no available keys")
            scores = [
                sum(query[start + offset] * projected_k[index][start + offset]
                    for offset in range(head_size)) / math.sqrt(head_size)
                for index in valid_indices
            ]
            max_score = max(scores)
            weights = [math.exp(score - max_score) for score in scores]
            denominator = sum(weights)
            weights = [weight / denominator for weight in weights]
            for offset in range(head_size):
                combined.append(sum(
                    weights[position] * projected_v[index][start + offset]
                    for position, index in enumerate(valid_indices)
                ))
        results.append(_dense(combined, layer.output))
    return results


class OptimizedInference:
    """Float-only inference using the exact parameter values of a trained model.

    This remains pure Python and is meant to show the effect of avoiding the
    autodiff graph during inference; it is not a NumPy/GPU implementation.
    """

    def __init__(self, model: Transformer) -> None:
        self.model = model
        self.config = model.config

    def _embed(self, token_ids: Sequence[int]) -> FloatSequence:
        if len(token_ids) > self.config.max_length:
            raise ValueError("sequence exceeds configured max_length")
        scale = math.sqrt(self.config.d_model)
        sequence: FloatSequence = []
        for position, token_id in enumerate(token_ids):
            if not 0 <= token_id < self.config.vocab_size:
                raise ValueError(f"token id {token_id} is outside the vocabulary")
            vector = []
            for index, embedding in enumerate(self.model.embedding[token_id]):
                frequency = 1.0 / (10000.0 ** (2 * (index // 2) / self.config.d_model))
                angle = position * frequency
                position_value = math.sin(angle) if index % 2 == 0 else math.cos(angle)
                vector.append(embedding.data * scale + position_value)
            sequence.append(vector)
        return sequence

    def encode(
        self,
        source_ids: Sequence[int],
        *,
        source_padding_mask: Sequence[bool] | None = None,
    ) -> FloatSequence:
        if not source_ids:
            raise ValueError("source sequence must not be empty")
        if source_padding_mask is not None and len(source_padding_mask) != len(source_ids):
            raise ValueError("source padding mask length must match source sequence")
        sequence = self._embed(source_ids)
        for layer in self.model.encoder_layers:

            attended = _attention(
                sequence, sequence, layer.attention,
                causal=False, padding_mask=source_padding_mask,
            )
            sequence = [
                _layer_norm([a + b for a, b in zip(original, update)], layer.attention_norm)
                for original, update in zip(sequence, attended)
            ]
            sequence = [
                _layer_norm([
                    a + b for a, b in zip(original, _feed_forward(original, layer.feed_forward))
                ], layer.output_norm)
                for original in sequence
            ]
        return sequence

    def decode(
        self,
        target_ids: Sequence[int],
        memory: FloatSequence,
        *,
        target_padding_mask: Sequence[bool] | None = None,
        source_padding_mask: Sequence[bool] | None = None,
    ) -> list[FloatVector]:
        if not target_ids:
            raise ValueError("target sequence must not be empty")
        if target_padding_mask is not None and len(target_padding_mask) != len(target_ids):
            raise ValueError("target padding mask length must match target sequence")
        sequence = self._embed(target_ids)
        for layer in self.model.decoder_layers:

            attended = _attention(
                sequence, sequence, layer.self_attention,
                causal=True, padding_mask=target_padding_mask,
            )
            sequence = [
                _layer_norm([a + b for a, b in zip(original, update)], layer.self_norm)
                for original, update in zip(sequence, attended)
            ]
            attended = _attention(
                sequence, memory, layer.cross_attention,
                causal=False, padding_mask=source_padding_mask,
            )
            sequence = [
                _layer_norm([a + b for a, b in zip(original, update)], layer.cross_norm)
                for original, update in zip(sequence, attended)
            ]
            sequence = [
                _layer_norm([
                    a + b for a, b in zip(original, _feed_forward(original, layer.feed_forward))
                ], layer.output_norm)
                for original in sequence
            ]

        return [
            [sum(hidden[index] * embedding[index].data for index in range(self.config.d_model))
             for embedding in self.model.embedding]
            for hidden in sequence
        ]

    def __call__(
        self,
        source_ids: Sequence[int],
        target_ids: Sequence[int],
        *,
        source_padding_mask: Sequence[bool] | None = None,
        target_padding_mask: Sequence[bool] | None = None,
    ) -> list[FloatVector]:
        memory = self.encode(source_ids, source_padding_mask=source_padding_mask)
        return self.decode(
            target_ids,
            memory,
            target_padding_mask=target_padding_mask,
            source_padding_mask=source_padding_mask,
        )

    def generate(
        self,
        source_ids: Sequence[int],
        *,
        bos_id: int,
        eos_id: int,
        max_new_tokens: int,
        source_padding_mask: Sequence[bool] | None = None,
    ) -> list[int]:
        memory = self.encode(source_ids, source_padding_mask=source_padding_mask)
        generated = [bos_id]
        for _ in range(min(max_new_tokens, self.config.max_length - 1)):
            logits = self.decode(
                generated,
                memory,
                source_padding_mask=source_padding_mask,
            )[-1]
            token = max(range(len(logits)), key=logits.__getitem__)
            generated.append(token)
            if token == eos_id:
                break
        return generated[1:]
