"""A small, dependency-free encoder-decoder Transformer."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass

from .autograd import Value, value_sum

TokenSequence = Sequence[int]
Vector = list[Value]


@dataclass(frozen=True)
class TransformerConfig:
    vocab_size: int
    d_model: int = 16
    n_heads: int = 2
    n_layers: int = 2
    d_ff: int = 32
    max_length: int = 128
    dropout: float = 0.0
    seed: int = 0

    def __post_init__(self) -> None:
        if self.vocab_size < 2:
            raise ValueError("vocab_size must be at least 2")
        if self.d_model <= 0 or self.n_heads <= 0 or self.n_layers <= 0 or self.d_ff <= 0:
            raise ValueError("model dimensions and layer count must be positive")
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if self.max_length <= 0:
            raise ValueError("max_length must be positive")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")


class Dense:
    def __init__(self, input_size: int, output_size: int, rng: random.Random) -> None:
        limit = math.sqrt(6.0 / (input_size + output_size))
        self.weight = [
            [Value(rng.uniform(-limit, limit)) for _ in range(input_size)]
            for _ in range(output_size)
        ]
        self.bias = [Value(0.0) for _ in range(output_size)]

    def __call__(self, vector: Vector) -> Vector:
        return [
            value_sum(weight * item for weight, item in zip(row, vector)) + bias
            for row, bias in zip(self.weight, self.bias)
        ]

    def parameters(self) -> list[Value]:
        return [value for row in self.weight for value in row] + self.bias


class LayerNorm:
    def __init__(self, size: int) -> None:
        self.gamma = [Value(1.0) for _ in range(size)]
        self.beta = [Value(0.0) for _ in range(size)]

    def __call__(self, vector: Vector) -> Vector:
        mean = value_sum(vector) / len(vector)
        variance = value_sum((item - mean) ** 2 for item in vector) / len(vector)
        inverse_std = (variance + 1e-5) ** -0.5
        return [
            (item - mean) * inverse_std * gamma + beta
            for item, gamma, beta in zip(vector, self.gamma, self.beta)
        ]

    def parameters(self) -> list[Value]:
        return self.gamma + self.beta


def _dropout(vector: Vector, probability: float, training: bool, rng: random.Random) -> Vector:
    if not training or probability == 0.0:
        return vector
    keep_probability = 1.0 - probability
    return [
        item / keep_probability if rng.random() < keep_probability else Value(0.0)
        for item in vector
    ]


def _positional_encoding(position: int, size: int) -> list[float]:
    encoding: list[float] = []
    for index in range(size):
        frequency = 1.0 / (10000.0 ** (2 * (index // 2) / size))
        angle = position * frequency
        encoding.append(math.sin(angle) if index % 2 == 0 else math.cos(angle))
    return encoding


class MultiHeadAttention:
    def __init__(self, config: TransformerConfig, rng: random.Random) -> None:
        self.d_model = config.d_model
        self.n_heads = config.n_heads
        self.head_size = config.d_model // config.n_heads
        self.dropout = config.dropout
        self.query = Dense(config.d_model, config.d_model, rng)
        self.key = Dense(config.d_model, config.d_model, rng)
        self.value = Dense(config.d_model, config.d_model, rng)
        self.output = Dense(config.d_model, config.d_model, rng)

    def __call__(
        self,
        queries: list[Vector],
        key_values: list[Vector],
        *,
        causal: bool,
        key_padding_mask: Sequence[bool] | None,
        training: bool,
        rng: random.Random,
    ) -> list[Vector]:
        projected_q = [self.query(vector) for vector in queries]
        projected_k = [self.key(vector) for vector in key_values]
        projected_v = [self.value(vector) for vector in key_values]
        attended: list[Vector] = []

        for query_index, query in enumerate(projected_q):
            concatenated: Vector = []
            for head in range(self.n_heads):
                start = head * self.head_size
                end = start + self.head_size
                head_query = query[start:end]
                valid_indices = [
                    index
                    for index in range(len(key_values))
                    if (key_padding_mask is None or not key_padding_mask[index])
                    and (not causal or index <= query_index)
                ]
                if not valid_indices:
                    raise ValueError("attention mask leaves a query with no available keys")

                scores = [
                    value_sum(
                        head_query[offset] * projected_k[index][start + offset]
                        for offset in range(self.head_size)
                    )
                    / math.sqrt(self.head_size)
                    for index in valid_indices
                ]
                max_score = max(score.data for score in scores)
                exponentials = [(score - max_score).exp() for score in scores]
                denominator = value_sum(exponentials)
                weights = [
                    _dropout([exponential / denominator], self.dropout, training, rng)[0]
                    for exponential in exponentials
                ]
                for offset in range(self.head_size):
                    concatenated.append(
                        value_sum(
                            weights[position] * projected_v[index][start + offset]
                            for position, index in enumerate(valid_indices)
                        )
                    )
            attended.append(self.output(concatenated))

        return [_dropout(vector, self.dropout, training, rng) for vector in attended]

    def parameters(self) -> list[Value]:
        return (
            self.query.parameters()
            + self.key.parameters()
            + self.value.parameters()
            + self.output.parameters()
        )


class FeedForward:
    def __init__(self, config: TransformerConfig, rng: random.Random) -> None:
        self.input = Dense(config.d_model, config.d_ff, rng)
        self.output = Dense(config.d_ff, config.d_model, rng)
        self.dropout = config.dropout

    def __call__(self, vector: Vector, training: bool, rng: random.Random) -> Vector:
        hidden = [value.relu() for value in self.input(vector)]
        hidden = _dropout(hidden, self.dropout, training, rng)
        return _dropout(self.output(hidden), self.dropout, training, rng)

    def parameters(self) -> list[Value]:
        return self.input.parameters() + self.output.parameters()


class EncoderLayer:
    def __init__(self, config: TransformerConfig, rng: random.Random) -> None:
        self.attention = MultiHeadAttention(config, rng)
        self.attention_norm = LayerNorm(config.d_model)
        self.feed_forward = FeedForward(config, rng)
        self.output_norm = LayerNorm(config.d_model)

    def __call__(
        self,
        sequence: list[Vector],
        padding_mask: Sequence[bool] | None,
        training: bool,
        rng: random.Random,
    ) -> list[Vector]:
        attended = self.attention(
            sequence,
            sequence,
            causal=False,
            key_padding_mask=padding_mask,
            training=training,
            rng=rng,
        )
        sequence = [
            self.attention_norm([left + right for left, right in zip(original, update)])
            for original, update in zip(sequence, attended)
        ]
        return [
            self.output_norm([
                left + right
                for left, right in zip(original, self.feed_forward(original, training, rng))
            ])
            for original in sequence
        ]

    def parameters(self) -> list[Value]:
        return (
            self.attention.parameters()
            + self.attention_norm.parameters()
            + self.feed_forward.parameters()
            + self.output_norm.parameters()
        )


class DecoderLayer:
    def __init__(self, config: TransformerConfig, rng: random.Random) -> None:
        self.self_attention = MultiHeadAttention(config, rng)
        self.self_norm = LayerNorm(config.d_model)
        self.cross_attention = MultiHeadAttention(config, rng)
        self.cross_norm = LayerNorm(config.d_model)
        self.feed_forward = FeedForward(config, rng)
        self.output_norm = LayerNorm(config.d_model)

    def __call__(
        self,
        sequence: list[Vector],
        memory: list[Vector],
        target_padding_mask: Sequence[bool] | None,
        source_padding_mask: Sequence[bool] | None,
        training: bool,
        rng: random.Random,
    ) -> list[Vector]:
        attended = self.self_attention(
            sequence,
            sequence,
            causal=True,
            key_padding_mask=target_padding_mask,
            training=training,
            rng=rng,
        )
        sequence = [
            self.self_norm([left + right for left, right in zip(original, update)])
            for original, update in zip(sequence, attended)
        ]
        attended = self.cross_attention(
            sequence,
            memory,
            causal=False,
            key_padding_mask=source_padding_mask,
            training=training,
            rng=rng,
        )
        sequence = [
            self.cross_norm([left + right for left, right in zip(original, update)])
            for original, update in zip(sequence, attended)
        ]
        return [
            self.output_norm([
                left + right
                for left, right in zip(original, self.feed_forward(original, training, rng))
            ])
            for original in sequence
        ]

    def parameters(self) -> list[Value]:
        return (
            self.self_attention.parameters()
            + self.self_norm.parameters()
            + self.cross_attention.parameters()
            + self.cross_norm.parameters()
            + self.feed_forward.parameters()
            + self.output_norm.parameters()
        )


class Transformer:
    """Single-example Transformer; deliberately pure Python and optimized for clarity."""

    def __init__(self, config: TransformerConfig) -> None:
        self.config = config
        self.rng = random.Random(config.seed)
        self.embedding = [
            [Value(self.rng.gauss(0.0, 0.02)) for _ in range(config.d_model)]
            for _ in range(config.vocab_size)
        ]
        self.encoder_layers = [
            EncoderLayer(config, self.rng) for _ in range(config.n_layers)
        ]
        self.decoder_layers = [
            DecoderLayer(config, self.rng) for _ in range(config.n_layers)
        ]

    def _embed(self, token_ids: TokenSequence, training: bool) -> list[Vector]:
        if len(token_ids) > self.config.max_length:
            raise ValueError("sequence exceeds configured max_length")
        result: list[Vector] = []
        scale = math.sqrt(self.config.d_model)
        for position, token_id in enumerate(token_ids):
            if not 0 <= token_id < self.config.vocab_size:
                raise ValueError(f"token id {token_id} is outside the vocabulary")
            position_values = _positional_encoding(position, self.config.d_model)
            embedded = [
                self.embedding[token_id][index] * scale + position_values[index]
                for index in range(self.config.d_model)
            ]
            result.append(_dropout(embedded, self.config.dropout, training, self.rng))
        return result

    def encode(
        self,
        source_ids: TokenSequence,
        *,
        source_padding_mask: Sequence[bool] | None = None,
        training: bool = False,
    ) -> list[Vector]:
        if not source_ids:
            raise ValueError("source sequence must not be empty")
        if source_padding_mask is not None and len(source_padding_mask) != len(source_ids):
            raise ValueError("source padding mask length must match source sequence")
        sequence = self._embed(source_ids, training)
        for layer in self.encoder_layers:
            sequence = layer(sequence, source_padding_mask, training, self.rng)
        return sequence

    def decode(
        self,
        target_ids: TokenSequence,
        memory: list[Vector],
        *,
        target_padding_mask: Sequence[bool] | None = None,
        source_padding_mask: Sequence[bool] | None = None,
        training: bool = False,
    ) -> list[Vector]:
        if not target_ids:
            raise ValueError("target sequence must not be empty")
        if target_padding_mask is not None and len(target_padding_mask) != len(target_ids):
            raise ValueError("target padding mask length must match target sequence")
        sequence = self._embed(target_ids, training)
        for layer in self.decoder_layers:
            sequence = layer(
                sequence,
                memory,
                target_padding_mask,
                source_padding_mask,
                training,
                self.rng,
            )
        return [
            [value_sum(hidden[index] * embedding[index] for index in range(self.config.d_model))
             for embedding in self.embedding]
            for hidden in sequence
        ]

    def __call__(
        self,
        source_ids: TokenSequence,
        target_input_ids: TokenSequence,
        *,
        source_padding_mask: Sequence[bool] | None = None,
        target_padding_mask: Sequence[bool] | None = None,
        training: bool = False,
    ) -> list[Vector]:
        memory = self.encode(
            source_ids,
            source_padding_mask=source_padding_mask,
            training=training,
        )
        return self.decode(
            target_input_ids,
            memory,
            target_padding_mask=target_padding_mask,
            source_padding_mask=source_padding_mask,
            training=training,
        )

    def generate(
        self,
        source_ids: TokenSequence,
        *,
        bos_id: int,
        eos_id: int,
        max_new_tokens: int,
        source_padding_mask: Sequence[bool] | None = None,
    ) -> list[int]:
        if max_new_tokens <= 0:
            return []
        memory = self.encode(source_ids, source_padding_mask=source_padding_mask)
        generated = [bos_id]
        for _ in range(min(max_new_tokens, self.config.max_length - 1)):
            logits = self.decode(
                generated,
                memory,
                source_padding_mask=source_padding_mask,
            )[-1]
            next_token = max(range(len(logits)), key=lambda index: logits[index].data)
            generated.append(next_token)
            if next_token == eos_id:
                break
        return generated[1:]

    def parameters(self) -> list[Value]:
        parameters = [value for row in self.embedding for value in row]
        for layer in self.encoder_layers:
            parameters.extend(layer.parameters())
        for layer in self.decoder_layers:
            parameters.extend(layer.parameters())
        return parameters
