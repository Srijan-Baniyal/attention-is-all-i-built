# Attention Is All You Need — pure Python

An educational implementation of the encoder–decoder Transformer from [“Attention Is All You Need”](https://arxiv.org/abs/1706.03762). The trainable reference and float-only inference path use only the Python standard library at runtime. `uv` manages the project environment.

This favors readable code and tiny configurations over speed. In particular, the scalar autodiff engine is not suitable for paper-scale training.

## Setup and tests

```sh
uv sync
uv run python -m unittest discover -s tests -v
```

## Train on parallel text

Prepare a UTF-8 TSV file with one source/target pair per line:

```text
hello world\tbonjour le monde
how are you\tcomment allez vous
```

Train a tiny model and write a JSON checkpoint containing weights, vocabulary, and optimizer state:

```sh
uv run transformer train \
  --data data/train.tsv \
  --output runs/tiny.json \
  --steps 500 \
  --d-model 8 --heads 2 --layers 1 --d-ff 16
```

The CLI builds a deterministic whitespace vocabulary from both sides of the training file. It reserves `<pad>`, `<bos>`, `<eos>`, and `<unk>`. Targets are shifted for teacher forcing. Adam uses the paper’s warmup/inverse-square-root schedule; label smoothing defaults to `0.1`. The whitespace tokenizer is for learning and is not equivalent to the paper’s subword preprocessing.

Continue training from a checkpoint, including its Adam moments and step count:

```sh
uv run transformer train --data data/train.tsv --resume runs/tiny.json \
  --output runs/tiny.json --steps 500
```

Translate and evaluate:

```sh
uv run transformer translate runs/tiny.json "hello world"
uv run transformer translate runs/tiny.json "hello world" --backend reference
uv run transformer evaluate runs/tiny.json --data data/dev.tsv
uv run transformer evaluate runs/tiny.json --data data/dev.tsv --backend reference
```

The float-only inference backend is used by default. Evaluation reports teacher-forced loss, position-aligned token accuracy, and exact sequence match. These are diagnostics, not BLEU. The CLI does not split or download datasets; prepare a separate development TSV yourself.

## Benchmark

```sh
uv run transformer benchmark runs/tiny.json "hello world" --repeats 10
```

The benchmark checks that reference and float-only inference produce the same greedy output before reporting local timings. It makes no universal speedup claim.

## Implemented architecture

- Sinusoidal positional encodings and `sqrt(d_model)` scaled token embeddings
- Scaled dot-product multi-head attention
- Encoder self-attention, decoder causal self-attention, and encoder–decoder cross-attention
- Position-wise ReLU feed-forward sublayers
- Residual connections, post-layer normalization, and configurable dropout
- Shared source/target embedding tied to the vocabulary projection
- Reverse-mode scalar autodiff, padding-aware cross entropy, label smoothing, Adam, and the Noam learning-rate schedule
- Greedy generation and resumable JSON checkpoints

The paper’s base model uses 6 encoder/decoder layers, 8 heads, `d_model=512`, `d_ff=2048`, and dropout `0.1`. Those settings are not practical with pure-Python scalar autodiff; start with tiny dimensions and short examples.
