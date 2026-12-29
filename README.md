# Attention Is All You Need — pure Python

An educational implementation of the encoder–decoder Transformer from [“Attention Is All You Need”](https://arxiv.org/abs/1706.03762).

The model and its scalar automatic-differentiation engine use only the Python standard library: **there are no runtime dependencies**. `uv` manages the project environment and commands. This implementation favors readable code and tiny configurations over speed; it is not suitable for training a paper-scale model.

## Run it

```sh
uv sync
uv run transformer-demo
uv run python -m unittest discover -s tests -v
```

The demo trains a tiny model on a synthetic copy task. It is a smoke test and learning aid, not a translation-quality example.

## Use the model

Tokens are integer IDs. Reserve an ID for padding and (for generation) beginning/end tokens. Source and target share a vocabulary in this implementation, which allows the input embedding and output projection weights to be tied as in the paper.

```python
from transformer_from_scratch import Transformer, TransformerConfig

config = TransformerConfig(
    vocab_size=100,
    d_model=16,
    n_heads=2,
    n_layers=2,
    d_ff=32,
    max_length=128,
)
model = Transformer(config)

# Teacher-forced decoder inputs: target sequence shifted right.
logits = model(source_ids=[4, 9, 2], target_input_ids=[1, 7, 8])

# Train one source/target example (target includes BOS ... EOS).
from transformer_from_scratch import NoamAdam, train_step
optimizer = NoamAdam(model.parameters(), d_model=config.d_model, warmup_steps=4000)
loss = train_step(model, optimizer, [4, 9, 2], [1, 7, 8, 2], pad_id=0)

# Greedy autoregressive generation.
output_ids = model.generate([4, 9, 2], bos_id=1, eos_id=2, max_new_tokens=32)
```

`sequence_loss` supports optional label smoothing; `NoamAdam` implements Adam with the paper’s warmup/inverse-square-root learning-rate schedule. The implementation processes one unpadded or explicitly masked example at a time. Use `source_padding_mask` and `target_padding_mask` when passing padded sequences.

## What is implemented

- Sinusoidal positional encodings
- Scaled dot-product multi-head attention
- Encoder self-attention and decoder causal self-attention
- Encoder–decoder cross-attention
- Position-wise ReLU feed-forward layers
- Residual connections, post-layer normalization, and configurable dropout
- Tied input/output token embeddings
- A tiny reverse-mode scalar autodiff engine, cross-entropy, and Adam/Noam schedule
- Greedy autoregressive decoding

The default config is deliberately tiny. The paper’s base configuration uses 6 encoder and decoder layers, 8 heads, `d_model=512`, `d_ff=2048`, dropout `0.1`, and label smoothing `0.1`; that scale is impractical with this pure-Python scalar autodiff engine.
