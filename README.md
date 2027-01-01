# Attention Is All You Need — Rust inference

A standalone, educational encoder–decoder Transformer inference implementation in Rust. It uses only the Rust standard library and deterministic toy weights; it does not train or load Python checkpoints, so its output is not a trained translation.

## Included

- Sinusoidal positional encodings and scaled token embeddings
- Multi-head scaled dot-product attention
- Encoder self-attention, causal decoder self-attention, and encoder–decoder attention
- ReLU feed-forward layers, residual connections, and post-layer normalization
- Greedy autoregressive decoding
- Deterministic initialization and tests for masking, shapes, and invalid inputs

The implementation uses `Vec<f64>` operations for clarity rather than optimized tensor kernels. All Cargo files and Rust sources are at the repository root (`Cargo.toml`, `Cargo.lock`, and `src/`).

## Build and test

Run these commands from the repository root:

```sh
cargo test --offline
cargo run --offline
```

## Library API

```rust
use educational_transformer::{Config, Transformer};

let model = Transformer::new(Config::default())?;
let memory = model.encode(&[1, 2, 3])?;
let next_token_scores = model.logits(&[1, 2, 3], &[0])?;
let generated = model.greedy_decode(&[1, 2, 3], 0, 2, 8)?;
# let _ = (memory, next_token_scores, generated);
# Ok::<(), String>(())
```

`logits` returns one vocabulary-logit vector per target-prefix position. `greedy_decode` returns generated IDs without the initial BOS and stops after including EOS, if EOS is selected.

The CLI runs a tiny deterministic smoke demo and prints token IDs. Its output is not meaningful language until a training implementation and learned weights are provided.
