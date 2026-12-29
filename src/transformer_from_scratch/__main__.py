"""Run a tiny synthetic copy-task training demo."""

from __future__ import annotations

import argparse

from .model import Transformer, TransformerConfig
from .training import NoamAdam, train_step


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a tiny pure-Python Transformer demo")
    parser.add_argument("--steps", type=int, default=20, help="number of training updates")
    args = parser.parse_args()
    if args.steps <= 0:
        parser.error("--steps must be positive")

    pad_id, bos_id, eos_id = 0, 1, 2
    source = [3, 4]
    target = [bos_id, *source, eos_id]
    config = TransformerConfig(
        vocab_size=5,
        d_model=4,
        n_heads=2,
        n_layers=1,
        d_ff=8,
        max_length=8,
        dropout=0.0,
        seed=7,
    )
    model = Transformer(config)
    optimizer = NoamAdam(model.parameters(), d_model=config.d_model, warmup_steps=10)

    for step in range(1, args.steps + 1):
        loss = train_step(model, optimizer, source, target, pad_id=pad_id)
        if step == 1 or step % 5 == 0 or step == args.steps:
            print(f"step {step:>4}/{args.steps} | loss {loss:.4f}")

    prediction = model.generate(
        source,
        bos_id=bos_id,
        eos_id=eos_id,
        max_new_tokens=5,
    )
    print(f"source token ids: {source}")
    print(f"generated ids:    {prediction}")
    print("This tiny scalar-autodiff implementation is for learning, not performance.")


if __name__ == "__main__":
    main()
