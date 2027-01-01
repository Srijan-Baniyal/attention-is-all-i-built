"""Command-line training, evaluation, and translation workflows."""

from __future__ import annotations

import argparse
import random
import sys
import time

from .checkpoint import load_checkpoint, save_checkpoint
from .data import ParallelExample, read_parallel_tsv
from .model import Transformer, TransformerConfig
from .optimized import OptimizedInference
from .tokenizer import Vocabulary
from .training import NoamAdam, sequence_loss, train_step


def _encoded_pair(vocabulary: Vocabulary, example: ParallelExample) -> tuple[list[int], list[int]]:
    return vocabulary.encode(example.source), vocabulary.encode(example.target, bos=True)


def _validate_lengths(examples: list[ParallelExample], vocabulary: Vocabulary, max_length: int) -> None:
    for index, example in enumerate(examples, start=1):
        source, target = _encoded_pair(vocabulary, example)
        if len(source) > max_length or len(target) > max_length:
            raise ValueError(
                f"example {index} exceeds max_length={max_length} "
                f"(source={len(source)}, target={len(target)})"
            )


def _train(args: argparse.Namespace) -> int:
    examples = read_parallel_tsv(args.data)
    if args.resume:
        model, vocabulary, optimizer = load_checkpoint(args.resume, restore_optimizer=True)
        if optimizer is None:
            optimizer = NoamAdam(
                model.parameters(),
                d_model=model.config.d_model,
                warmup_steps=args.warmup_steps,
            )
        if args.max_length < model.config.max_length:
            print("note: resume uses max_length from the checkpoint", file=sys.stderr)
    else:
        vocabulary = Vocabulary.build(
            [text for example in examples for text in (example.source, example.target)],
            min_frequency=args.min_frequency,
        )
        config = TransformerConfig(
            vocab_size=len(vocabulary.tokens),
            d_model=args.d_model,
            n_heads=args.heads,
            n_layers=args.layers,
            d_ff=args.d_ff,
            max_length=args.max_length,
            dropout=args.dropout,
            seed=args.seed,
        )
        model = Transformer(config)
        optimizer = NoamAdam(
            model.parameters(),
            d_model=config.d_model,
            warmup_steps=args.warmup_steps,
        )

    _validate_lengths(examples, vocabulary, model.config.max_length)
    rng = random.Random(args.seed)
    order = list(range(len(examples)))
    total_loss = 0.0
    for update in range(1, args.steps + 1):
        if (update - 1) % len(order) == 0:
            rng.shuffle(order)
        example = examples[order[(update - 1) % len(order)]]
        source_ids, target_ids = _encoded_pair(vocabulary, example)
        loss = train_step(
            model,
            optimizer,
            source_ids,
            target_ids,
            pad_id=vocabulary.pad_id,
            label_smoothing=args.label_smoothing,
        )
        total_loss += loss
        if update == 1 or update % args.log_every == 0 or update == args.steps:
            print(
                f"update {optimizer.step_count:>6} | loss {loss:.4f} "
                f"| mean {total_loss / update:.4f} | lr {optimizer.learning_rate():.6g}"
            )

    save_checkpoint(args.output, model, vocabulary, optimizer)
    print(f"saved checkpoint: {args.output}")
    print(f"vocabulary: {len(vocabulary.tokens)} tokens | examples: {len(examples)}")
    return 0


def _generate(model: Transformer, vocabulary: Vocabulary, source_ids: list[int], max_new_tokens: int, backend: str) -> list[int]:
    generator = OptimizedInference(model) if backend == "optimized" else model
    return generator.generate(
        source_ids,
        bos_id=vocabulary.bos_id,
        eos_id=vocabulary.eos_id,
        max_new_tokens=max_new_tokens,
    )


def _translate(args: argparse.Namespace) -> int:
    model, vocabulary, _ = load_checkpoint(args.checkpoint)
    source_ids = vocabulary.encode(args.text)
    prediction = _generate(model, vocabulary, source_ids, args.max_new_tokens, args.backend)
    print(vocabulary.decode(prediction))
    return 0


def _evaluate(args: argparse.Namespace) -> int:
    model, vocabulary, _ = load_checkpoint(args.checkpoint)
    examples = read_parallel_tsv(args.data)
    _validate_lengths(examples, vocabulary, model.config.max_length)
    exact = 0
    correct_tokens = 0
    total_tokens = 0
    total_loss = 0.0
    for example in examples:
        source_ids, target_ids = _encoded_pair(vocabulary, example)
        prediction = _generate(
            model,
            vocabulary,
            source_ids,
            model.config.max_length - 1,
            args.backend,
        )
        expected = target_ids[1:]
        exact += prediction == expected
        for index in range(max(len(prediction), len(expected))):
            total_tokens += 1
            if index < len(prediction) and index < len(expected) and prediction[index] == expected[index]:
                correct_tokens += 1
        total_loss += sequence_loss(
            model,
            source_ids,
            target_ids,
            pad_id=vocabulary.pad_id,
            training=False,
        ).data

    print(f"examples: {len(examples)}")
    print(f"mean teacher-forced loss: {total_loss / len(examples):.4f}")
    print(f"token accuracy (position-aligned): {correct_tokens / max(total_tokens, 1):.2%}")
    print(f"exact sequence match: {exact / len(examples):.2%}")
    return 0


def _benchmark(args: argparse.Namespace) -> int:
    model, vocabulary, _ = load_checkpoint(args.checkpoint)
    source_ids = vocabulary.encode(args.text)
    max_new_tokens = min(32, model.config.max_length - 1)
    optimized = OptimizedInference(model)
    reference_result = model.generate(
        source_ids,
        bos_id=vocabulary.bos_id,
        eos_id=vocabulary.eos_id,
        max_new_tokens=max_new_tokens,
    )
    optimized_result = optimized.generate(
        source_ids,
        bos_id=vocabulary.bos_id,
        eos_id=vocabulary.eos_id,
        max_new_tokens=max_new_tokens,
    )
    if reference_result != optimized_result:
        raise RuntimeError("reference and optimized inference produced different token IDs")

    timings: list[tuple[str, float]] = []
    for name, generator in (("reference", model), ("optimized", optimized)):
        start = time.perf_counter()
        for _ in range(args.repeats):
            generator.generate(
                source_ids,
                bos_id=vocabulary.bos_id,
                eos_id=vocabulary.eos_id,
                max_new_tokens=max_new_tokens,
            )
        timings.append((name, (time.perf_counter() - start) / args.repeats))

    print(f"decoded token IDs: {reference_result}")
    for name, seconds in timings:
        print(f"{name:>9}: {seconds * 1000:.3f} ms / sentence")
    if timings[1][1] > 0:
        print(f"observed ratio: {timings[0][1] / timings[1][1]:.2f}x (this machine and input only)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="transformer", description="Pure-Python Transformer tools")
    commands = parser.add_subparsers(dest="command", required=True)

    train_parser = commands.add_parser("train", help="train on a tab-separated parallel corpus")
    train_parser.add_argument("--data", required=True, help="UTF-8 TSV: source<TAB>target per line")
    train_parser.add_argument("--output", default="transformer.json", help="checkpoint output path")
    train_parser.add_argument("--resume", help="resume weights and optimizer from a checkpoint")
    train_parser.add_argument("--steps", type=int, default=100, help="number of additional update steps")
    train_parser.add_argument("--log-every", type=int, default=10)
    train_parser.add_argument("--d-model", type=int, default=8)
    train_parser.add_argument("--heads", type=int, default=2)
    train_parser.add_argument("--layers", type=int, default=1)
    train_parser.add_argument("--d-ff", type=int, default=16)
    train_parser.add_argument("--max-length", type=int, default=64)
    train_parser.add_argument("--dropout", type=float, default=0.0)
    train_parser.add_argument("--label-smoothing", type=float, default=0.1)
    train_parser.add_argument("--warmup-steps", type=int, default=4000)
    train_parser.add_argument("--min-frequency", type=int, default=1)
    train_parser.add_argument("--seed", type=int, default=0)
    train_parser.set_defaults(handler=_train)

    translate_parser = commands.add_parser("translate", help="greedy-decode one source sentence")
    translate_parser.add_argument("checkpoint")
    translate_parser.add_argument("text")
    translate_parser.add_argument("--max-new-tokens", type=int, default=64)
    translate_parser.add_argument("--backend", choices=("reference", "optimized"), default="optimized")
    translate_parser.set_defaults(handler=_translate)

    evaluate_parser = commands.add_parser("evaluate", help="evaluate a checkpoint on a TSV corpus")
    evaluate_parser.add_argument("checkpoint")
    evaluate_parser.add_argument("--data", required=True)
    evaluate_parser.add_argument("--backend", choices=("reference", "optimized"), default="optimized")
    evaluate_parser.set_defaults(handler=_evaluate)

    benchmark_parser = commands.add_parser("benchmark", help="compare reference and float-only Python inference")
    benchmark_parser.add_argument("checkpoint")
    benchmark_parser.add_argument("text")
    benchmark_parser.add_argument("--repeats", type=int, default=3)
    benchmark_parser.set_defaults(handler=_benchmark)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.command == "train":
        if args.steps <= 0 or args.log_every <= 0 or args.warmup_steps <= 0:
            parser.error("steps, log-every, and warmup-steps must be positive")
        if min(args.d_model, args.heads, args.layers, args.d_ff, args.max_length) <= 0:
            parser.error("model dimensions and max-length must be positive")
        if args.d_model % args.heads:
            parser.error("d-model must be divisible by heads")
        if not 0.0 <= args.dropout < 1.0 or not 0.0 <= args.label_smoothing < 1.0:
            parser.error("dropout and label-smoothing must be in [0, 1)")
    elif args.command == "translate" and args.max_new_tokens <= 0:
        parser.error("max-new-tokens must be positive")
    elif args.command == "benchmark" and args.repeats <= 0:
        parser.error("repeats must be positive")
    try:
        raise SystemExit(args.handler(args))
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(2, f"error: {error}\n")
