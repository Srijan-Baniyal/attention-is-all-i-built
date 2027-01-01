import tempfile
import unittest
from pathlib import Path

from transformer_from_scratch.checkpoint import load_checkpoint, save_checkpoint
from transformer_from_scratch.data import read_parallel_tsv
from transformer_from_scratch.model import Transformer, TransformerConfig
from transformer_from_scratch.tokenizer import Vocabulary
from transformer_from_scratch.training import NoamAdam, train_step


class DataWorkflowTests(unittest.TestCase):
    def test_tsv_loader_and_vocabulary_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            corpus = Path(directory) / "tiny.tsv"
            corpus.write_text("hello world\tbonjour monde\n\n", encoding="utf-8")
            examples = read_parallel_tsv(corpus)
            self.assertEqual(len(examples), 1)
            self.assertEqual((examples[0].source, examples[0].target), ("hello world", "bonjour monde"))

            vocabulary = Vocabulary.build([examples[0].source, examples[0].target])
            encoded = vocabulary.encode("hello missing")
            self.assertEqual(encoded[-1], vocabulary.eos_id)
            self.assertEqual(vocabulary.decode(encoded), "hello <unk>")
            self.assertEqual(Vocabulary.from_dict(vocabulary.to_dict()).tokens, vocabulary.tokens)

    def test_tsv_loader_reports_bad_rows(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            corpus = Path(directory) / "bad.tsv"
            corpus.write_text("missing-tab\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "separated by a tab"):
                read_parallel_tsv(corpus)

    def test_checkpoint_restores_weights_vocabulary_and_optimizer(self) -> None:
        vocabulary = Vocabulary.build(["a b", "c"])
        config = TransformerConfig(
            vocab_size=len(vocabulary.tokens),
            d_model=4,
            n_heads=2,
            n_layers=1,
            d_ff=8,
            max_length=8,
            seed=11,
        )
        model = Transformer(config)
        optimizer = NoamAdam(model.parameters(), d_model=4, warmup_steps=4)
        source = vocabulary.encode("a")
        target = vocabulary.encode("b", bos=True)
        train_step(model, optimizer, source, target)
        expected_weights = [parameter.data for parameter in model.parameters()]

        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "nested" / "model.json"
            save_checkpoint(checkpoint, model, vocabulary, optimizer)
            restored, restored_vocab, restored_optimizer = load_checkpoint(
                checkpoint,
                restore_optimizer=True,
            )

        self.assertEqual(restored_vocab.tokens, vocabulary.tokens)
        self.assertEqual([parameter.data for parameter in restored.parameters()], expected_weights)
        self.assertIsNotNone(restored_optimizer)
        assert restored_optimizer is not None
        self.assertEqual(restored_optimizer.step_count, optimizer.step_count)
        self.assertEqual(restored_optimizer.first_moment, optimizer.first_moment)


if __name__ == "__main__":
    unittest.main()
