import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from transformer_from_scratch.cli import main


class CliWorkflowTests(unittest.TestCase):
    def run_cli(self, arguments: list[str]) -> str:
        output = io.StringIO()
        with (
            patch.object(sys, "argv", ["transformer", *arguments]),
            contextlib.redirect_stdout(output),
            self.assertRaises(SystemExit) as exit_info,
        ):
            main()
        self.assertEqual(exit_info.exception.code, 0)
        return output.getvalue()

    def test_train_translate_evaluate_and_benchmark(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            corpus = Path(directory) / "tiny.tsv"
            checkpoint = Path(directory) / "model.json"
            corpus.write_text("a b\tx y\nb\ty\n", encoding="utf-8")
            train_output = self.run_cli([
                "train", "--data", str(corpus), "--output", str(checkpoint),
                "--steps", "1", "--log-every", "1", "--d-model", "4",
                "--heads", "2", "--layers", "1", "--d-ff", "4",
                "--max-length", "8", "--warmup-steps", "4", "--label-smoothing", "0",
            ])
            self.assertIn("saved checkpoint", train_output)
            self.assertTrue(checkpoint.is_file())

            resume_output = self.run_cli([
                "train", "--data", str(corpus), "--resume", str(checkpoint),
                "--output", str(checkpoint), "--steps", "1", "--log-every", "1",
            ])
            self.assertIn("update      2", resume_output)

            translate_output = self.run_cli([
                "translate", str(checkpoint), "a", "--max-new-tokens", "3",
            ])
            self.assertIsInstance(translate_output, str)
            evaluate_output = self.run_cli([
                "evaluate", str(checkpoint), "--data", str(corpus),
            ])
            self.assertIn("exact sequence match", evaluate_output)
            benchmark_output = self.run_cli([
                "benchmark", str(checkpoint), "a", "--repeats", "1",
            ])
            self.assertIn("observed ratio", benchmark_output)


if __name__ == "__main__":
    unittest.main()
