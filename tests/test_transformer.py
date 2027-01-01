import math
import unittest

from transformer_from_scratch.autograd import Value
from transformer_from_scratch.model import Transformer, TransformerConfig
from transformer_from_scratch.optimized import OptimizedInference
from transformer_from_scratch.training import NoamAdam, sequence_loss, train_step


class AutogradTests(unittest.TestCase):
    def test_scalar_gradient(self) -> None:
        value = Value(3.0)
        result = value * value + 2.0 * value
        result.backward()
        self.assertAlmostEqual(result.data, 15.0)
        self.assertAlmostEqual(value.grad, 8.0)


class TransformerTests(unittest.TestCase):
    def make_model(self) -> Transformer:
        return Transformer(
            TransformerConfig(
                vocab_size=8,
                d_model=4,
                n_heads=2,
                n_layers=1,
                d_ff=8,
                max_length=8,
                dropout=0.0,
                seed=13,
            )
        )

    def test_forward_shape_and_finite_logits(self) -> None:
        model = self.make_model()
        encoded = model.encode([3, 4])
        logits = model([3, 4], [1, 5, 6])
        self.assertEqual(len(encoded), 2)
        self.assertTrue(all(len(vector) == model.config.d_model for vector in encoded))
        self.assertEqual(len(logits), 3)
        self.assertTrue(all(len(position) == 8 for position in logits))
        self.assertTrue(all(math.isfinite(value.data) for row in logits for value in row))

    def test_decoder_cannot_see_future_tokens(self) -> None:
        model = self.make_model()
        memory = model.encode([3, 4])
        first = model.decode([1, 5], memory)[0]
        second = model.decode([1, 6], memory)[0]
        for left, right in zip(first, second):
            self.assertAlmostEqual(left.data, right.data, places=12)

    def test_float_inference_matches_autodiff_reference(self) -> None:
        model = self.make_model()
        reference = model([3, 4], [1, 5])
        optimized = OptimizedInference(model)([3, 4], [1, 5])
        for reference_row, optimized_row in zip(reference, optimized):
            for reference_value, optimized_value in zip(reference_row, optimized_row):
                self.assertAlmostEqual(reference_value.data, optimized_value, places=10)

    def test_padding_mask_and_input_validation(self) -> None:
        model = self.make_model()
        logits = model(
            [3, 0],
            [1, 4],
            source_padding_mask=[False, True],
        )
        self.assertEqual(len(logits), 2)
        with self.assertRaises(ValueError):
            model([99], [1])

    def test_loss_backward_and_optimizer_update(self) -> None:
        model = self.make_model()
        parameters = model.parameters()
        before = [parameter.data for parameter in parameters]
        optimizer = NoamAdam(parameters, d_model=4, warmup_steps=4)
        loss = sequence_loss(model, [3, 4], [1, 3, 4, 2])
        loss.backward()
        self.assertTrue(any(parameter.grad != 0.0 for parameter in parameters))
        optimizer.step()
        self.assertTrue(any(old != parameter.data for old, parameter in zip(before, parameters)))

    def test_train_step_returns_finite_loss(self) -> None:
        model = self.make_model()
        optimizer = NoamAdam(model.parameters(), d_model=4, warmup_steps=4)
        loss = train_step(model, optimizer, [3], [1, 3, 2])
        self.assertTrue(math.isfinite(loss))
        self.assertEqual(optimizer.step_count, 1)


if __name__ == "__main__":
    unittest.main()
