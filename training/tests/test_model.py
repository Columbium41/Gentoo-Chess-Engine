import unittest

try:
    import torch
except ModuleNotFoundError:
    torch = None


if torch is not None:
    from training.nnue.model import NnueModel, validate_training_architecture
    from training.nnue.spec import ACCUMULATOR_SIZE, FEATURE_COUNT, HIDDEN_SIZE


@unittest.skipUnless(torch is not None, "PyTorch is not installed")
class ModelTest(unittest.TestCase):
    def test_training_architecture_gate_requires_explicit_small_fixture_opt_in(self):
        self.assertFalse(validate_training_architecture(64, 16))
        self.assertFalse(validate_training_architecture(256, 32))
        self.assertTrue(validate_training_architecture(4, 8, allow_fixture=True))
        for pair in ((64, 32), (256, 16), (128, 16), (4, 16)):
            with self.subTest(pair=pair):
                with self.assertRaisesRegex(ValueError, "supported architecture"):
                    validate_training_architecture(*pair, allow_fixture=True)

    def test_embedding_bag_accumulation_matches_values_and_gradients(self):
        torch.manual_seed(23)
        model = NnueModel(feature_count=32, accumulator_size=4, hidden_size=3)
        inputs = [[1, 4, 7], [], [2, 5]]
        bias = model.white_bias
        observed = model._accumulate(model.white_transformer, bias, inputs)
        observed.sum().backward()
        observed_weight_grad = model.white_transformer.weight.grad.clone()
        observed_bias_grad = bias.grad.clone()

        reference = NnueModel(feature_count=32, accumulator_size=4, hidden_size=3)
        reference.load_state_dict(model.state_dict())
        reference_rows = [reference.white_transformer(torch.tensor(row)).sum(dim=0)
                          if row else torch.zeros_like(reference.white_bias)
                          for row in inputs]
        expected = torch.clamp(torch.stack(reference_rows) + reference.white_bias,
                               min=0.0, max=1.0)
        expected.sum().backward()

        self.assertTrue(torch.allclose(observed.detach(), expected.detach(),
                                       rtol=0.0, atol=1e-7))
        self.assertTrue(torch.allclose(observed_weight_grad,
                                       reference.white_transformer.weight.grad,
                                       rtol=0.0, atol=1e-7))
        self.assertTrue(torch.allclose(observed_bias_grad, reference.white_bias.grad,
                                       rtol=0.0, atol=1e-7))

    def test_fresh_position_accumulators_are_not_clipped(self):
        torch.manual_seed(17)
        model = NnueModel()
        active = list(range(30))
        for transformer, bias in (
            (model.white_transformer, model.white_bias),
            (model.black_transformer, model.black_bias),
        ):
            raw = transformer(torch.tensor(active)).sum(dim=0) + bias
            interior = ((raw > 0.0) & (raw < 1.0)).float().mean().item()
            self.assertGreater(interior, 0.9)

    def test_default_model_has_reference_dimensions(self):
        model = NnueModel()
        self.assertEqual(model.white_transformer.num_embeddings, FEATURE_COUNT)
        self.assertEqual(model.black_transformer.num_embeddings, FEATURE_COUNT)
        self.assertEqual(model.white_transformer.embedding_dim, ACCUMULATOR_SIZE)
        self.assertEqual(model.linear1.in_features, ACCUMULATOR_SIZE * 2)
        self.assertEqual(model.linear1.out_features, HIDDEN_SIZE)
        self.assertEqual(model.linear2.in_features, HIDDEN_SIZE)
        self.assertEqual(model.linear2.out_features, HIDDEN_SIZE)
        self.assertEqual(model.output.out_features, 1)

        result = model([[0, 1]], [[2, 3]])
        self.assertEqual(tuple(result.shape), (1, 1))

    def test_model_overfits_deterministic_tiny_dataset(self):
        torch.manual_seed(7)
        model = NnueModel(feature_count=16, accumulator_size=4, hidden_size=8)
        white = [[0], [1], [2], [3]]
        black = [[4], [5], [6], [7]]
        target = torch.tensor([[0.15], [0.35], [0.65], [0.85]])
        optimizer = torch.optim.Adam(model.parameters(), lr=0.03)
        loss_function = torch.nn.MSELoss()

        with torch.no_grad():
            initial = loss_function(model(white, black), target).item()
        for _ in range(250):
            optimizer.zero_grad()
            loss = loss_function(model(white, black), target)
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            final = loss_function(model(white, black), target).item()
        self.assertLess(final, initial * 0.1)

    def test_tiny_golden_fixture_matches_cpp_reference(self):
        model = NnueModel(feature_count=40960, accumulator_size=4, hidden_size=2)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
            model.white_transformer.weight[2572, 0] = 1.0
            model.black_transformer.weight[2572, 1] = 1.0
            model.linear1.weight[0, 0] = 1.0
            model.linear1.weight[1, 1] = 1.0
            model.linear2.weight[0, 0] = 1.0
            model.linear2.weight[1, 1] = 1.0
            model.output.weight[0, 0] = 1.0
            model.output.weight[0, 1] = 2.0

        white_to_move = model([[2572]], [[2572]], side_to_move=True)
        black_to_move = model([[2572]], [[2572]], side_to_move=False)
        self.assertAlmostEqual(white_to_move.item(), 1.0, places=6)
        self.assertAlmostEqual(black_to_move.item(), 2.0, places=6)


if __name__ == "__main__":
    unittest.main()
