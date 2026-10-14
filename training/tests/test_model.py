import unittest

try:
    import torch
except ModuleNotFoundError:
    torch = None


if torch is not None:
    import chess

    from training.nnue.features import feature_indices
    from training.nnue.model import (NnueModel, fold_factorizer, model_from_config,
                                     validate_training_architecture)
    from training.nnue.spec import (ACCUMULATOR_SIZE, FEATURE_COUNT, HIDDEN_SIZE,
                                    MAX_ACCUMULATOR_SIZE)


@unittest.skipUnless(torch is not None, "PyTorch is not installed")
class ModelTest(unittest.TestCase):
    def test_training_architecture_gate_requires_explicit_small_fixture_opt_in(self):
        self.assertFalse(validate_training_architecture(64, 16))
        self.assertFalse(validate_training_architecture(256, 32))
        self.assertFalse(validate_training_architecture(512, 32))
        self.assertFalse(validate_training_architecture(512, 16))
        self.assertTrue(validate_training_architecture(4, 8, allow_fixture=True))
        for pair in ((64, 32), (256, 16), (128, 16), (4, 16), (512, 8), (384, 32)):
            with self.subTest(pair=pair):
                with self.assertRaisesRegex(ValueError, "supported architecture"):
                    validate_training_architecture(*pair, allow_fixture=True)

    def test_512_width_is_within_v1_bounds_and_wider_is_rejected(self):
        self.assertEqual(MAX_ACCUMULATOR_SIZE, 512)
        for pair in ((513, 32), (1024, 32), (512, 33)):
            with self.subTest(pair=pair):
                with self.assertRaisesRegex(ValueError, "v1 bounds"):
                    validate_training_architecture(*pair)
        for hidden in (32, 16):
            with self.subTest(hidden=hidden):
                model = NnueModel(accumulator_size=512, hidden_size=hidden)
                self.assertEqual(tuple(model.white_transformer.weight.shape), (FEATURE_COUNT, 512))
                self.assertEqual(tuple(model.linear1.weight.shape), (hidden, 1024))
                board = chess.Board()
                white, black = feature_indices(board)
                with torch.no_grad():
                    single = model([white], [black], True)
                    bags = model([white, white], [black, black], [True, False])
                self.assertEqual(single.numel(), 1)
                self.assertEqual(bags.numel(), 2)
                self.assertTrue(torch.isfinite(bags).all())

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


    def test_tied_perspectives_give_identical_scores_for_mirrored_positions(self):
        board = chess.Board(
            "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3")
        mirrored = board.mirror()
        torch.manual_seed(3)
        model = NnueModel(FEATURE_COUNT, 8, 4, tied_perspectives=True)
        white, black = feature_indices(board)
        mirrored_white, mirrored_black = feature_indices(mirrored)
        with torch.no_grad():
            original = model([white], [black], board.turn)
            flipped = model([mirrored_white], [mirrored_black], mirrored.turn)
        self.assertTrue(torch.equal(original, flipped))

    def test_tied_perspectives_share_parameters_but_keep_export_keys(self):
        model = NnueModel(32, 4, 3, tied_perspectives=True)
        self.assertIs(model.white_transformer, model.black_transformer)
        self.assertIs(model.white_bias, model.black_bias)
        state = model.state_dict()
        self.assertIn("black_transformer.weight", state)
        self.assertTrue(torch.equal(state["white_transformer.weight"],
                                    state["black_transformer.weight"]))
        untied = NnueModel(32, 4, 3)
        self.assertEqual(sum(p.numel() for p in model.parameters()),
                         sum(p.numel() for p in untied.parameters()) - 32 * 4 - 4)

    def test_untied_default_initialisation_is_unchanged(self):
        torch.manual_seed(11)
        default = NnueModel(32, 4, 3)
        torch.manual_seed(11)
        explicit = NnueModel(32, 4, 3, tied_perspectives=False)
        for (name, left), (_, right) in zip(default.state_dict().items(),
                                            explicit.state_dict().items()):
            self.assertTrue(torch.equal(left, right), name)

    def test_model_from_config_reads_optional_flags(self):
        base = {"feature_count": 32, "accumulator_size": 4, "hidden_size": 3}
        plain = model_from_config(base)
        self.assertIsNot(plain.white_transformer, plain.black_transformer)
        self.assertIsNone(plain.factor_transformer)
        tied = model_from_config({**base, "tied_perspectives": True})
        self.assertIs(tied.white_transformer, tied.black_transformer)
        self.assertIsNotNone(model_from_config({**base, "factorizer": True})
                             .factor_transformer)

    def test_folded_factorizer_matches_factorized_model_output(self):
        board = chess.Board(
            "r2q1rk1/pp2bppp/2n1pn2/3p4/3P4/2NBPN2/PP3PPP/R2Q1RK1 b - - 3 10")
        white, black = feature_indices(board)
        for tied in (False, True):
            with self.subTest(tied=tied):
                torch.manual_seed(5)
                model = NnueModel(FEATURE_COUNT, 8, 4, tied_perspectives=tied,
                                  factorizer=True)
                with torch.no_grad():
                    model.factor_transformer.weight.uniform_(-0.01, 0.01)
                plain = NnueModel(FEATURE_COUNT, 8, 4)
                plain.load_state_dict(fold_factorizer(model.state_dict()))
                with torch.no_grad():
                    expected = model([white], [black], board.turn)
                    observed = plain([white], [black], board.turn)
                self.assertTrue(torch.allclose(expected, observed, rtol=0.0, atol=1e-6))

    def test_factorizer_starts_at_zero_and_leaves_default_rng_untouched(self):
        torch.manual_seed(13)
        plain = NnueModel(32, 4, 3)
        torch.manual_seed(13)
        factored = NnueModel(32, 4, 3, factorizer=True)
        self.assertTrue(torch.equal(factored.factor_transformer.weight,
                                    torch.zeros_like(factored.factor_transformer.weight)))
        for name, value in plain.state_dict().items():
            self.assertTrue(torch.equal(value, factored.state_dict()[name]), name)

    def test_fold_factorizer_is_identity_without_factor_weights(self):
        state = NnueModel(32, 4, 3).state_dict()
        folded = fold_factorizer(state)
        self.assertEqual(set(folded), set(state))
        for name, value in state.items():
            self.assertTrue(torch.equal(folded[name], value), name)

if __name__ == "__main__":
    unittest.main()
