import io
import json
import math
import random
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from training import spsa


def params(**overrides):
    base = [
        {"name": "Alpha", "value": 50, "min": 0, "max": 200, "c_end": 10, "r_end": 0.002},
        {"name": "Beta", "value": 3, "min": 1, "max": 6, "c_end": 1, "r_end": 0.002},
    ]
    for entry in base:
        entry.update(overrides.get(entry["name"], {}))
    return base


def strip_timing(history):
    return [{key: value for key, value in record.items() if key != "seconds"}
            for record in history]


class FakeMatch:
    """Deterministic stand-in for a match: plus wins when it is closer to a target."""

    def __init__(self, targets, pairs=2):
        self.targets = targets
        self.games = 2 * pairs
        self.calls = []

    def __call__(self, plus, minus, k):
        self.calls.append((dict(plus), dict(minus), k))
        distance = lambda values: sum(abs(values[n] - t) for n, t in self.targets.items())
        plus_d, minus_d = distance(plus), distance(minus)
        if plus_d < minus_d:
            return {"wins": self.games - 1, "draws": 1, "losses": 0}
        if plus_d > minus_d:
            return {"wins": 0, "draws": 1, "losses": self.games - 1}
        return {"wins": 0, "draws": self.games, "losses": 0}


class GainScheduleTest(unittest.TestCase):
    def test_final_gains_match_c_end_and_r_end(self):
        state = spsa.new_state(params(), 250, seed=1)
        self.assertAlmostEqual(state["A"], 25.0)
        for name, (a_k, c_k) in spsa.gains(state, 249).items():
            spec = next(p for p in params() if p["name"] == name)
            self.assertAlmostEqual(c_k, spec["c_end"])
            self.assertAlmostEqual(a_k / c_k ** 2, spec["r_end"])
        # Both gains decrease over the run.
        first, last = spsa.gains(state, 0)["Alpha"], spsa.gains(state, 249)["Alpha"]
        self.assertGreater(first[0], last[0])
        self.assertGreater(first[1], last[1])

    def test_fishtest_constants(self):
        state = spsa.new_state(params(), 100)
        self.assertEqual((state["alpha"], state["gamma"]), (0.602, 0.101))
        spec = state["params"][0]
        self.assertAlmostEqual(spec["c"], 10 * 100 ** 0.101)
        self.assertAlmostEqual(spec["a"], 0.002 * 100 * (10 + 100) ** 0.602)


class UpdateTest(unittest.TestCase):
    def test_one_step_moves_theta_by_a_over_c_times_result(self):
        state = spsa.new_state(params(), 10, seed=7)
        drawn = spsa.perturbation(state, 0)
        record = spsa.step(state, lambda plus, minus, k: {"wins": 3, "draws": 2, "losses": 1})
        self.assertEqual(record["delta"], drawn["delta"])
        self.assertEqual((record["plus"], record["minus"]), (drawn["plus"], drawn["minus"]))
        for spec in params():
            a_k, c_k = spsa.gains(state, 0)[spec["name"]]
            expected = spec["value"] + a_k / c_k * 2 * drawn["delta"][spec["name"]]
            self.assertAlmostEqual(state["theta"][spec["name"]], expected)
        self.assertEqual(state["iteration"], 1)
        self.assertEqual(len(state["history"]), 1)

    def test_perturbation_is_symmetric_and_seeded(self):
        state = spsa.new_state(params(), 10, seed=3)
        first = spsa.perturbation(state, 4)
        self.assertEqual(first, spsa.perturbation(state, 4))
        other = spsa.new_state(params(), 10, seed=4)
        deltas = [spsa.perturbation(state, k)["delta"] for k in range(10)]
        other_deltas = [spsa.perturbation(other, k)["delta"] for k in range(10)]
        self.assertNotEqual(deltas, other_deltas)
        for name, sign in first["delta"].items():
            self.assertIn(sign, (-1, 1))
            # plus is on the delta side of theta, minus on the other.
            if name == "Alpha":
                self.assertEqual(math.copysign(1, first["plus"][name] - 50), sign)
                self.assertEqual(math.copysign(1, 50 - first["minus"][name]), sign)

    def test_converges_toward_better_values(self):
        state = spsa.new_state(params(Alpha={"r_end": 0.01}), 300, seed=11)
        fake = FakeMatch({"Alpha": 130})
        spsa.run(state, fake, log=lambda *a, **k: None)
        self.assertEqual(len(fake.calls), 300)
        self.assertGreater(state["theta"]["Alpha"], 100)
        self.assertLess(abs(state["theta"]["Alpha"] - 130), 30)
        self.assertEqual(spsa.rounded_theta(state)["Alpha"], round(state["theta"]["Alpha"]))

    def test_no_signal_leaves_theta_unchanged(self):
        state = spsa.new_state(params(), 20, seed=2)
        spsa.run(state, lambda *_: {"wins": 2, "draws": 0, "losses": 2},
                 log=lambda *a, **k: None)
        self.assertEqual(state["theta"], {"Alpha": 50, "Beta": 3})


class ClampRoundTest(unittest.TestCase):
    def test_round_value_bounds_and_expectation(self):
        rng = random.Random(0)
        values = [spsa.round_value(2.25, 1, 6, rng) for _ in range(4000)]
        self.assertEqual(set(values), {2, 3})
        self.assertAlmostEqual(sum(values) / len(values), 2.25, delta=0.03)
        self.assertEqual(spsa.round_value(-5.0, 1, 6, rng), 1)
        self.assertEqual(spsa.round_value(6.9, 1, 6, rng), 6)
        self.assertEqual(spsa.round_value(4.0, 1, 6, rng), 4)

    def test_engine_values_and_theta_stay_in_range(self):
        state = spsa.new_state(params(Beta={"value": 6}), 30, seed=5)
        for k in range(30):
            drawn = spsa.perturbation(state, k)
            for spec in state["params"]:
                for side in ("plus", "minus"):
                    value = drawn[side][spec["name"]]
                    self.assertIsInstance(value, int)
                    self.assertTrue(spec["min"] <= value <= spec["max"])
        # A huge result pushes theta to the bounds, never past them.
        theta = spsa.apply_result(state, 0, {"Alpha": 1, "Beta": -1}, 10 ** 9)
        self.assertEqual(theta, {"Alpha": 200, "Beta": 1})

    def test_validate_params(self):
        with self.assertRaises(ValueError):
            spsa.validate_params(params(Alpha={"value": 201}))
        with self.assertRaises(ValueError):
            spsa.validate_params(params() + params()[:1])
        with self.assertRaises(ValueError):
            spsa.validate_params(params(Beta={"c_end": 0}))
        engine_json = {"tunable": True, "params": params()}
        self.assertEqual([p["name"] for p in spsa.validate_params(engine_json)], ["Alpha", "Beta"])
        self.assertEqual([p["name"] for p in spsa.select_params(params(), "beta")], ["Beta"])
        with self.assertRaises(ValueError):
            spsa.select_params(params(), "Gamma")


class ResumeTest(unittest.TestCase):
    def test_resume_matches_uninterrupted_run(self):
        quiet = lambda *a, **k: None
        straight = spsa.new_state(params(), 6, seed=9)
        spsa.run(straight, FakeMatch({"Alpha": 80, "Beta": 5}), log=quiet)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.json"
            partial = spsa.new_state(params(), 6, seed=9)
            fake = FakeMatch({"Alpha": 80, "Beta": 5})
            for _ in range(2):
                spsa.step(partial, fake)
            spsa.write_json(path, partial)
            resumed = spsa.load_state(path)
            self.assertEqual(resumed["iteration"], 2)
            log = io.StringIO()
            with redirect_stdout(log):
                spsa.run(resumed, fake, state_path=path)
            self.assertIn("iteration 6/6", log.getvalue())
            on_disk = spsa.load_state(path)
        self.assertEqual(resumed["theta"], straight["theta"])
        self.assertEqual(strip_timing(resumed["history"]), strip_timing(straight["history"]))
        self.assertEqual(on_disk["iteration"], 6)
        self.assertEqual(on_disk["theta"], straight["theta"])
        with self.assertRaises(ValueError):
            spsa.step(resumed, fake)


class MatchPlayerTest(unittest.TestCase):
    def test_games_use_match_harness_with_paired_openings(self):
        calls = []

        def fake_run_game(chess, engine_module, pgn_module, engine_a, engine_b, number,
                          white_is_a, args, opening_fen=None, registry=None):
            calls.append((number, white_is_a, opening_fen, list(args.engine_a_option),
                          list(args.engine_b_option), args.tc, args.depth, args.seed))
            # Engine A (theta+) wins with white, draws with black.
            result = "1-0" if white_is_a else "1/2-1/2"
            return {"game": number, "white": "engine-a" if white_is_a else "engine-b",
                    "result": result, "crash": False, "illegal_move": False,
                    "time_forfeit": False, "evaluator_fallback": False,
                    "termination": "checkmate", "error": ""}

        saved = spsa.match.load_dependencies, spsa.match.run_game
        spsa.match.load_dependencies = lambda: (None, None, None)
        spsa.match.run_game = fake_run_game
        try:
            args = spsa.build_parser().parse_args([
                "--engine", "engine", "--pairs-per-iteration", "3", "--tc", "1+0.01",
                "--option", "Hash=8"])
            play = spsa.match_player(args)
            outcome = play({"Alpha": 60}, {"Alpha": 40}, 2)
        finally:
            spsa.match.load_dependencies, spsa.match.run_game = saved
        self.assertEqual((outcome["wins"], outcome["draws"], outcome["losses"]), (3, 3, 0))
        self.assertEqual(len(calls), 6)
        for first, second in zip(calls[::2], calls[1::2]):
            self.assertEqual(first[2], second[2])          # same opening
            self.assertNotEqual(first[1], second[1])       # colours swapped
        number, _, _, a_options, b_options, tc, depth, seed = calls[0]
        self.assertEqual(a_options, [("Hash", "8"), ("Alpha", 60)])
        self.assertEqual(b_options, [("Hash", "8"), ("Alpha", 40)])
        self.assertEqual((tc, depth, seed), ((1.0, 0.01), 64, 2))


class EmitCppTest(unittest.TestCase):
    def test_emit_from_state(self):
        state = spsa.new_state(params(), 4, seed=1)
        state["theta"] = {"Alpha": 61.6, "Beta": 3.2}
        text = spsa.emit_cpp(json.loads(json.dumps(state)))
        lines = text.splitlines()
        self.assertEqual(len(lines), 2)
        self.assertTrue(lines[0].startswith("    X(Alpha,"))
        self.assertIn("   62,", lines[0])
        self.assertIn("/* was 50 */", lines[0])
        self.assertTrue(lines[0].endswith("\\"))
        self.assertNotIn("was", lines[1])
        self.assertFalse(lines[1].endswith("\\"))

    def test_cli_emit_from_output(self):
        state = spsa.new_state(params(), 4)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "out.json"
            spsa.write_json(path, spsa.final_output(state))
            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(spsa.main(["--emit-cpp", str(path)]), 0)
        self.assertIn("X(Beta,", out.getvalue())


if __name__ == "__main__":
    unittest.main()
