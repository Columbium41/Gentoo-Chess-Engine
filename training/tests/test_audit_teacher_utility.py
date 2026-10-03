import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import chess

from training.nnue.audit import (
    _capture_outcomes,
    _capture_pairs,
    _historical_material_direction,
    _teacher_summary,
    main as audit_main,
)
from training.nnue.sample_positions import zobrist_key
from training.teacher import MATE_SCORE_CP, TeacherScore, normalise_score
from training.tests.test_audit_bounded_provenance import ConstantModel, toy_audit_inputs


def cp(value, depth=4):
    return TeacherScore(value, normalise_score(value), depth, "cp", value)


def mate(value, depth=4):
    """UCI `mate value` for the side to move, as UciTeacher.score reports it."""
    return TeacherScore(MATE_SCORE_CP if value > 0 else -MATE_SCORE_CP,
                        1.0 if value > 0 else -1.0, depth, "mate", value)


class FakeTeacher:
    """Returns scripted scores by FEN; terminal positions follow UciTeacher's contract."""

    def __init__(self, scores, depth=4):
        self.scores, self.depth, self.calls = scores, depth, []

    def score(self, fen, depth):
        self.calls.append((fen, depth))
        board = chess.Board(fen)
        if board.is_checkmate():
            return TeacherScore(-MATE_SCORE_CP, -1.0, 0, "mate", 0)
        if board.is_game_over(claim_draw=True):
            return TeacherScore(0, 0.0, 0, "cp", 0)
        return self.scores[board.fen()]

    def identity(self):
        return {"name": "Fake", "path": "fake", "effective_options": {"Hash": 16}}


def row(parent, moves, **extra):
    child = parent.copy()
    for move in moves:
        child.push_uci(move)
    return {"parent_fen": parent.fen(en_passant="fen"), "parent_zobrist": zobrist_key(parent),
            "moves": moves, "fen": child.fen(en_passant="fen"), "zobrist": zobrist_key(child),
            "target": 0.1, **extra}, child


def board_after(*moves):
    board = chess.Board()
    for move in moves:
        board.push_uci(move)
    return chess.Board(board.fen())


def write_rows(directory, rows):
    path = Path(directory) / "paths.jsonl"
    path.write_text("".join(json.dumps(item) + "\n" for item in rows))
    return path


def by_moves(report):
    return {tuple(p["moves"]): p for category in report["categories"].values()
            for p in category["paths"]}


class TeacherAlignmentTest(unittest.TestCase):
    def test_odd_and_even_paths_align_child_scores_to_parent_perspective(self):
        parent = board_after("e2e4", "d7d5")  # white to move; exd5 captures
        one, one_child = row(parent, ["e4d5"], teacher_score_cp=-80, teacher_depth=4)
        two, two_child = row(parent, ["e4d5", "d8d5"], teacher_score_cp=999, teacher_depth=4)
        teacher = FakeTeacher({parent.fen(): cp(30), one_child.fen(): cp(-80),
                               two_child.fen(): cp(-10)})
        with tempfile.TemporaryDirectory() as directory:
            report = _capture_pairs(ConstantModel(), write_rows(directory, [one, two]), teacher=teacher,
                                    teacher_depth=4, utility_tolerance_cp=50)
        paths = by_moves(report)
        odd, even = paths[("e4d5",)], paths[("e4d5", "d8d5")]
        self.assertTrue(odd["teacher_child_sign_flipped"])
        self.assertEqual(odd["teacher_child_parent_pov"]["score_cp"], 80)
        self.assertEqual(odd["teacher_parent_parent_pov"]["score_cp"], 30)
        self.assertEqual(odd["teacher_utility_cp"], 50)
        self.assertEqual(odd["teacher_verdict"], "preserves")
        self.assertAlmostEqual(odd["teacher_utility_target"], normalise_score(80) - normalise_score(30))
        self.assertEqual(odd["material_class"], "gain")
        self.assertFalse(even["teacher_child_sign_flipped"])
        self.assertEqual(even["teacher_child_parent_pov"]["score_cp"], -10)
        self.assertEqual(even["teacher_utility_cp"], -40)
        self.assertTrue(even["recapture"]); self.assertFalse(odd["recapture"])
        self.assertEqual(even["material_class"], "even")
        # Parent searched once, with the same declared depth for every search.
        self.assertEqual({depth for _, depth in teacher.calls}, {4})
        self.assertEqual(len(teacher.calls), 3)
        block = report["teacher_utility"]
        self.assertEqual(block["searches"], 3)
        self.assertEqual(block["stored_child_label_comparison"],
                         {"stored_child_labels": 2, "stored_depth_matches_declared": 2,
                          "stored_score_cp_matches_fresh": 1})
        self.assertEqual(block["score_contract"]["perspective"], "side_to_move")

    def test_mate_scores_and_terminal_children_keep_the_winner(self):
        parent = board_after("f2f3", "e7e5", "g2g4")  # black mates with Qh4#
        mated, mated_child = row(parent, ["d8h4"])
        quiet, quiet_child = row(parent, ["a7a6"])
        teacher = FakeTeacher({parent.fen(): mate(1), quiet_child.fen(): mate(3)})
        with tempfile.TemporaryDirectory() as directory:
            report = _capture_pairs(ConstantModel(), write_rows(directory, [mated, quiet]),
                                    teacher=teacher, teacher_depth=4)
        paths = by_moves(report)
        terminal = paths[("d8h4",)]
        self.assertEqual(terminal["teacher_child_parent_pov"]["score_cp"], MATE_SCORE_CP)
        self.assertEqual(terminal["teacher_child_parent_pov"]["mate_winner"], "parent_side")
        self.assertEqual(terminal["teacher_child_parent_pov"]["depth"], 0)
        self.assertEqual(terminal["child_terminal"], {"result": "parent_side_wins",
                                                      "termination": "checkmate"})
        self.assertEqual(terminal["teacher_utility_cp"], 0)
        self.assertTrue(terminal["teacher_utility_involves_mate"])
        flipped = paths[("a7a6",)]  # white mates in 3 after a quiet blunder
        self.assertEqual(flipped["teacher_child_parent_pov"]["mate_winner"], "opponent")
        self.assertEqual(flipped["teacher_child_parent_pov"]["mate_distance_moves"], 3)
        self.assertEqual(flipped["teacher_utility_cp"], -2 * MATE_SCORE_CP)
        self.assertEqual(flipped["teacher_verdict"], "rejects")
        self.assertIsNone(flipped["child_terminal"])
        summary = report["categories"]["quiet_move"]["teacher_utility"]
        self.assertIsNone(summary["mean_teacher_utility_cp_excluding_mate"])
        self.assertEqual(summary["mate_involved_paths"], 2)

    def test_incomparable_teacher_scores_are_rejected(self):
        parent = board_after("e2e4", "d7d5")
        item, child = row(parent, ["e4d5"])
        bad_depth = FakeTeacher({parent.fen(): cp(10, depth=3), child.fen(): cp(10)})
        bad_target = FakeTeacher({parent.fen(): TeacherScore(10, 0.5, 4, "cp", 10), child.fen(): cp(10)})
        with tempfile.TemporaryDirectory() as directory:
            source = write_rows(directory, [item])
            for teacher, message in ((bad_depth, "depth"), (bad_target, "contract")):
                with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                    _capture_pairs(ConstantModel(), source, teacher=teacher, teacher_depth=4)
            with self.assertRaisesRegex(ValueError, "positive integer"):
                _capture_pairs(ConstantModel(), source, teacher=bad_depth, teacher_depth=0)
            mixed = [item, {**row(parent, ["e4d5", "d8d5"])[0], "target_scale": 0.5}]
            with self.assertRaisesRegex(ValueError, "target scales"):
                _capture_pairs(ConstantModel(), write_rows(directory, mixed),
                               teacher=FakeTeacher({}), teacher_depth=4)

    def test_without_teacher_report_marks_utility_not_run(self):
        parent = board_after("e2e4", "d7d5")
        item, _ = row(parent, ["e4d5"])
        with tempfile.TemporaryDirectory() as directory:
            report = _capture_pairs(ConstantModel(), write_rows(directory, [item]))
        self.assertEqual(report["teacher_utility"]["status"], "not_run")
        capture = report["categories"]["capture"]
        self.assertNotIn("teacher_utility", capture)
        self.assertEqual(capture["historical_material_direction"]["nonzero_material_paths"], 1)


def synthetic(material, utility_cp, static, recapture=False, terminal=None):
    verdict = "improves" if utility_cp > 50 else "rejects" if utility_cp < -50 else "preserves"
    return {"material_delta_parent_pov": material, "static_delta_parent_pov": static,
            "material_class": "gain" if material > 0 else "loss" if material < 0 else "even",
            "teacher_utility_cp": utility_cp, "teacher_utility_target": normalise_score(utility_cp),
            "teacher_utility_involves_mate": False, "teacher_verdict": verdict,
            "recapture": recapture, "child_terminal": terminal}


class TeacherSummaryTest(unittest.TestCase):
    def test_beneficial_captures_are_separated_from_teacher_rejected_gains(self):
        paths = [synthetic(3, 0, 0.2),            # sound capture the parent search anticipated
                 synthetic(1, -300, 0.1),         # poisoned pawn: network follows material
                 synthetic(1, -300, -0.1),        # poisoned pawn: network follows teacher
                 synthetic(-3, 200, -0.2, recapture=True),  # sound sacrifice
                 synthetic(0, -100, 0.0)]
        outcomes = _capture_outcomes(paths, 50)
        self.assertEqual(outcomes["beneficial_material_gains"]["count"], 1)
        self.assertEqual(outcomes["teacher_rejected_material_gains"]["count"], 2)
        self.assertEqual(outcomes["teacher_endorsed_sacrifices"]["count"], 1)
        self.assertEqual(outcomes["teacher_rejected_sacrifices"]["count"], 0)
        self.assertEqual(outcomes["even_material"]["count"], 1)
        self.assertEqual(outcomes["recaptures"]["count"], 1)
        self.assertEqual(outcomes["terminal_children"]["count"], 0)
        summary = _teacher_summary(paths, 50)
        self.assertEqual(summary["teacher_verdicts"], {"improves": 1, "preserves": 1, "rejects": 3})
        # Decisive utilities: -300, -300, +200, -100 → network signs +, -, -, 0.
        self.assertEqual(summary["network_direction_vs_teacher_utility"],
                         {"paths": 4, "agreeing": 1, "fraction": 0.25})
        self.assertEqual(summary["network_direction_vs_material"],
                         {"paths": 4, "agreeing": 3, "fraction": 0.75})
        self.assertEqual(summary["teacher_material_conflicts"],
                         {"paths": 3, "network_follows_teacher": 1, "network_follows_material": 2})
        # The historical statistic stays a descriptive material measurement.
        historical = _historical_material_direction(paths)
        self.assertEqual((historical["nonzero_material_paths"], historical["agreeing"]), (4, 3))
        self.assertIn("not tactical correctness", historical["interpretation"])


FAKE_ENGINE = """#!{python}
import sys
fen = ''
for command in sys.stdin:
    command = command.strip()
    if command == 'uci':
        print('id name Fake Teacher', flush=True)
        for name in ('Hash', 'Threads', 'MultiPV'):
            print(f'option name {{name}} type spin default 1 min 1 max 1024', flush=True)
        print('uciok', flush=True)
    elif command == 'isready':
        print('readyok', flush=True)
    elif command.startswith('position fen '):
        fen = command[len('position fen '):]
    elif command.startswith('go depth '):
        depth = command.split()[2]
        score = 37 if fen.split()[1] == 'w' else -20
        print(f'info depth {{depth}} multipv 1 score cp {{score}} pv a2a3', flush=True)
        print('bestmove a2a3', flush=True)
    elif command == 'quit':
        break
"""


class TeacherAuditCliTest(unittest.TestCase):
    def test_cli_runs_paired_teacher_and_protects_engine_path(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint, train, *_ = toy_audit_inputs(root)
            engine = root / "teacher.py"
            engine.write_text(FAKE_ENGINE.format(python=sys.executable))
            engine.chmod(0o755)
            parent = board_after("e2e4", "d7d5")
            source = write_rows(root, [row(parent, ["e4d5"])[0], row(parent, ["e4d5", "d8d5"])[0]])
            output = root / "audit.json"
            base = [str(checkpoint), str(train), "--probe-size", "2", "--pair-source", str(source),
                    "--teacher-engine", str(engine), "--teacher-depth", "3"]
            with patch("sys.stdout"):
                self.assertEqual(audit_main([*base, "--output", str(output)]), 0)
            report = json.loads(output.read_text())
            captures = report["capture_static_deltas"]
            self.assertEqual(captures["teacher_utility"]["config"]["depth"], 3)
            self.assertEqual(captures["teacher_utility"]["teacher"]["identity"]["name"], "Fake Teacher")
            paths = by_moves(captures)
            self.assertEqual(paths[("e4d5",)]["teacher_utility_cp"], 20 - 37)
            self.assertEqual(paths[("e4d5", "d8d5")]["teacher_utility_cp"], 0)
            self.assertIn("teacher_engine", report["run_record"]["inputs"])
            self.assertEqual(report["run_record"]["config"]["capture_teacher"]["depth"], 3)
            before = engine.read_bytes()
            with patch("sys.stderr"):
                self.assertEqual(audit_main([*base, "--output", str(engine)]), 1)
                self.assertEqual(audit_main([*base[:-2], "--output", str(root / "x.json")]), 1)
            self.assertEqual(engine.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
