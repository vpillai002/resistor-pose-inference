"""Tests for scripts/evaluate_circuits.py: the coordinate conversion, endpoint matching and MCU scoring.

Everything here uses synthetic parts and reports, except the conversion tests, which use the real hole templates, and one
test that runs the evaluator end to end on a tiny synthetic experiment. None of it runs a model or reads a photograph.
"""

import json
import shutil
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

from breadboard.board import node_of
from breadboard.rectify import template_holes
from circuit import to_physical_label
from physical_holes import physical_holes
from scripts import evaluate_circuits as ev

COORDS = ev.Coordinates()
REAL_RESULTS = [Path(d) for d, _ in ev.DEFAULT_EXPERIMENTS.values()]


def part(kind, a, b, ident="p"):
    return ev.Part(ident, kind, (a, b))


def formula(hole):
    """physical_holes.py's rule written out: row letter reversed, column n becomes 64 - n, rails unchanged."""
    return hole if ":" in hole else "jihgfedcba"["abcdefghij".index(hole[0])] + str(64 - int(hole[1:]))


class ConversionTests(unittest.TestCase):
    def test_every_hole_converts_by_position_and_matches_the_documented_rule(self):
        self.assertEqual(len(COORDS.physical_to_printed), len(physical_holes()))
        printed = template_holes()
        for exported, converted in COORDS.physical_to_printed.items():
            self.assertEqual(converted, formula(exported))
            self.assertEqual(physical_holes()[exported], printed[converted])  # same pixel, so the same physical hole

    def test_equal_strings_are_different_holes(self):
        self.assertEqual(COORDS.printed("d4"), "g60")
        self.assertNotEqual(COORDS.printed("d4"), "d4")
        self.assertEqual(COORDS.printed("g22"), "d42")  # the report's D0 for a config_04 photo

    def test_round_trip_and_agreement_with_the_pipeline_converter(self):
        for printed in template_holes():
            self.assertEqual(COORDS.printed(COORDS.physical(printed)), printed)
            self.assertEqual(COORDS.physical(printed), to_physical_label(printed, "breadboard-classifier"))

    def test_rails_are_unchanged(self):
        for rail in ("p1+:9", "p2-:21"):
            self.assertEqual(COORDS.printed(rail), rail)

    def test_strip_uses_breadboard_classifier_connectivity(self):
        self.assertEqual(ev.strip_of("a23"), node_of("a23"))
        self.assertTrue(ev.same_endpoint("a23", "e23", "strip"))
        self.assertFalse(ev.same_endpoint("a23", "e23", "exact"))
        self.assertFalse(ev.same_endpoint("e23", "f23", "strip"))  # across the centre channel
        self.assertFalse(ev.same_endpoint("a23", "a24", "strip"))
        self.assertTrue(ev.same_endpoint("p1+:9", "p1+:40", "strip"))  # one continuous rail

    def test_a_non_hole_name_is_rejected(self):
        with self.assertRaises(Exception):
            ev._hole("z99")


class MatchingTests(unittest.TestCase):
    def test_reversed_endpoints_are_the_same_component(self):
        for kind in ev.TYPES:
            with self.subTest(kind):
                (m,), extra, missed = ev.match_parts([part(kind, "a27", "a23")], [part(kind, "a23", "a27")], "exact")
                self.assertEqual((m.endpoints, extra, missed), (2, [], []))

    def test_endpoints_are_unordered_even_when_only_one_agrees(self):
        (m,), _, _ = ev.match_parts([part("led", "b28", "a30")], [part("led", "b27", "b28")], "exact")
        self.assertEqual(m.endpoints, 1)

    def test_a_duplicate_prediction_matches_once_and_the_copy_is_unmatched(self):
        preds = [part("resistor", "a23", "a27", "first"), part("resistor", "a27", "a23", "second")]
        matches, extra, missed = ev.match_parts(preds, [part("resistor", "a23", "a27")], "exact")
        self.assertEqual((len(matches), len(extra), missed), (1, 1, []))
        self.assertEqual(ev.duplicate_predictions(preds), 1)
        score = ev.score_type(preds, [part("resistor", "a23", "a27")], "exact")
        self.assertEqual((score["matched"], score["unmatched_predictions"], score["both_correct"]), (1, 1, 1))

    def test_matching_is_one_to_one_and_optimal(self):
        # p0 touches both ground-truth parts, p1 touches only g1: the optimal pairing is p0-g0, p1-g1
        gts = [part("wire", "a10", "a20", "g0"), part("wire", "a30", "a40", "g1")]
        preds = [part("wire", "a10", "a30", "p0"), part("wire", "a35", "a40", "p1")]
        matches, extra, missed = ev.match_parts(preds, gts, "exact")
        self.assertEqual({(m.pred, m.gt) for m in matches}, {(0, 0), (1, 1)})
        self.assertEqual((extra, missed), ([], []))
        gts = [part("wire", "a10", "a20", "g0"), part("wire", "a30", "a40", "g1")]
        preds = [part("wire", "a10", "a20", "p0"), part("wire", "a10", "a20", "p1")]  # both want g0
        matches, extra, missed = ev.match_parts(preds, gts, "exact")
        self.assertEqual((len(matches), len(extra), missed), (1, 1, [1]))

    def test_a_missed_component_is_counted_and_not_matched_to_something_unrelated(self):
        gts = [part("resistor", "a23", "a27", "R1"), part("resistor", "a32", "a36", "R2")]
        preds = [part("resistor", "a23", "a27")]
        score = ev.score_type(preds, gts, "strip")
        self.assertEqual((score["expected"], score["matched"], score["missed"], score["unmatched_predictions"]), (2, 1, 1, 0))
        self.assertEqual(score["missed_idx"], [1])

    def test_a_prediction_with_no_agreeing_endpoint_is_unmatched_and_the_truth_missed(self):
        score = ev.score_type([part("wire", "a50", "a55")], [part("wire", "a6", "b23")], "strip")
        self.assertEqual((score["matched"], score["unmatched_predictions"], score["missed"]), (0, 1, 1))
        self.assertEqual(score["endpoints_correct"], 0)

    def test_empty_inputs(self):
        self.assertEqual(ev.match_parts([], [], "exact"), ([], [], []))
        self.assertEqual(ev.score_type([], [part("led", "b27", "b28")], "strip")["missed"], 1)
        self.assertEqual(ev.score_type([part("led", "b27", "b28")], [], "strip")["unmatched_predictions"], 1)

    def test_incorrect_strips(self):
        gt = [part("resistor", "a23", "a27")]
        same_strip_other_row = ev.score_type([part("resistor", "c23", "e27")], gt, "strip")
        self.assertEqual(same_strip_other_row["endpoints_correct"], 2)
        same_strip_exact = ev.score_type([part("resistor", "c23", "e27")], gt, "exact")
        self.assertEqual((same_strip_exact["matched"], same_strip_exact["endpoints_correct"]), (0, 0))
        off_by_one_column = ev.score_type([part("resistor", "a23", "a28")], gt, "strip")
        self.assertEqual((off_by_one_column["endpoints_correct"], off_by_one_column["both_correct"]), (1, 0))
        across_channel = ev.score_type([part("resistor", "f23", "a27")], gt, "strip")
        self.assertEqual(across_channel["endpoints_correct"], 1)

    def test_precision_recall_f1(self):
        s = ev.prf(tp=6, predicted=10, expected=8)
        self.assertAlmostEqual(s["precision"], 0.6)
        self.assertAlmostEqual(s["recall"], 0.75)
        self.assertAlmostEqual(s["f1"], 2 * 0.6 * 0.75 / 1.35)
        self.assertIsNone(ev.prf(0, 0, 0)["f1"])
        self.assertEqual(ev.prf(0, 4, 4)["f1"], 0.0)

    def test_aggregate_counts_keep_component_and_endpoint_denominators_apart(self):
        photo = ev.PhotoResult("p", True, "", {"resistor": [part("resistor", "a23", "a27")], "led": [], "wire": []}, 1,
                               {"ok": False, "validated": True}, {})
        cfg = ev.GtConfig("c", "", {"0": "d4", "A5": "h4"}, "toward row 63",
                          [part("resistor", "a23", "a27", "R1"), part("resistor", "a32", "a36", "R2")], ["p"])
        row = {"photo": "p", "eval": ev.evaluate_photo("p", cfg, photo), "mcu": ev.evaluate_mcu(cfg, photo),
               "circuit": ev.circuit_row(photo)}
        s = ev.aggregate([row])["types"]["resistor"]["strip"]
        self.assertEqual((s["expected"], s["predicted"], s["matched"], s["missed"]), (2, 1, 1, 1))
        self.assertEqual((s["endpoints_expected"], s["endpoints_predicted"], s["endpoints_correct"]), (4, 2, 2))
        self.assertAlmostEqual(s["endpoint_accuracy_given_matched"], 1.0)
        self.assertAlmostEqual(s["endpoint_accuracy_all_expected"], 0.5)


class McuTests(unittest.TestCase):
    CONFIG = ev.GtConfig("config_02", "top", {"0": "d4", "A5": "h4"}, "toward row 63", [
        part("wire", "a6", "b23"), part("wire", "a7", "b32"), part("wire", "j12", "c28"), part("wire", "i12", "c37")], ["p"])

    @staticmethod
    def report(status, holes=None, reasons=()):
        pins = {k: {"hole": v, "physical_holes_py_name": COORDS.physical(v)} for k, v in (holes or {}).items()}
        return {"mcu": {"status": status, "reasons": list(reasons), "physical_pins": pins, "exported_pins": ["D2", "GND"],
                        "ground_contact": "GND1"}}

    def photo(self, report):
        return ev.PhotoResult("p", True, "", {t: [] for t in ev.TYPES}, 1, report, {})

    def test_derived_pins_follow_the_pinout_and_orientation(self):
        derived = ev.derive_mcu(self.CONFIG)
        self.assertEqual((derived["D0"], derived["A5"]), ("d4", "h4"))
        self.assertEqual((derived["D13"], derived["USB"]), ("d17", "h17"))  # USB toward higher columns
        self.assertEqual((derived["D2"], derived["D3"]), ("d6", "d7"))
        self.assertEqual((derived["GND2"], derived["GND1"]), ("h12", "h13"))

    def test_the_ground_truth_wires_reach_d2_d3_and_gnd2(self):
        self.assertEqual(ev.gt_mcu_for_circuit(self.CONFIG), {"D2": "d6", "D3": "d7", "GND": "h12"})

    def test_a_correct_assignment_scores_every_contact(self):
        derived = ev.derive_mcu(self.CONFIG)
        row = ev.evaluate_mcu(self.CONFIG, self.photo(self.report("assigned", derived)))
        self.assertEqual(row["status"], "assigned")
        self.assertTrue(row["d0_exact"] and row["a5_exact"] and row["d0_strip"] and row["a5_strip"])
        self.assertEqual((row["derived_exact_correct"], row["derived_strip_correct"], row["derived_pins"]), (26, 26, 26))

    def test_a_rejected_mcu_scores_nothing_and_is_not_guessed(self):
        reasons = ["pins not confirmed (rejected: neither method accepted the photo)"]
        report = self.report("rejected", reasons=reasons)
        report["mcu"]["geometry"] = {"candidate": {"D0": "d4", "A5": "h4"}}  # a candidate must not be scored
        row = ev.evaluate_mcu(self.CONFIG, self.photo(report))
        self.assertEqual(row["status"], "rejected")
        self.assertFalse(row["d0_exact"] or row["a5_strip"])
        self.assertEqual((row["derived_exact_correct"], row["derived_strip_correct"]), (0, 0))
        self.assertEqual(row["pred_d0"], "")

    def test_unconfirmed_is_distinguished_from_rejected(self):
        self.assertEqual(ev.mcu_status(self.report("rejected", reasons=["pins not confirmed (unconfirmed: only sift accepted (orb: low inlier ratio))"])), "unconfirmed")
        self.assertEqual(ev.mcu_status(self.report("rejected", reasons=["pins not confirmed (rejected: neither method accepted the photo)"])), "rejected")
        self.assertEqual(ev.mcu_status(self.report("assigned", {"D0": "d4"})), "assigned")

    def test_a_shifted_assignment_is_wrong_exactly_and_by_strip(self):
        shifted = {pin: f"{hole[0]}{int(hole[1:]) + 1}" for pin, hole in ev.derive_mcu(self.CONFIG).items()}
        row = ev.evaluate_mcu(self.CONFIG, self.photo(self.report("assigned", shifted)))
        self.assertFalse(row["d0_exact"] or row["d0_strip"] or row["a5_strip"])
        self.assertEqual(row["derived_strip_correct"], 0)

    def test_a_row_error_within_a_strip_is_exact_wrong_but_strip_right(self):
        moved = dict(ev.derive_mcu(self.CONFIG))
        moved["D0"], moved["A5"] = "a4", "j4"
        row = ev.evaluate_mcu(self.CONFIG, self.photo(self.report("assigned", moved)))
        self.assertFalse(row["d0_exact"] or row["a5_exact"])
        self.assertTrue(row["d0_strip"] and row["a5_strip"])

    def test_regrouping_is_from_anchors_only_and_rejected_photos_inherit(self):
        gt = ev.GroundTruth({
            "config_02": ev.GtConfig("config_02", "", {"0": "d4", "A5": "h4"}, "toward row 63", [], ["a", "b"]),
            "config_04": ev.GtConfig("config_04", "", {"0": "d42", "A5": "h42"}, "toward row 63", [], ["c", "d"])})
        reports = {"a": self.report("assigned", {"D0": "d42", "A5": "h42"}), "b": self.report("rejected", reasons=["x"]),
                   "c": self.report("assigned", {"D0": "d4", "A5": "h4"}), "d": self.report("assigned", {"D0": "d4", "A5": "h4"})}
        exp = ev.Experiment("e", Path("."), {}, {s: ev.PhotoResult(s, True, "", {}, 0, r, {}) for s, r in reports.items()})
        result = ev.infer_regrouping(gt, [exp])
        self.assertEqual(result["per_photo"]["a"]["anchor_consistent"], "config_04")
        self.assertEqual(result["per_photo"]["b"]["anchor_consistent"], "config_04")
        self.assertEqual(result["per_photo"]["b"]["basis"], "inherited_from_group")
        self.assertEqual(result["per_photo"]["c"]["anchor_consistent"], "config_02")
        self.assertEqual(result["per_photo"]["a"]["as_provided"], "config_02")  # the ground truth itself is untouched

    def test_conflicting_anchors_in_one_group_are_not_regrouped(self):
        gt = ev.GroundTruth({
            "config_02": ev.GtConfig("config_02", "", {"0": "d4", "A5": "h4"}, "toward row 63", [], ["a", "b"]),
            "config_04": ev.GtConfig("config_04", "", {"0": "d42", "A5": "h42"}, "toward row 63", [], ["c"])})
        reports = {"a": self.report("assigned", {"D0": "d4", "A5": "h4"}), "b": self.report("assigned", {"D0": "d42", "A5": "h42"}),
                   "c": self.report("assigned", {"D0": "d42", "A5": "h42"})}
        exp = ev.Experiment("e", Path("."), {}, {s: ev.PhotoResult(s, True, "", {}, 0, r, {}) for s, r in reports.items()})
        result = ev.infer_regrouping(gt, [exp])
        self.assertEqual(result["groups"]["config_02"]["basis"], "unresolved")
        self.assertEqual(result["groups"]["config_02"]["anchor_consistent"], "config_02")


class EndToEndTests(unittest.TestCase):
    """The evaluator on a tiny synthetic experiment written in the exported convention."""

    def build(self, root, log_counts=None):
        """Write the synthetic ground truth, photos and one experiment ("exp") under ``root``."""
        gt = {"status": "x", "configurations": [{
            "configuration_id": "config_02", "placement": "top",
            "mcu": {"anchor_pins": {"0": "D4", "A5": "H4"}, "usb_direction": "toward row 63"},
            "resistors": [{"component_id": "R1", "holes": ["A23", "A27"]}],
            "leds": [{"component_id": "LED1", "anode_long_leg": "B27", "cathode_short_leg": "B28"}],
            "jumper_wires": [{"component_id": "W1", "endpoints": ["A6", "B23"]}],
            "photos": [{"actual_filename": "one.jpg"}, {"actual_filename": "two.jpg"}], "verified": True, "deviations": []}]}
        (root / "gt.json").write_text(json.dumps(gt))
        (root / "photos").mkdir()
        (root / "photos" / "one.jpg").write_bytes(b"")
        (root / "photos" / "two.jpg").write_bytes(b"")
        exp = root / "exp"
        for sub in ("report", "vision-json", "annotated"):
            (exp / sub).mkdir(parents=True)
        derived = ev.derive_mcu(ev.load_ground_truth(root / "gt.json").configs["config_02"])

        def component(kind, a, b, ident):
            names = ("anode", "cathode") if kind == "led" else ("1", "2")
            return {"id": ident, "type": kind, "pins": {names[0]: {"hole": COORDS.physical(a)}, names[1]: {"hole": COORDS.physical(b)}},
                    **({"attrs": {"direction": "unknown"}} if kind == "led" else {})}

        def write(stem, comps, mcu_report):
            (exp / "vision-json" / f"{stem}.json").write_text(json.dumps({"board": "WB-102", "name": stem, "components": comps}))
            counts = {}
            for c in comps:
                counts[c["type"]] = counts.get(c["type"], 0) + 1
            (exp / "report" / f"{stem}.json").write_text(json.dumps(
                {"ok": False, "validated": True, "components": counts, "conflicts": [], "findings": [], "problems": [], **mcu_report}))
            (exp / "annotated" / f"{stem}.png").write_bytes(b"")

        good = [component("resistor", "a27", "a23", "r"), component("led", "b28", "b27", "l"), component("wire", "b23", "a6", "w")]
        write("one", good, McuTests.report("assigned", derived))
        write("two", good[:2], McuTests.report("rejected", reasons=["rejected: neither method accepted the photo"]))
        (exp / "batch.json").write_text(json.dumps([{"image": "photos/one.jpg"}, {"image": "photos/two.jpg"}]))
        if log_counts is not None:
            (root / "run.log").write_text("".join(f"Circuit for photos/{s}.jpg: {n} components\nOK: whatever\n" for s, n in log_counts.items()))
        return exp

    def args(self, root, **extra):
        return Namespace(root=str(root), ground_truth="gt.json", photos="photos", experiment=["baseline=exp"], output="out", **extra)

    def test_synthetic_experiment(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            exp = self.build(root)
            ev.run(self.args(root))
            out = root / "out"
            for name in ("per_image.csv", "per_component.csv", "mcu_evaluation.csv", "summary.csv", "summary.json", "evaluation_report.md"):
                self.assertTrue((out / name).exists(), name)
            summary = json.loads((out / "summary.json").read_text())
            agg = summary["aggregates"]["as_provided/baseline"]
            self.assertEqual(agg["circuit"]["reconstructed_strip"], 1)  # "one" only: "two" lacks its wire
            self.assertEqual(agg["circuit"]["exports"], 2)
            self.assertEqual((agg["mcu"]["assigned"], agg["mcu"]["rejected"]), (1, 1))
            self.assertEqual(agg["types"]["wire"]["strip"]["missed"], 1)
            self.assertEqual(agg["types"]["all"]["exact"]["both_correct"], 5)
            self.assertTrue(agg["circuit"]["graph_equivalent"] >= 1)
            self.assertEqual(summary["coordinate_conversion"]["disagreements"], 0)
            self.assertFalse((exp / "out").exists())  # nothing was written into the experiment

    def test_terminal_log_is_reconciled_per_photo(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.build(root, {"one": 4, "two": 2})  # the synthetic reports hold 3 and 2 components
            done = ev.run(self.args(root, terminal_log=["baseline=run.log"]))
            log = done["reconciliation"][0]["terminal_log"]
            self.assertEqual(ev.parse_terminal_log(root / "run.log"), {"one": 4, "two": 2})
            self.assertEqual(log["differing_photos"], {"one": (4, 3)})  # only the disagreeing photo
            self.assertFalse(log["agree"])
            self.assertFalse(done["reconciliation"][0]["agree"])

    def test_matching_terminal_log_agrees(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.build(root, {"one": 3, "two": 2})
            done = ev.run(self.args(root, terminal_log=["baseline=run.log"]))
            self.assertTrue(done["reconciliation"][0]["terminal_log"]["agree"])
            self.assertEqual(done["reconciliation"][0]["terminal_log"]["printed_total"], 5)

    def test_stone_cli_is_run_on_the_saved_netlists_without_a_lab(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.build(root)
            ev.run(self.args(root, run_stone_cli=True))
            rows = json.loads((root / "out" / "summary.json").read_text())["stone_cli"]["baseline"]
            self.assertEqual([r["photo"] for r in rows], ["one", "two"])
            self.assertTrue(all(r["readable"] and r["exit_code"] in (0, 1) for r in rows))  # the real CLI parsed both netlists
            self.assertTrue((root / "out" / "stone_cli_check.csv").exists())
            self.assertIn("no lab equivalence is claimed", (root / "out" / "evaluation_report.md").read_text())

    def test_missing_inference_outputs_give_a_clear_error_not_a_traceback(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.build(root)
            args = self.args(root)
            args.experiment = ["baseline=exp", "absent=nowhere"]
            with self.assertRaises(SystemExit) as caught:
                ev.run(args)
            self.assertIn("absent=nowhere", str(caught.exception))
            self.assertFalse((root / "out").exists())

    def test_csv_files_use_lf_line_endings(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.build(root)
            ev.run(self.args(root, run_stone_cli=True))
            for csv_file in (root / "out").glob("*.csv"):
                data = csv_file.read_bytes()
                self.assertTrue(data.endswith(b"\n") and b"\r" not in data, csv_file.name)

    def test_an_existing_evaluation_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.build(root)
            ev.run(self.args(root))
            marker = (root / "out" / "evaluation_report.md").read_text()
            with self.assertRaises(SystemExit):
                ev.run(self.args(root))
            self.assertEqual((root / "out" / "evaluation_report.md").read_text(), marker)
            ev.run(self.args(root, overwrite=True))

    def test_regrouping_is_only_evaluated_on_request(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.build(root)
            ev.run(self.args(root))
            keys = json.loads((root / "out" / "summary.json").read_text())["aggregates"]
            self.assertEqual(list(keys), ["as_provided/baseline"])
            ev.run(self.args(root, overwrite=True, sensitivity_regrouping=True))
            keys = json.loads((root / "out" / "summary.json").read_text())["aggregates"]
            self.assertEqual(sorted(keys), ["anchor_consistent/baseline", "as_provided/baseline"])

    def test_two_runs_differing_in_ground_contact_are_compared(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            exp = self.build(root)
            other = root / "exp2"
            shutil.copytree(exp, other)
            report = json.loads((other / "report" / "one.json").read_text())
            report.update({"validated": False, "problems": ["detected circuit reaches GND1 at c32, which the selected MCU representation omits"]})
            (other / "report" / "one.json").write_text(json.dumps(report))
            args = self.args(root, compare="a=b")
            args.experiment = ["a=exp", "b=exp2"]
            comparison = ev.run(args) and json.loads((root / "out" / "summary.json").read_text())["comparison"]
            self.assertEqual((comparison["components_identical_photos"], comparison["mcu_identical_photos"]), (2, 2))
            self.assertEqual(comparison["status_changed_photos"], 1)
            row = next(r for r in comparison["rows"] if r["photo"] == "one")
            self.assertEqual((row["status_a"], row["status_b"]), ("problems_found", "not_validated"))
            self.assertEqual(row["reason_b"], "part reaches the unselected ground contact")


class ComparisonHelperTests(unittest.TestCase):
    def test_detections_that_differ_are_not_reported_as_identical(self):
        a = {"resistor": [part("resistor", "a1", "a5")], "led": [], "wire": []}
        b = {"resistor": [part("resistor", "a5", "a1")], "led": [], "wire": []}  # reversed: still the same part
        c = {"resistor": [part("resistor", "a1", "a6")], "led": [], "wire": []}
        self.assertEqual(ev.part_signature(a), ev.part_signature(b))
        self.assertNotEqual(ev.part_signature(a), ev.part_signature(c))

    def test_ground_strip_endpoints_use_the_ground_truth_anchors(self):
        config = ev.GtConfig("c", "", {"0": "d4", "A5": "h4"}, "toward row 63", [], [])
        derived = ev.derive_mcu(config)
        config.parts = [part("wire", "a1", derived["GND2"], "w")]
        gt = ev.GroundTruth({"c": config})
        pred = ev.PhotoResult("p", True, "", {"resistor": [], "led": [], "wire": [part("wire", "a1", derived["GND1"])]}, 0, {}, {})
        exp = ev.Experiment("e", Path("."), {}, {"p": pred})
        result = {"runs": {("as_provided", "e"): [{"photo": "p", "config": "c"}]}}
        got = ev.ground_strip_endpoints([exp], gt, result)["e"]
        self.assertEqual((got["expected_GND2"], got["predicted_GND2"]), (1, 0))
        self.assertEqual((got["expected_GND1"], got["predicted_GND1"]), (0, 1))  # one column off the real ground wire

    def test_stone_vs_pipeline_splits_exit_status_by_pipeline_status(self):
        rows = [{"pipeline_status": "general_rules_pass", "exit_code": 0}, {"pipeline_status": "problems_found", "exit_code": 0},
                {"pipeline_status": "not_validated", "exit_code": 1}]
        self.assertEqual(ev.stone_vs_pipeline(rows), ["1", "1/1", "1", "0/1", "1", "0/1", "1/1"])


@unittest.skipUnless(all(d.exists() for d in REAL_RESULTS) and Path("evaluation/levi/three_circuit_configurations.json").exists(),
                     "the experiment results are not in this checkout")
class RealResultsTests(unittest.TestCase):
    def test_conversion_agrees_with_every_mcu_report_and_totals_reconcile(self):
        coords = ev.Coordinates()
        gt_path = Path("evaluation/levi/three_circuit_configurations.json")
        experiments = [ev.load_experiment(n, d, t, coords) for n, (d, t) in ev.DEFAULT_EXPERIMENTS.items()]
        check = ev.verify_report_conventions(experiments, coords)
        self.assertGreater(check["pins_checked"], 0)
        self.assertEqual(check["disagreements"], 0)
        self.assertTrue(all(r["agree"] for r in ev.reconcile(experiments)))
        self.assertEqual(len(ev.load_ground_truth(gt_path).config_of_photo()), 13)

    def test_corrected_grouping_agrees_with_the_detected_anchors_and_the_gnd2_run_only_changes_validation(self):
        coords = ev.Coordinates()
        gt = ev.load_ground_truth(Path("evaluation/levi/three_circuit_configurations.json"))
        experiments = {n: ev.load_experiment(n, d, t, coords) for n, (d, t) in ev.DEFAULT_EXPERIMENTS.items()}
        regroup = ev.infer_regrouping(gt, list(experiments.values()))
        self.assertEqual(sum(v["as_provided"] != v["anchor_consistent"] for v in regroup["per_photo"].values()), 0)
        result = ev.evaluate_all(gt, list(experiments.values()), ("as_provided",))
        comparison = ev.compare_experiments(experiments["balanced"], experiments["gnd2"], result)
        self.assertEqual((comparison["components_identical_photos"], comparison["mcu_identical_photos"]), (13, 13))
        self.assertEqual({p.report["mcu"]["ground_contact"] for p in experiments["gnd2"].photos.values()}, {"GND2"})


if __name__ == "__main__":
    unittest.main()
