"""Synthetic mapper geometry and mocked combined inference, with the real checker."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image

import inference
from breadboard.graph import equivalent
from breadboard.netlist import Component, Netlist, Pin
from circuit import METRO_PROFILE, AutomaticMcuSpec, ManifestError, to_physical_label
from metro_integration import McuObservation, adapt_observation, capture_reasons, draw_mcu, lab_view, load_capture
from metro_mini.phase5.pin_projection import MethodResult, PinResult
from metro_mini.phase6.hole_mapping import (
    HOLES, PITCH, PIN_IDS, PLACEMENTS, HoleMapper, HoleResult, name, repository_name,
)
from tests.test_circuit import CANONICAL_IMAGE, HOMOGRAPHY, lab_netlist, make_manifest, model_spec, prediction_for

AUTO = {"mode": "automatic", "calibration_profile": METRO_PROFILE, "ground_contact": "GND1"}


def observe(placement=0, disagreement=0):
    """Run the supplied hole-assignment algorithm on synthetic projection data."""
    points = PLACEMENTS[placement] * PITCH
    methods = {
        "sift": MethodResult(True, [], insertion_mm=points, pose=np.zeros(3)),
        "orb": MethodResult(True, [], insertion_mm=points + disagreement, pose=np.zeros(3)),
    }
    status = "confirmed" if not disagreement else "unconfirmed: the methods disagree"
    result = PinResult(status, methods, disagreement, insertion_mm=dict(zip(PIN_IDS, points)),
                       insertion_px=dict(zip(PIN_IDS, points * 2)), px_per_mm=4, board_rms_px=0.4)
    return HoleMapper(locator=object()).map_located(result)


def diagnostics(ground="GND1"):
    return McuObservation("automatic", "rejected", METRO_PROFILE, ground)


def neighbor(hole):
    row = "c" if hole[0] in "abcde" else "h"
    if row == hole[0]:
        row = "d" if row == "c" else "i"
    return row + hole[1:]


def blink_predictions(result):
    signal, ground = (neighbor(result.pins[pin]["physical_holes_py_name"]) for pin in ("D2", "GND1"))
    return {"wire": [(signal, "a1"), ("b3", ground)], "resistor": [("b1", "a2")], "led": [("b2", "a3")]}


class MetroAdapterTests(unittest.TestCase):
    def test_manifest_requires_calibration_and_explicit_ground(self):
        self.assertEqual(make_manifest(mcu_spec=AUTO).mcu, AutomaticMcuSpec(METRO_PROFILE, "GND1"))
        for bad in ({**AUTO, "pins": {"D2": "a1"}}, {**AUTO, "calibration_profile": "unknown"},
                    {**AUTO, "ground_contact": "GND"}, {"mode": "automatic"}):
            with self.subTest(bad=bad), self.assertRaises(ManifestError):
                make_manifest(mcu_spec=bad)

    def test_all_terminal_holes_agree(self):
        self.assertEqual(len(HOLES), 630)
        for x, y in HOLES:
            printed = name(x, y)
            self.assertEqual(repository_name(printed), to_physical_label(printed, "breadboard-classifier"))
        self.assertEqual(to_physical_label("p1+:9", "breadboard-classifier"), "p1+:9")

    def test_ground_selection_and_unsupported_contacts(self):
        result = observe()
        for ground, other in (("GND1", "GND2"), ("GND2", "GND1")):
            evidence = diagnostics(ground)
            component = adapt_observation(result, evidence)
            self.assertEqual(set(evidence.physical_pins), set(PIN_IDS))
            self.assertEqual(len(evidence.physical_pins), 28)
            self.assertEqual(set(evidence.omitted_contacts), {other, "AREF", "USB"})
            self.assertEqual(len(component.pins), 25)
            self.assertEqual(component.pins["GND"].hole, result.pins[ground]["physical_holes_py_name"])
            self.assertNotIn("RAW", component.pins)

    def test_adapter_rejects_duplicate_unknown_or_double_converted_holes(self):
        for failure in ("duplicate", "unknown", "conversion"):
            result = copy.deepcopy(observe())
            if failure == "duplicate":
                result.pins["D2"] = result.pins["D3"]
            elif failure == "unknown":
                result.pins["RAW"] = result.pins.pop("USB")
            else:
                result.pins["D2"]["physical_holes_py_name"] = result.pins["D2"]["hole"]
            evidence = diagnostics()
            with self.subTest(failure=failure):
                self.assertIsNone(adapt_observation(result, evidence))
                self.assertEqual(evidence.status, "rejected")
                self.assertTrue(evidence.reasons)
                self.assertEqual(len(evidence.physical_pins), 28)
                self.assertEqual(evidence.electrical_pins, {})

    def test_synthetic_recognition_disagreement_keeps_diagnostic_candidates(self):
        result = observe(disagreement=2.0)
        evidence = diagnostics()
        self.assertIsNone(adapt_observation(result, evidence))
        self.assertEqual(len(evidence.geometry["candidate"]), 28)
        self.assertFalse(evidence.geometry["checks"]["methods_agree"])
        self.assertFalse(evidence.physical_pins)
        self.assertIn("disagree", evidence.reasons[0])

    def test_incomplete_or_contradictory_assignment_has_no_anchors(self):
        for defect in ("missing_pin", "missing_checks", "missing_confirmation", "rejected_reason"):
            with self.subTest(defect=defect):
                result = observe()
                if defect == "missing_pin":
                    del result.pins["GND2"]
                elif defect == "missing_checks":
                    result.checks.clear()
                elif defect == "missing_confirmation":
                    result.located = None
                else:
                    result.reasons.append("conflicting assignment")
                evidence = diagnostics()
                self.assertIsNone(adapt_observation(result, evidence))
                self.assertEqual(evidence.electrical_pins, {})
                self.assertTrue(evidence.reasons)

    def test_capture_dimensions_zoom_and_exif_rotation(self):
        image = np.broadcast_to(np.uint8(0), (4080, 3072, 3))
        self.assertFalse(capture_reasons(image, {}))
        self.assertFalse(capture_reasons(image, {"digital_zoom": "1/1"}))
        self.assertTrue(capture_reasons(image, {"digital_zoom": "1.5"}))
        self.assertTrue(capture_reasons(image[:100], {}))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "portrait.jpg"
            photo = Image.new("RGB", (20, 10))
            exif = photo.getexif()
            exif[274] = 6
            photo.save(path, exif=exif)
            upright, metadata = load_capture(path)
        self.assertEqual(upright.shape, (20, 10, 3))
        self.assertEqual(metadata["orientation"], "6")

    def test_missing_required_raw_anchor_blocks_comparison(self):
        evidence = diagnostics()
        mcu = adapt_observation(observe(), evidence)
        reference = Netlist(components=[Component("MCU", "mcu", pins={"RAW": Pin("a1")})])
        _, problems, _ = lab_view(Netlist(components=[mcu]), reference, evidence)
        self.assertIn("missing required automatic lab anchors: RAW", problems)

    def test_omitted_ground_shared_strip_and_exact_hole(self):
        evidence = diagnostics()
        mcu = adapt_observation(observe(), evidence)
        ground = evidence.omitted_contacts["GND2"]
        for hole in (neighbor(ground), ground):
            wire = Component("W", "wire", pins={"1": Pin(hole), "2": Pin("a63")})
            _, problems, conflicts = lab_view(Netlist(components=[mcu, wire]), None, evidence)
            self.assertIn("reaches GND2", problems[0])
            self.assertEqual(bool(conflicts), hole == ground)

    def test_connected_extra_anchor_survives_lab_projection(self):
        evidence = diagnostics()
        mcu = adapt_observation(observe(), evidence)
        wire = Component("W", "wire", pins={"1": Pin(neighbor(mcu.pins["D13"].hole)), "2": Pin("a63")})
        comparison, problems, _ = lab_view(Netlist(components=[mcu, wire]), lab_netlist(), evidence)
        self.assertEqual(set(comparison.mcu().pins), {"D2", "D13", "GND"})
        self.assertFalse(problems)

    def test_insertion_marker_is_transformed_to_canonical_pixels(self):
        evidence = diagnostics()
        adapt_observation(observe(), evidence)
        evidence.geometry["projection"]["insertion_px"] = {"D2": [10, 10]}
        homography = np.array([[1, 0, 15], [0, 1, 30], [0, 0, 1]])
        annotated = draw_mcu(np.zeros_like(CANONICAL_IMAGE), evidence, homography)
        np.testing.assert_array_equal(annotated[40, 25], [255, 255, 255])
        np.testing.assert_array_equal(annotated[10, 10], [0, 0, 0])


class MetroCombinedTests(unittest.TestCase):
    def run_photos(self, directory, observations, predictions, *, manifest=None, rectifications=None, lab=None):
        manifest = manifest or make_manifest(mcu_spec=AUTO)
        image = np.broadcast_to(np.uint8(0), (4080, 3072, 3))
        rect = SimpleNamespace(ok=True, canonical=CANONICAL_IMAGE, photo_to_canonical=HOMOGRAPHY)
        mapper = MagicMock()
        mapper.map_photo.side_effect = observations
        paths = [Path("camera-a/board.jpg"), Path("camera-b/board.jpg")][:len(predictions)]
        models = {spec.checkpoint: MagicMock(predict=MagicMock(side_effect=[
            prediction_for(spec, photo[spec.component_type]) for photo in predictions
        ])) for spec in manifest.models}
        with patch.object(inference, "load_capture", return_value=(image, {})), \
                patch.object(inference, "load_photo", return_value=image), \
                patch.object(inference, "rectify", side_effect=rectifications or [rect] * len(paths)) as rectify, \
                patch.object(inference, "HoleMapper", return_value=mapper) as factory, \
                patch.object(inference, "RFDETRKeypointPreview", side_effect=lambda **kw: models[kw["pretrain_weights"]]), \
                patch("builtins.print"):
            results = inference.run_circuit(manifest, paths, out_dir=Path(directory), lab=lab)
        self.assertEqual(rectify.call_count, len(paths))
        if isinstance(manifest.mcu, AutomaticMcuSpec) and observations:
            factory.assert_called_once_with()
            for args in mapper.map_photo.call_args_list:
                self.assertIs(args.args[0], image)
                self.assertIs(args.args[1], HOMOGRAPHY)
        return results

    def test_distinct_placements_and_all_component_coordinate_spaces(self):
        assignments = [observe(20), observe(23)]
        predictions = [blink_predictions(result) for result in assignments]
        lab = lab_netlist()
        manifest = make_manifest(models=[model_spec("resistor"), model_spec("led"), model_spec("wire", space="raw")],
                                 mcu_spec=AUTO)
        with tempfile.TemporaryDirectory() as directory:
            results = self.run_photos(directory, assignments, predictions, manifest=manifest, lab=lab)
            self.assertEqual(len(results), 2)
            self.assertNotEqual(results[0].json_path, results[1].json_path)
            self.assertNotEqual(results[0].netlist.mcu().pins, results[1].netlist.mcu().pins)
            for result, assignment in zip(results, assignments):
                self.assertTrue(result.report.ok, result.report.lines())
                self.assertTrue(equivalent(result.netlist, lab))  # the saved netlist is already the reduced one
                evidence = json.loads(result.report_path.read_text())["mcu"]
                self.assertEqual(len(evidence["physical_pins"]), 28)
                self.assertEqual(evidence["lab_anchor_pins"], ["D2", "GND"])
                self.assertEqual(result.netlist.mcu().pins["D2"].hole, assignment.pins["D2"]["physical_holes_py_name"])
                self.assertEqual({comp.type for comp in result.netlist}, {"mcu", "resistor", "led", "wire"})
                reloaded = Netlist.from_json(json.loads(result.json_path.read_text()))
                self.assertEqual(reloaded.mcu().pins, result.netlist.mcu().pins)
                with Image.open(result.annotated_path) as annotated:
                    self.assertEqual(annotated.size, (1024, 680))
                    self.assertTrue((np.asarray(annotated)[:340] == (83, 245, 255)).all(axis=2).any())
            fixed = {p: assignments[0].pins[label]["physical_holes_py_name"] for p, label in
                     (("D2", "D2"), ("GND", "GND1"))}
            manual = make_manifest(mcu_spec={"hole_labels": "physical", "pins": fixed}, name="fixed")
            manual_results = self.run_photos(directory, [], predictions, manifest=manual, lab=lab)
            self.assertEqual([r.report.ok for r in manual_results], [True, False])

    def test_rejection_and_rectification_skip_are_visible_and_cannot_validate(self):
        accepted = observe(20)
        rejected = HoleResult("rejected", ["MCU could not be detected"], candidate={"D2": "e22"})
        rect = SimpleNamespace(ok=True, canonical=CANONICAL_IMAGE, photo_to_canonical=HOMOGRAPHY)
        with tempfile.TemporaryDirectory() as directory:
            results = self.run_photos(directory, [rejected], [blink_predictions(accepted)] * 2,
                                      rectifications=[rect, None], lab=lab_netlist())
            result, = results
            self.assertIsNone(result.netlist.mcu())
            self.assertFalse(result.report.ok)
            self.assertFalse(result.report.lab_compared)
            evidence = json.loads(result.report_path.read_text())["mcu"]
            self.assertEqual(evidence["geometry"]["candidate"], {"D2": "e22"})
            batch = json.loads((Path(directory) / "circuit/blink/batch.json").read_text())
            self.assertEqual([entry["status"] for entry in batch], ["written", "skipped"])
            self.assertTrue(all(not entry["ok"] for entry in batch))

    def test_auto_canonical_and_bad_capture_are_reported_without_mapping(self):
        manifest = make_manifest(mcu_spec=AUTO)
        paths = [Path("board.jpg")]
        with tempfile.TemporaryDirectory() as directory, patch("builtins.print"), \
                patch.object(inference, "HoleMapper") as mapper, patch.object(inference, "rectify") as rectify, \
                patch.object(inference, "load_model", return_value=(object(), {})), patch.object(inference, "load_capture", return_value=(CANONICAL_IMAGE, {})):
            for space, reason in (("canonical", "requires original raw"), ("raw", "3072")):
                output = Path(directory) / space
                stale = output / "circuit/blink/vision-json/board.json"
                stale.parent.mkdir(parents=True)
                stale.write_text("{}")
                self.assertEqual(inference.run_circuit(manifest, paths, space, output), [])
                self.assertFalse(stale.exists())
                report = json.loads((output / "circuit/blink/report/board.json").read_text())
                self.assertIn(reason, report["mcu"]["reasons"][0])
                self.assertFalse(report["ok"])
            mapper.assert_not_called()
            rectify.assert_not_called()

    def test_automatic_cli_returns_failure_for_mixed_batch_even_without_lab(self):
        manifest = make_manifest(mcu_spec=AUTO)
        args = inference.build_parser().parse_args(["--circuit", "manifest.json", "a.jpg", "b.jpg"])
        with patch.object(inference, "load_manifest", return_value=manifest), \
                patch.object(Path, "exists", return_value=True), \
                patch.object(inference, "run_circuit", return_value=[SimpleNamespace(report=SimpleNamespace(validated=True))]):
            with self.assertRaises(SystemExit) as caught:
                inference.main_circuit(args, inference.build_parser())
        self.assertEqual(caught.exception.code, 1)

    def test_automatic_cli_returns_failure_when_general_rules_find_problems(self):
        manifest = make_manifest(mcu_spec=AUTO)
        parser = inference.build_parser()
        args = parser.parse_args(["--circuit", "manifest.json", "a.jpg"])
        result = SimpleNamespace(report=SimpleNamespace(validated=True, ok=False))
        with patch.object(inference, "load_manifest", return_value=manifest), \
                patch.object(Path, "exists", return_value=True), \
                patch.object(inference, "run_circuit", return_value=[result]):
            with self.assertRaises(SystemExit) as caught:
                inference.main_circuit(args, parser)
        self.assertEqual(caught.exception.code, 1)
