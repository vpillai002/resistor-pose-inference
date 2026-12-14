"""Tests for combined circuit inference: the manifest, the manually configured MCU, merging, conflict reporting,
validation and ``inference.run_circuit``.

What is real and what is mocked (none of these tests runs a real checkpoint):
- Mocked: the YOLO and RF-DETR model objects (their ``predict`` returns a simulated prediction), photo loading and
  ``rectify`` (it returns a fixed homography). So nothing here shows how a real model or real rectification behaves.
- Real: the prediction adapter ``predict_yolo`` (fed real ultralytics ``Results`` built from synthetic tensors),
  ``remap_keypoints``, the component conversion, hole snapping with Daniel's physical labels, drawing, the
  Breadboard-Classifier ``Netlist`` and ``check`` / ``equivalent``, and the command line parsing.

Run from the project root with:
    uv run python -m unittest discover -s tests -t .
"""

import contextlib
import copy
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import supervision as sv
from PIL import Image

import circuit
import helpers
import inference
from breadboard.graph import equivalent
from breadboard.netlist import Component, Netlist, Pin
from breadboard.rectify import template_holes as dependency_template_holes
from circuit import (
    CircuitError, ManifestError, build_mcu, find_conflicts, load_lab, load_manifest, merge_components, parse_manifest,
    to_physical_label, validate_circuit,
)
from inference import COMPONENT_CONFIGS
from physical_holes import physical_holes
from tests.test_component_conversion import (
    HOMOGRAPHY, blink_circuit, convert, convert_wires, lab_netlist, make_keypoints, mcu, to_raw, xy, yolo_results,
)

ROOT = Path(__file__).resolve().parent.parent
RAW_IMAGE = np.full((480, 640, 3), 200, dtype=np.uint8)
CANONICAL_IMAGE = np.full((340, 1024, 3), 255, dtype=np.uint8)

MCU_SPEC = {"hole_labels": "physical", "pins": {"D2": "f10", "GND": "f30"}}
# D2 (f10) -> wire -> resistor -> LED -> wire -> GND (f30), as hole pairs in the physical labels. Parts that join use
# different holes of the same strip (g10 is in f10's strip, b12 in a12's, ...), because a hole holds only one lead
BLINK = {"wire": [("g10", "a12"), ("b21", "g30")], "resistor": [("b12", "a18")], "led": [("b18", "a21")]}
BLINK_IDS = ["MCU", "led-a21-b18", "resistor-a18-b12", "wire-a12-g10", "wire-b21-g30"]


def circuit_from(predictions=BLINK, mcu_pins=None):
    """The Netlist that BLINK-style predictions convert to, with the MCU, without running any model."""
    components = [mcu(**(mcu_pins or MCU_SPEC["pins"]))]
    for component_type in ("wire", "resistor", "led"):
        pairs = predictions.get(component_type, [])
        if pairs:
            components += convert(make_keypoints([([xy(a), xy(b)], 0.9) for a, b in pairs]), component_type)
    return Netlist(components=components)


def model_spec(component_type, framework="rf-detr", space="canonical", **extra):
    suffix = "pth" if framework == "rf-detr" else "pt"
    return {"component_type": component_type, "checkpoint": f"ckpt/{component_type}.{suffix}", "framework": framework,
            "model_space": space, **extra}


def make_manifest(models=None, mcu_spec=MCU_SPEC, name="blink"):
    models = models if models is not None else [model_spec("resistor"), model_spec("led"), model_spec("wire")]
    data = {"models": models}
    if mcu_spec is not None:
        data["mcu"] = mcu_spec
    return parse_manifest(data, COMPONENT_CONFIGS, name=name)


def prediction_for(spec, pairs, conf=0.9):
    """What a model would return for detections between pairs of holes (physical labels), in that model's space."""
    points = [[xy(a), xy(b)] for a, b in pairs]
    if spec.model_space == "raw":
        points = to_raw(np.array(points)).tolist() if points else points
    if spec.framework == "yolo":
        return [yolo_results([((100, 50, 200, 90), conf, 0, pts) for pts in points], names={0: spec.component_type})]
    if not points:
        return sv.KeyPoints.empty()
    return sv.KeyPoints(xy=np.array(points, dtype=np.float32), class_id=np.zeros(len(points), dtype=int),
                        detection_confidence=np.full(len(points), conf, dtype=np.float32))


def simulate(manifest, out_dir, predictions=BLINK, images=("board01.jpg",), input_space="raw", lab=None, rectify_ok=True):
    """inference.run_circuit() with MOCKED models, photo loading and rectify. Returns the results and every mock."""
    models = {}
    for spec in manifest.models:
        model = mock.MagicMock()
        model.predict.return_value = prediction_for(spec, predictions.get(spec.component_type, []))
        models[spec.checkpoint] = model
    rfdetr = mock.MagicMock(side_effect=lambda **kwargs: models[kwargs["pretrain_weights"]])
    yolo = mock.MagicMock(side_effect=lambda path: models[path])
    rect = SimpleNamespace(ok=rectify_ok, photo_to_canonical=HOMOGRAPHY, canonical=CANONICAL_IMAGE)
    rectify = mock.MagicMock(return_value=rect)
    load_photo = mock.MagicMock(side_effect=lambda path: RAW_IMAGE if input_space == "raw" else CANONICAL_IMAGE)
    with mock.patch.object(inference, "RFDETRKeypointPreview", rfdetr), mock.patch.object(inference, "YOLO", yolo), \
            mock.patch.object(inference, "rectify", rectify), mock.patch.object(inference, "load_photo", load_photo), \
            mock.patch("builtins.print"):
        results = inference.run_circuit(manifest, [Path(name) for name in images], input_space, Path(out_dir), lab,
                                        "lab.json" if lab is not None else None)
    return SimpleNamespace(results=results, models=models, rfdetr=rfdetr, yolo=yolo, rectify=rectify, load_photo=load_photo)


def types_of(netlist):
    return sorted(c.type for c in netlist)


class ManifestTests(unittest.TestCase):
    @staticmethod
    def valid():
        return {"description": "d", "models": [model_spec("resistor", confidence=0.5), model_spec("led", device="cpu"), model_spec("wire")],
                "mcu": copy.deepcopy(MCU_SPEC)}

    def problems(self, data):
        with self.assertRaises(ManifestError) as caught:
            parse_manifest(data, COMPONENT_CONFIGS)
        return str(caught.exception)

    def test_a_valid_manifest(self):
        manifest = parse_manifest(self.valid(), COMPONENT_CONFIGS, name="m")
        self.assertEqual(manifest.name, "m")
        self.assertEqual(manifest.description, "d")
        self.assertEqual([s.component_type for s in manifest.models], ["resistor", "led", "wire"])
        resistor, led, wire = manifest.models
        self.assertEqual((resistor.checkpoint, resistor.framework, resistor.model_space, resistor.confidence, resistor.device),
                         (Path("ckpt/resistor.pth"), "rf-detr", "canonical", 0.5, None))
        self.assertEqual((led.confidence, led.device), (None, "cpu"))
        self.assertEqual((wire.confidence, wire.device), (None, None))
        self.assertEqual(manifest.mcu.pins, {"D2": "f10", "GND": "f30"})

    def test_the_mcu_is_optional_and_optional_fields_may_be_null(self):
        data = {"models": [model_spec("led", confidence=None, device=None)]}
        manifest = parse_manifest(data, COMPONENT_CONFIGS)
        self.assertIsNone(manifest.mcu)
        self.assertEqual((manifest.models[0].confidence, manifest.models[0].device), (None, None))

    def test_both_frameworks_and_both_spaces_are_accepted(self):
        for framework in ("rf-detr", "yolo"):
            for space in ("canonical", "raw"):
                manifest = parse_manifest({"models": [model_spec("wire", framework, space)]}, COMPONENT_CONFIGS)
                self.assertEqual((manifest.models[0].framework, manifest.models[0].model_space), (framework, space))

    def test_missing_required_keys(self):
        for key in ("component_type", "checkpoint", "framework", "model_space"):
            with self.subTest(key=key):
                data = self.valid()
                del data["models"][0][key]
                self.assertIn(f"models[0]: missing required key '{key}'", self.problems(data))

    def test_invalid_values(self):
        cases = {
            "unknown component type": (lambda d: d["models"][1].update(component_type="capacitor"), "models[1].component_type: 'capacitor' is not valid, expected one of led, resistor, wire"),
            "unknown framework": (lambda d: d["models"][0].update(framework="tensorflow"), "models[0].framework: 'tensorflow'"),
            "unknown space": (lambda d: d["models"][0].update(model_space="rectified"), "models[0].model_space: 'rectified'"),
            "empty checkpoint": (lambda d: d["models"][0].update(checkpoint="  "), "models[0].checkpoint: must be a non-empty path"),
            "checkpoint not a string": (lambda d: d["models"][0].update(checkpoint=5), "models[0].checkpoint"),
            "confidence too high": (lambda d: d["models"][0].update(confidence=1.5), "models[0].confidence: must be a number from 0 to 1"),
            "confidence negative": (lambda d: d["models"][0].update(confidence=-0.1), "models[0].confidence"),
            "confidence a string": (lambda d: d["models"][0].update(confidence="0.5"), "models[0].confidence"),
            "confidence a bool": (lambda d: d["models"][0].update(confidence=True), "models[0].confidence"),
            "empty device": (lambda d: d["models"][0].update(device=""), "models[0].device: must be a non-empty string"),
            "device not a string": (lambda d: d["models"][0].update(device=0), "models[0].device"),
            "misspelt key": (lambda d: d["models"][0].update(confidance=0.5), "models[0]: unknown key 'confidance'"),
            "model not an object": (lambda d: d["models"].append("resistor"), "models[3]: must be an object"),
            "unknown top level key": (lambda d: d.update(model=[]), "manifest: unknown key 'model'"),
            "description not a string": (lambda d: d.update(description=3), "manifest.description"),
        }
        for label, (mutate, expected) in cases.items():
            with self.subTest(case=label):
                data = self.valid()
                mutate(data)
                self.assertIn(expected, self.problems(data))

    def test_one_model_per_component_type(self):
        data = self.valid()
        data["models"].append(model_spec("led", "yolo"))
        self.assertIn("models[3]: component_type 'led' is already used by models[1]", self.problems(data))

    def test_models_must_be_a_non_empty_list(self):
        for models in ([], None, {"component_type": "led"}, "led"):
            with self.subTest(models=models):
                self.assertIn("manifest.models: must be a non-empty list", self.problems({"models": models}))
        self.assertIn("manifest.models", self.problems({"mcu": MCU_SPEC}))

    def test_the_top_level_must_be_an_object(self):
        for data in ([], "x", 3, None):
            with self.subTest(data=data):
                self.assertIn("the top level must be a JSON object", self.problems(data))

    def test_every_problem_is_reported_together(self):
        data = self.valid()
        data["models"][0]["framework"] = "nope"
        data["models"][1]["confidence"] = 9
        data["mcu"]["pins"]["D99"] = "f12"
        message = self.problems(data)
        for expected in ("models[0].framework", "models[1].confidence", "unknown MCU pin name(s) ['D99']"):
            self.assertIn(expected, message)

    def test_load_manifest_reports_file_problems(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "nope.json"
            with self.assertRaisesRegex(ManifestError, "not found"):
                load_manifest(missing, COMPONENT_CONFIGS)
            broken = Path(tmp) / "broken.json"
            broken.write_text("{not json")
            with self.assertRaisesRegex(ManifestError, "is not valid JSON"):
                load_manifest(broken, COMPONENT_CONFIGS)
            invalid = Path(tmp) / "invalid.json"
            invalid.write_text(json.dumps({"models": []}))
            with self.assertRaisesRegex(ManifestError, rf"(?s){invalid}.*manifest.models"):
                load_manifest(invalid, COMPONENT_CONFIGS)
            valid = Path(tmp) / "good_one.json"
            valid.write_text(json.dumps(self.valid()))
            self.assertEqual(load_manifest(valid, COMPONENT_CONFIGS).name, "good_one")


class McuManifestTests(unittest.TestCase):
    def parse(self, mcu_spec):
        return parse_manifest({"models": [model_spec("led")], "mcu": mcu_spec}, COMPONENT_CONFIGS)

    def problems(self, mcu_spec):
        with self.assertRaises(ManifestError) as caught:
            self.parse(mcu_spec)
        return str(caught.exception)

    def test_physical_labels_are_used_as_they_are(self):
        self.assertEqual(self.parse({"hole_labels": "physical", "pins": {"D2": "f52", "5V": "p1+:9"}}).mcu.pins, {"D2": "f52", "5V": "p1+:9"})

    def test_breadboard_classifier_labels_are_converted_to_the_physical_ones(self):
        # Daniel's own example: the hole Breadboard-Classifier calls e12 is f52 in the physical labels
        pins = self.parse({"hole_labels": "breadboard-classifier", "pins": {"D2": "e12", "GND": "f12", "3V": "p1+:9"}}).mcu.pins
        self.assertEqual(pins, {"D2": "f52", "GND": "e52", "3V": "p1+:9"})

    def test_conversion_always_lands_on_the_same_coordinates(self):
        original, physical = dependency_template_holes(), physical_holes()
        for name, position in original.items():
            self.assertEqual(physical[to_physical_label(name, "breadboard-classifier")], position, name)
        for name in physical:
            self.assertEqual(to_physical_label(name, "physical"), name)

    def test_the_mcu_pins_use_the_same_labels_as_detected_components(self):
        self.assertIs(circuit.physical_holes, helpers.template_holes)  # one source of hole names for both
        manifest = self.parse({"hole_labels": "physical", "pins": {"D2": "f10"}})
        component = build_mcu(manifest.mcu)
        self.assertIn(component.pins["D2"].hole, physical_holes())
        # a hole detected at the MCU's position gets the very same name
        self.assertEqual(helpers.hole_at(xy("f10")), component.pins["D2"].hole)

    def test_the_mcu_component_follows_the_dependency_schema(self):
        component = build_mcu(self.parse(MCU_SPEC).mcu)
        self.assertEqual((component.id, component.type, component.origin), ("MCU", "mcu", "factory"))
        self.assertEqual({k: p.hole for k, p in component.pins.items()}, {"D2": "f10", "GND": "f30"})
        Netlist.from_json(Netlist(components=[component]).to_json())

    def test_invalid_mcu_sections(self):
        cases = {
            "not an object": ("f10", "mcu: must be an object"),
            "no hole_labels": ({"pins": {"D2": "f10"}}, "mcu: missing required key 'hole_labels'"),
            "unknown hole_labels": ({"hole_labels": "printed", "pins": {"D2": "f10"}}, "mcu.hole_labels: 'printed'"),
            "no pins": ({"hole_labels": "physical"}, "mcu.pins: must be a non-empty object"),
            "empty pins": ({"hole_labels": "physical", "pins": {}}, "mcu.pins: must be a non-empty object"),
            "pins not an object": ({"hole_labels": "physical", "pins": ["D2"]}, "mcu.pins: must be a non-empty object"),
            "unknown pin": ({"hole_labels": "physical", "pins": {"D99": "f10"}}, "unknown MCU pin name(s) ['D99']"),
            "lower case pin": ({"hole_labels": "physical", "pins": {"d2": "f10"}}, "unknown MCU pin name(s) ['d2']"),
            "not a hole": ({"hole_labels": "physical", "pins": {"D2": "z9"}}, "mcu.pins.D2: 'z9' is not a breadboard hole"),
            "column 0": ({"hole_labels": "physical", "pins": {"D2": "a0"}}, "mcu.pins.D2: 'a0'"),
            "column 64": ({"hole_labels": "physical", "pins": {"D2": "a64"}}, "mcu.pins.D2: 'a64'"),
            "hole not a string": ({"hole_labels": "physical", "pins": {"D2": 12}}, "mcu.pins.D2: 12"),
            "upper case hole": ({"hole_labels": "physical", "pins": {"D2": "F10"}}, "mcu.pins.D2: 'F10'"),
            "two pins in one hole": ({"hole_labels": "physical", "pins": {"D2": "f10", "D3": "f10"}}, "D2 and D3 are both in hole f10"),
            "unknown key": ({"hole_labels": "physical", "pins": {"D2": "f10"}, "id": "X"}, "mcu: unknown key 'id'"),
        }
        for label, (mcu_spec, expected) in cases.items():
            with self.subTest(case=label):
                self.assertIn(expected, self.problems(mcu_spec))

    def test_the_two_hole_label_conventions_are_not_interchangeable(self):
        # the same text names different holes in the two conventions, so it must be declared. e12 is f52 in the other one
        as_physical = self.parse({"hole_labels": "physical", "pins": {"D2": "e12"}}).mcu.pins["D2"]
        as_original = self.parse({"hole_labels": "breadboard-classifier", "pins": {"D2": "e12"}}).mcu.pins["D2"]
        self.assertEqual((as_physical, as_original), ("e12", "f52"))
        self.assertNotEqual(physical_holes()[as_physical], physical_holes()[as_original])


class ExampleFilesTests(unittest.TestCase):
    """The example manifest and lab shipped in examples/ must stay valid."""

    def test_the_example_manifest_and_lab_load(self):
        manifest = load_manifest(ROOT / "examples" / "circuit_manifest.json", COMPONENT_CONFIGS)
        self.assertEqual([s.component_type for s in manifest.models], ["resistor", "led", "wire"])
        self.assertEqual(manifest.mcu.pins, {"D2": "f10", "GND": "f30"})
        lab = load_lab(ROOT / "examples" / "circuit_lab.json")
        self.assertEqual(sorted(c.id for c in lab), ["C1", "C2", "MCU"])

    def test_the_example_circuit_runs_and_matches_the_example_lab(self):
        manifest = load_manifest(ROOT / "examples" / "circuit_manifest.json", COMPONENT_CONFIGS)
        lab = load_lab(ROOT / "examples" / "circuit_lab.json")
        with tempfile.TemporaryDirectory() as tmp:
            run = simulate(manifest, tmp, lab=lab)
        (result,) = run.results
        self.assertTrue(result.report.ok, result.report.lines())

    def test_the_example_directory_still_lists_only_images(self):
        names = [p.name for p in inference.get_image_files([str(ROOT / "examples")])]
        self.assertTrue(names)
        self.assertFalse([n for n in names if n.endswith(".json")])


class LabFileTests(unittest.TestCase):
    def test_lab_problems_are_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(CircuitError, "not found"):
                load_lab(Path(tmp) / "none.json")
            bad = Path(tmp) / "bad.json"
            bad.write_text("nope")
            with self.assertRaisesRegex(CircuitError, "not valid JSON"):
                load_lab(bad)
            for body in ({"components": [{"id": "X", "type": "capacitor", "pins": {}}]}, {"nothing": 1}, [1]):
                bad.write_text(json.dumps(body))
                with self.assertRaisesRegex(CircuitError, "not a valid circuit"):
                    load_lab(bad)


class MergeAndConflictTests(unittest.TestCase):
    def test_merge_puts_the_mcu_first_and_keeps_every_component(self):
        wires = convert_wires([("f10", "a10")])
        resistor = convert(make_keypoints([([xy("a10"), xy("a20")], 0.9)]), "resistor")
        merged = merge_components(mcu(D2="f10"), [wires, resistor, []])
        self.assertEqual([c.id for c in merged], ["MCU", "wire-a10-f10", "resistor-a10-a20"])
        self.assertEqual([c.id for c in merge_components(None, [wires])], ["wire-a10-f10"])

    def test_duplicate_ids_are_refused(self):
        wire = convert_wires([("f10", "a10")])
        with self.assertRaisesRegex(CircuitError, r"duplicate component id\(s\) \['wire-a10-f10'\]"):
            merge_components(None, [wire, wire])

    def test_components_on_the_same_holes_still_get_different_ids(self):
        wire, = convert_wires([("a10", "a20")])
        resistor, = convert(make_keypoints([([xy("a10"), xy("a20")], 0.9)]), "resistor")
        self.assertNotEqual(wire.id, resistor.id)
        self.assertEqual(len(merge_components(None, [[wire], [resistor]])), 2)

    def test_identical_endpoints_are_one_cross_model_conflict(self):
        wire, = convert_wires([("a10", "a20")])
        resistor, = convert(make_keypoints([([xy("a20"), xy("a10")], 0.9)]), "resistor")  # reversed, still the same holes
        (conflict,) = find_conflicts([wire, resistor])
        self.assertEqual(conflict.kind, "identical_endpoints")
        self.assertEqual(conflict.holes, ("a10", "a20"))
        self.assertEqual(set(conflict.components), {wire.id, resistor.id})
        self.assertTrue(conflict.cross_model)
        self.assertIn("identical endpoints (a10, a20)", conflict.describe())
        self.assertIn("different models", conflict.describe())
        self.assertEqual(conflict.to_json()["cross_model"], True)

    def test_a_single_shared_hole(self):
        wire, = convert_wires([("a10", "f40")])
        led, = convert(make_keypoints([([xy("a10"), xy("a14")], 0.9)]), "led")
        (conflict,) = find_conflicts([wire, led])
        self.assertEqual((conflict.kind, conflict.holes, conflict.cross_model), ("shared_hole", ("a10",), True))
        self.assertEqual(set(conflict.types), {"wire", "led"})

    def test_an_mcu_pin_counts_as_occupying_its_hole(self):
        wire, = convert_wires([("f10", "a10")])
        (conflict,) = find_conflicts([mcu(D2="f10"), wire])
        self.assertEqual((conflict.holes, set(conflict.components)), (("f10",), {"MCU", wire.id}))

    def test_two_wires_sharing_a_hole_are_reported_but_are_not_cross_model(self):
        first, second = convert_wires([("a10", "f40"), ("a10", "f41")])
        (conflict,) = find_conflicts([first, second])
        self.assertFalse(conflict.cross_model)
        self.assertIn("the same model", conflict.describe())

    def test_no_conflict_for_neighbouring_holes_or_one_strip(self):
        wire, = convert_wires([("a10", "f40")])
        resistor, = convert(make_keypoints([([xy("b10"), xy("a20")], 0.9)]), "resistor")  # a10 and b10: same strip, other hole
        self.assertEqual(find_conflicts([wire, resistor]), [])
        self.assertEqual(find_conflicts([]), [])

    def test_conflicts_are_never_resolved_by_find_conflicts(self):
        wire, = convert_wires([("a10", "a20")])
        resistor, = convert(make_keypoints([([xy("a10"), xy("a20")], 0.9)]), "resistor")
        components = [wire, resistor]
        find_conflicts(components)
        self.assertEqual(components, [wire, resistor])


class ValidationTests(unittest.TestCase):
    """validate_circuit() runs the real Breadboard-Classifier checker."""

    @staticmethod
    def without_mcu(netlist):
        return Netlist(components=[c for c in netlist if c.type != "mcu"])

    def test_a_correct_circuit_matches_the_lab(self):
        report = validate_circuit(circuit_from(), lab_netlist(), [], image="x.jpg", lab_name="lab.json")
        self.assertTrue(report.ok and report.validated and report.lab_compared)
        self.assertEqual((report.findings, report.problems, report.conflicts), ([], [], []))
        self.assertEqual(report.components, {"mcu": 1, "wire": 2, "resistor": 1, "led": 1})
        self.assertEqual(report.lines()[-1], "  matches the lab")

    def test_the_physical_layout_has_no_conflicts_but_chained_legs_in_one_hole_do(self):
        self.assertEqual(find_conflicts(list(circuit_from())), [])
        # the layout the single-model checker tests use joins parts in one hole, which no real board allows
        self.assertTrue(find_conflicts(list(blink_circuit())))

    def test_a_circuit_without_a_mcu_is_never_reported_as_valid(self):
        circuit_without_mcu = self.without_mcu(circuit_from())
        # the checker alone WOULD call this a match, which is why the safeguard exists
        self.assertTrue(equivalent(circuit_without_mcu, lab_netlist()))
        report = validate_circuit(circuit_without_mcu, lab_netlist(), [])
        self.assertFalse(report.ok)
        self.assertFalse(report.validated)
        self.assertFalse(report.lab_compared)
        self.assertFalse(report.mcu_configured)
        self.assertTrue(any("no MCU" in p for p in report.problems))
        self.assertTrue(report.lines()[0].startswith("NOT VALIDATED"))

    def test_without_a_mcu_nothing_is_validated_even_with_no_lab(self):
        report = validate_circuit(self.without_mcu(circuit_from()), None, [])
        self.assertFalse(report.ok or report.validated)

    def test_without_a_mcu_the_general_rules_still_report_real_problems(self):
        wire = convert_wires([("a40", "b40")])
        report = validate_circuit(Netlist(components=wire), lab_netlist(), [])
        self.assertEqual([f["kind"] for f in report.findings], ["shorted_component"])
        self.assertFalse(report.ok)

    def test_a_missing_wire_is_not_a_match(self):
        report = validate_circuit(circuit_from({**BLINK, "wire": BLINK["wire"][:1]}), lab_netlist(), [])
        self.assertTrue(report.validated and report.lab_compared)
        self.assertFalse(report.ok)
        self.assertTrue(report.findings)

    def test_a_wire_in_the_wrong_place(self):
        report = validate_circuit(circuit_from({**BLINK, "wire": [BLINK["wire"][0], ("b22", "g30")]}), lab_netlist(), [])
        self.assertEqual([f["kind"] for f in report.findings], ["wrong_connection"])
        self.assertFalse(report.ok)

    def test_a_shorted_wire_in_a_complete_circuit(self):
        report = validate_circuit(circuit_from({**BLINK, "wire": [*BLINK["wire"], ("a40", "b40")]}), None, [])
        self.assertIn("shorted_component", [f["kind"] for f in report.findings])
        self.assertFalse(report.ok)

    def test_an_led_without_a_resistor(self):
        no_resistor = {"wire": [("g10", "a12"), ("b15", "g30")], "led": [("b12", "a15")]}
        report = validate_circuit(circuit_from(no_resistor), None, [])
        self.assertEqual([f["kind"] for f in report.findings], ["led_without_resistor"])
        self.assertFalse(report.ok)

    def test_a_lab_without_a_mcu_cannot_validate_anything(self):
        lab_no_mcu = Netlist(components=[  # every net needs two legs, or the dependency rejects the lab
            Component(id="C1", type="resistor", pins={"1": Pin("net:a"), "2": Pin("net:b")}),
            Component(id="C2", type="led", pins={"anode": Pin("net:b"), "cathode": Pin("net:a")}),
        ])
        report = validate_circuit(circuit_from(), lab_no_mcu, [])
        self.assertFalse(report.validated or report.lab_compared or report.ok)
        self.assertTrue(any("the lab has no MCU" in p for p in report.problems))

    def test_conflicts_stop_a_circuit_from_being_ok_without_adding_findings(self):
        wire, = convert_wires([("a10", "a20")])
        resistor, = convert(make_keypoints([([xy("a10"), xy("a20")], 0.9)]), "resistor")
        conflicts = find_conflicts([wire, resistor])
        report = validate_circuit(circuit_from(), lab_netlist(), conflicts)
        self.assertEqual(report.findings, [])
        self.assertFalse(report.ok)
        self.assertTrue(report.validated)
        self.assertTrue(any("conflict:" in line for line in report.lines()))

    def test_no_lab_means_only_the_general_rules_ran(self):
        report = validate_circuit(circuit_from(), None, [])
        self.assertTrue(report.ok)
        self.assertFalse(report.lab_compared)
        self.assertIn("no lab given", report.lines()[-1])

    def test_a_mcu_without_ground_is_noted(self):
        no_ground = circuit_from(mcu_pins={"D2": "f10"})
        self.assertTrue(any("no GND pin" in n for n in validate_circuit(no_ground, None, []).notes))

    def test_the_report_is_json_and_separate_from_the_netlist_schema(self):
        netlist = circuit_from()
        report = validate_circuit(netlist, lab_netlist(), [], image="a.jpg", lab_name="lab.json", netlist_file="out/a.json")
        data = json.loads(json.dumps(report.to_json()))
        self.assertEqual(set(data), {"image", "netlist", "ok", "validated", "lab", "lab_compared", "mcu_configured",
                                     "components", "problems", "notes", "findings", "conflicts"})
        self.assertEqual(set(json.loads(netlist.to_json())), {"board", "name", "components"})  # unchanged by checking


class RunCircuitTests(unittest.TestCase):
    """Combined inference with MOCKED models. The mocks only return simulated predictions."""

    def run_blink(self, manifest=None, **kwargs):
        with tempfile.TemporaryDirectory() as tmp:
            run = simulate(manifest or make_manifest(), tmp, lab=kwargs.pop("lab", lab_netlist()), **kwargs)
            files = {p.relative_to(tmp).as_posix(): p.read_bytes() for p in Path(tmp).rglob("*") if p.is_file()}
        return run, files

    def test_resistor_led_wire_and_mcu_become_one_valid_netlist(self):
        run, files = self.run_blink()
        (result,) = run.results
        self.assertEqual(types_of(result.netlist), ["led", "mcu", "resistor", "wire", "wire"])
        self.assertEqual(sorted(c.id for c in result.netlist), BLINK_IDS)
        self.assertEqual(result.netlist.name, "board01 circuit")
        self.assertTrue(result.report.ok, result.report.lines())
        self.assertEqual(sorted(files), ["circuit/blink/annotated/board01.png", "circuit/blink/report/board01.json",
                                         "circuit/blink/vision-json/board01.json"])

    def test_the_combined_json_round_trips(self):
        run, files = self.run_blink()
        text = files["circuit/blink/vision-json/board01.json"].decode()
        restored = Netlist.from_json(text)
        self.assertEqual(restored.to_json(), text)
        self.assertEqual(sorted(c.id for c in restored), sorted(c.id for c in run.results[0].netlist))
        self.assertEqual(restored.mcu().pins["D2"].hole, "f10")
        led = restored["led-a21-b18"]
        self.assertFalse(led.direction_known)  # LED polarity stays unknown in a combined circuit too
        self.assertEqual(restored["wire-a12-g10"].attrs, {})
        # and the circuit still checks out after the round trip
        self.assertTrue(equivalent(restored, lab_netlist()))

    def test_the_netlist_json_stays_in_the_plain_schema_and_the_report_is_separate(self):
        _, files = self.run_blink()
        netlist_json = json.loads(files["circuit/blink/vision-json/board01.json"])
        self.assertEqual(set(netlist_json), {"board", "name", "components"})
        for component in netlist_json["components"]:
            self.assertLessEqual(set(component), {"id", "type", "pins", "attrs", "origin"})
        report = json.loads(files["circuit/blink/report/board01.json"])
        self.assertTrue(report["ok"] and report["lab_compared"])
        self.assertEqual(report["netlist"].replace("\\", "/").split("/")[-1], "board01.json")

    def test_the_annotated_image_is_written(self):
        _, files = self.run_blink()
        image = Image.open(io.BytesIO(files["circuit/blink/annotated/board01.png"]))
        self.assertEqual(image.size, (1024, 680))  # the annotated board above the drawn components

    def test_every_model_can_use_class_id_zero(self):
        manifest = make_manifest()
        for spec in manifest.models:  # each simulated model really does emit class 0 only
            prediction = prediction_for(spec, BLINK[spec.component_type])
            self.assertEqual(set(prediction.class_id.tolist()), {0})
        run, _ = self.run_blink(manifest)
        netlist = run.results[0].netlist
        # nothing was mislabelled by sharing a class id: each type holds exactly its own model's detections
        self.assertEqual([c.id for c in netlist if c.type == "resistor"], ["resistor-a18-b12"])
        self.assertEqual([c.id for c in netlist if c.type == "led"], ["led-a21-b18"])
        self.assertEqual(sorted(c.id for c in netlist if c.type == "wire"), ["wire-a12-g10", "wire-b21-g30"])

    def test_several_detections_per_model(self):
        predictions = {"wire": [*BLINK["wire"], ("p1+:9", "e40")], "resistor": [*BLINK["resistor"], ("c50", "c58")],
                       "led": BLINK["led"]}
        run, _ = self.run_blink(predictions=predictions)
        self.assertEqual(types_of(run.results[0].netlist), ["led", "mcu", "resistor", "resistor", "wire", "wire", "wire"])

    def test_mixed_raw_and_canonical_models(self):
        manifest = make_manifest([model_spec("resistor", "rf-detr", "canonical"), model_spec("led", "yolo", "raw"),
                                  model_spec("wire", "rf-detr", "raw")])
        run, _ = self.run_blink(manifest)
        shapes = {spec.component_type: [call.args[0].shape[:2] for call in run.models[spec.checkpoint].predict.call_args_list]
                  for spec in manifest.models}
        self.assertEqual(shapes, {"resistor": [(340, 1024)], "led": [(480, 640)], "wire": [(480, 640)]})
        # the raw predictions were mapped back to canonical space before snapping, so every hole is right
        (result,) = run.results
        self.assertTrue(result.report.ok, result.report.lines())
        self.assertEqual(sorted(c.id for c in result.netlist if c.type != "mcu"), BLINK_IDS[1:])

    def test_raw_predictions_would_be_wrong_without_the_remapping(self):
        # guards the test above: the simulated raw coordinates really are far from the holes they stand for
        spec = make_manifest([model_spec("wire", "rf-detr", "raw")]).models[0]
        pairs = BLINK["wire"]
        raw = prediction_for(spec, pairs).xy
        unmapped = [[helpers.hole_at(p) for p in pair] for pair in raw]
        self.assertNotEqual(unmapped, [list(pair) for pair in pairs])

    def test_each_model_is_loaded_once_and_each_raw_image_rectified_once(self):
        manifest = make_manifest([model_spec("resistor", "rf-detr", "canonical"), model_spec("led", "yolo", "raw"),
                                  model_spec("wire", "rf-detr", "raw")])
        images = ("a.jpg", "b.jpg", "c.jpg")
        run, _ = self.run_blink(manifest, images=images)
        self.assertEqual(len(run.results), 3)
        self.assertEqual(run.rectify.call_count, 3)  # not 3 images x 3 models
        self.assertEqual(run.load_photo.call_count, 3)
        self.assertEqual(run.rfdetr.call_count, 2)  # resistor and wire, once each
        self.assertEqual(run.yolo.call_count, 1)  # led
        for model in run.models.values():
            self.assertEqual(model.predict.call_count, 3)  # but every model sees every image
        self.assertEqual(sorted(r.image.name for r in run.results), ["a.jpg", "b.jpg", "c.jpg"])

    def test_models_are_loaded_even_with_no_images_but_nothing_is_rectified(self):
        run, files = self.run_blink(images=())
        self.assertEqual(run.results, [])
        self.assertEqual(run.rfdetr.call_count, 3)
        self.assertEqual(run.rectify.call_count, 0)

    def test_per_model_options_reach_the_models(self):
        manifest = make_manifest([model_spec("resistor", "rf-detr", confidence=0.4),
                                  model_spec("led", "yolo", confidence=0.3, device="cpu"),
                                  model_spec("wire", "rf-detr", device="cuda:0")])
        run, _ = self.run_blink(manifest)
        rfdetr_calls = {call.kwargs["pretrain_weights"].stem: call.kwargs for call in run.rfdetr.call_args_list}
        self.assertEqual(rfdetr_calls["resistor"], {"pretrain_weights": Path("ckpt/resistor.pth")})  # no device: RF-DETR chooses
        self.assertEqual(rfdetr_calls["wire"], {"pretrain_weights": Path("ckpt/wire.pth"), "device": "cuda:0"})
        run.yolo.assert_called_once_with(Path("ckpt/led.pt"))  # YOLO takes its device when predicting
        predict_kwargs = {s.component_type: run.models[s.checkpoint].predict.call_args.kwargs for s in manifest.models}
        self.assertEqual(predict_kwargs, {"resistor": {"threshold": 0.4}, "led": {"conf": 0.3, "device": "cpu"}, "wire": {}})

    def test_the_led_keeps_its_cpu_default_for_rf_detr(self):
        run, _ = self.run_blink()
        led_call = next(c for c in run.rfdetr.call_args_list if c.kwargs["pretrain_weights"].stem == "led")
        self.assertEqual(led_call.kwargs["device"], "cpu")
        other = [c.kwargs for c in run.rfdetr.call_args_list if c.kwargs["pretrain_weights"].stem != "led"]
        self.assertTrue(all("device" not in kwargs for kwargs in other))

    def test_an_image_that_fails_to_rectify_is_skipped_and_the_rest_continue(self):
        manifest = make_manifest()
        good = SimpleNamespace(ok=True, photo_to_canonical=HOMOGRAPHY, canonical=CANONICAL_IMAGE)
        bad = SimpleNamespace(ok=False, photo_to_canonical=HOMOGRAPHY, canonical=CANONICAL_IMAGE)
        models = {s.checkpoint: mock.MagicMock(**{"predict.return_value": prediction_for(s, BLINK[s.component_type])}) for s in manifest.models}
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(inference, "RFDETRKeypointPreview", side_effect=lambda **kw: models[kw["pretrain_weights"]]), \
                mock.patch.object(inference, "rectify", side_effect=[bad, good, None]), \
                mock.patch.object(inference, "load_photo", return_value=RAW_IMAGE), mock.patch("builtins.print"):
            results = inference.run_circuit(manifest, [Path("a.jpg"), Path("b.jpg"), Path("c.jpg")], "raw", Path(tmp))
            written = sorted(p.name for p in (Path(tmp) / "circuit" / "blink" / "vision-json").iterdir())
        self.assertEqual([r.image.name for r in results], ["b.jpg"])
        self.assertEqual(written, ["b.json"])
        for model in models.values():
            self.assertEqual(model.predict.call_count, 1)  # no model ran on an image that could not be rectified

    def test_canonical_input_images_are_not_rectified(self):
        run, _ = self.run_blink(input_space="canonical")
        self.assertEqual(run.rectify.call_count, 0)
        self.assertTrue(run.results[0].report.ok)
        for model in run.models.values():
            self.assertEqual(model.predict.call_args.args[0].shape[:2], (340, 1024))

    def test_raw_models_cannot_use_canonical_input_and_nothing_is_loaded(self):
        manifest = make_manifest([model_spec("resistor"), model_spec("led", space="raw"), model_spec("wire")])
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(inference, "RFDETRKeypointPreview") as rfdetr, mock.patch.object(inference, "YOLO") as yolo:
            with self.assertRaisesRegex(CircuitError, r"led model\(s\) expect raw images"):
                inference.run_circuit(manifest, [Path("a.jpg")], "canonical", Path(tmp))
            rfdetr.assert_not_called()
            yolo.assert_not_called()
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_empty_predictions_from_one_model(self):
        for framework in ("rf-detr", "yolo"):
            for space in ("canonical", "raw"):
                with self.subTest(framework=framework, space=space):
                    manifest = make_manifest([model_spec("resistor"), model_spec("led"), model_spec("wire", framework, space)])
                    run, _ = self.run_blink(manifest, predictions={**BLINK, "wire": []})
                    (result,) = run.results
                    self.assertEqual(types_of(result.netlist), ["led", "mcu", "resistor"])
                    self.assertFalse(result.report.ok)  # no wires, so it does not match the lab
                    self.assertTrue(result.report.findings)

    def test_empty_predictions_from_every_model_leave_only_the_mcu(self):
        for space in ("canonical", "raw"):
            with self.subTest(space=space):
                manifest = make_manifest([model_spec("resistor", "yolo", space), model_spec("led", "rf-detr", space), model_spec("wire", "yolo", space)])
                run, files = self.run_blink(manifest, predictions={})
                (result,) = run.results
                self.assertEqual([c.id for c in result.netlist], ["MCU"])
                self.assertFalse(result.report.ok)
                self.assertEqual(json.loads(files["circuit/blink/vision-json/board01.json"])["components"][0]["id"], "MCU")

    def test_everything_empty_and_no_mcu_gives_an_empty_valid_netlist_that_is_not_validated(self):
        run, files = self.run_blink(make_manifest(mcu_spec=None), predictions={})
        (result,) = run.results
        self.assertEqual(json.loads(files["circuit/blink/vision-json/board01.json"])["components"], [])
        self.assertFalse(result.report.validated or result.report.ok)

    def test_a_missing_mcu_is_never_a_successful_validation(self):
        manifest = make_manifest(mcu_spec=None)
        for lab in (lab_netlist(), None):
            with self.subTest(lab=lab is not None):
                run, files = self.run_blink(manifest, lab=lab)
                (result,) = run.results
                self.assertEqual(types_of(result.netlist), ["led", "resistor", "wire", "wire"])
                self.assertFalse(result.report.ok)
                self.assertFalse(result.report.validated)
                self.assertFalse(result.report.lab_compared)
                self.assertTrue(any("no MCU" in p for p in result.report.problems))
                self.assertFalse(json.loads(files["circuit/blink/report/board01.json"])["ok"])

    def test_a_wrong_wire_is_reported_against_the_lab(self):
        predictions = {**BLINK, "wire": [BLINK["wire"][0], ("b22", "g30")]}
        run, _ = self.run_blink(predictions=predictions)
        (result,) = run.results
        self.assertFalse(result.report.ok)
        self.assertEqual([f["kind"] for f in result.report.findings], ["wrong_connection"])

    def test_a_missing_wire_is_reported_against_the_lab(self):
        run, _ = self.run_blink(predictions={**BLINK, "wire": BLINK["wire"][:1]})
        self.assertFalse(run.results[0].report.ok)

    def test_cross_model_conflicts_are_reported_and_nothing_is_removed(self):
        # the resistor model and the wire model both claim the same two holes
        predictions = {**BLINK, "wire": [*BLINK["wire"], ("b12", "a18")]}
        run, files = self.run_blink(predictions=predictions)
        (result,) = run.results
        ids = sorted(c.id for c in result.netlist)
        self.assertIn("resistor-a18-b12", ids)
        self.assertIn("wire-a18-b12", ids)  # both kept
        self.assertEqual(len(ids), 6)
        conflicts = [c for c in result.report.conflicts if c.kind == "identical_endpoints"]
        self.assertEqual(len(conflicts), 1)
        self.assertEqual(set(conflicts[0].components), {"resistor-a18-b12", "wire-a18-b12"})
        self.assertTrue(conflicts[0].cross_model)
        self.assertFalse(result.report.ok)
        report = json.loads(files["circuit/blink/report/board01.json"])
        self.assertEqual(report["conflicts"][0]["kind"], "identical_endpoints")
        netlist = json.loads(files["circuit/blink/vision-json/board01.json"])
        self.assertEqual(len(netlist["components"]), 6)  # the netlist json carries no conflict information
        self.assertNotIn("conflicts", netlist)

    def test_a_wire_in_a_mcu_hole_is_a_conflict(self):
        run, _ = self.run_blink(predictions={**BLINK, "wire": [*BLINK["wire"], ("f10", "j50")]})
        holes = {c.holes for c in run.results[0].report.conflicts}
        self.assertIn(("f10",), holes)

    def test_the_mcu_labels_can_be_given_in_either_convention(self):
        physical = make_manifest(mcu_spec={"hole_labels": "physical", "pins": {"D2": "f52", "GND": "e52"}})
        original = make_manifest(mcu_spec={"hole_labels": "breadboard-classifier", "pins": {"D2": "e12", "GND": "f12"}})
        predictions = {"wire": [("g52", "a12")], "resistor": BLINK["resistor"], "led": BLINK["led"]}
        outputs = []
        for manifest in (physical, original):
            run, files = self.run_blink(manifest, predictions=predictions)
            outputs.append(files["circuit/blink/vision-json/board01.json"])
        self.assertEqual(outputs[0], outputs[1])

    def test_circuit_outputs_are_kept_apart_from_single_model_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            simulate(make_manifest(name="resistor"), out)  # a manifest named like a checkpoint
            keypoints = make_keypoints([([xy("e16"), xy("i16")], 0.9)])
            fake = mock.MagicMock()
            fake.predict.return_value = keypoints
            with mock.patch.object(inference, "RFDETRKeypointPreview", return_value=fake), \
                    mock.patch.object(inference, "load_images", lambda paths, rectify: iter([(CANONICAL_IMAGE, Path("board01.jpg"))])), \
                    mock.patch("builtins.print"):
                inference.run(Path("resistor.pth"), [Path("board01.jpg")], "canonical", "canonical", model_type="rf-detr", out_dir=out)
            single = json.loads((out / "resistor" / "vision-json" / "board01.json").read_text())
            combined = json.loads((out / "circuit" / "resistor" / "vision-json" / "board01.json").read_text())
        self.assertEqual(single["name"], "board01 resistors")
        self.assertEqual(combined["name"], "board01 circuit")
        self.assertEqual(len(single["components"]), 1)
        self.assertEqual(len(combined["components"]), 5)

    def test_one_manifest_can_be_run_twice_without_leaking_state(self):
        manifest = make_manifest()
        with tempfile.TemporaryDirectory() as tmp:
            first = simulate(manifest, tmp).results[0].netlist.to_json()
            second = simulate(manifest, tmp).results[0].netlist.to_json()
        self.assertEqual(first, second)

    def test_the_physical_hole_mapping_is_what_combined_inference_uses(self):
        # a wire from the physical f52 to its neighbour: names come from physical_holes(), not Breadboard-Classifier's template
        original = dependency_template_holes()
        position = original["e12"]  # Breadboard-Classifier's name for the hole the physical labels call f52
        self.assertEqual(helpers.hole_at(position), "f52")


class CircuitCommandLineTests(unittest.TestCase):
    """The --circuit command line. run_circuit is mocked in most of these; the last ones run the whole thing."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.checkpoints = {}
        for kind, suffix in (("resistor", "pth"), ("led", "pth"), ("wire", "pth")):
            path = self.dir / f"{kind}.{suffix}"
            path.write_bytes(b"")  # a stand-in file: the models themselves are mocked
            self.checkpoints[kind] = path
        data = {"models": [{**model_spec(kind), "checkpoint": str(path)} for kind, path in self.checkpoints.items()], "mcu": MCU_SPEC}
        self.manifest_path = self.dir / "blink.json"
        self.manifest_path.write_text(json.dumps(data))
        self.lab_path = self.dir / "lab.json"
        self.lab_path.write_text(lab_netlist().to_json())

    def call_main(self, *argv, run_circuit=None):
        """Runs inference.main() with run_circuit() MOCKED (or the given replacement). Returns (the mock, SystemExit or None)."""
        stderr = io.StringIO()
        with mock.patch.object(sys, "argv", ["inference.py", *argv]), \
                mock.patch.object(inference, "run_circuit", run_circuit or mock.MagicMock(return_value=[])) as patched, \
                contextlib.redirect_stderr(stderr):
            try:
                inference.main()
            except SystemExit as exit_:
                return patched, exit_, stderr.getvalue()
        return patched, None, stderr.getvalue()

    def test_the_options_are_parsed(self):
        args = inference.build_parser().parse_args(["a.jpg", "--circuit", "m.json", "--lab", "l.json"])
        self.assertEqual((args.circuit, args.lab), (Path("m.json"), Path("l.json")))
        args = inference.build_parser().parse_args(["a.jpg"])
        self.assertEqual((args.circuit, args.lab), (None, None))

    def test_the_circuit_is_run_with_the_manifest_and_images(self):
        patched, exit_, _ = self.call_main("a.jpg", "b.jpg", "--circuit", str(self.manifest_path), "-o", str(self.dir / "out"), "--input-space", "raw")
        self.assertIsNone(exit_)
        manifest, images, input_space, out_dir, lab, lab_name = patched.call_args.args
        self.assertEqual([s.component_type for s in manifest.models], ["resistor", "led", "wire"])
        self.assertEqual(manifest.name, "blink")
        self.assertEqual(images, [Path("a.jpg"), Path("b.jpg")])
        self.assertEqual((input_space, out_dir, lab, lab_name), ("raw", self.dir / "out", None, None))

    def test_a_lab_is_loaded_and_passed_on(self):
        patched, exit_, _ = self.call_main("a.jpg", "--circuit", str(self.manifest_path), "--lab", str(self.lab_path))
        lab, lab_name = patched.call_args.args[4:]
        self.assertEqual((sorted(c.id for c in lab), lab_name), (["C1", "C2", "MCU"], "lab.json"))

    def test_options_that_belong_in_the_manifest_are_rejected(self):
        for flags in (["--model", "m.pth"], ["--model-type", "yolo"], ["--conf", "0.4"], ["--device", "cpu"],
                      ["--component-type", "led"], ["--component-type", "resistor"], ["--model-space", "raw"], ["--model-space", "canonical"]):
            with self.subTest(flags=flags):
                patched, exit_, stderr = self.call_main("a.jpg", "--circuit", str(self.manifest_path), *flags)
                self.assertEqual(exit_.code, 2)
                self.assertIn(flags[0], stderr)
                self.assertIn("cannot be used with --circuit", stderr)
                patched.assert_not_called()

    def test_options_that_apply_to_both_modes_are_allowed(self):
        patched, exit_, _ = self.call_main("a.jpg", "--circuit", str(self.manifest_path), "-o", "out", "--input-space", "canonical")
        self.assertIsNone(exit_)
        self.assertEqual(patched.call_args.args[2], "canonical")

    def test_lab_needs_circuit(self):
        patched, exit_, stderr = self.call_main("a.jpg", "--lab", str(self.lab_path))
        self.assertEqual(exit_.code, 2)
        self.assertIn("--lab only applies together with --circuit", stderr)

    def test_an_invalid_manifest_is_reported_and_nothing_runs(self):
        self.manifest_path.write_text(json.dumps({"models": [{"component_type": "capacitor"}]}))
        patched, exit_, _ = self.call_main("a.jpg", "--circuit", str(self.manifest_path))
        self.assertIn("invalid circuit manifest", str(exit_.code))
        self.assertIn("models[0].component_type", str(exit_.code))
        patched.assert_not_called()

    def test_missing_manifest_lab_and_checkpoints(self):
        patched, exit_, _ = self.call_main("a.jpg", "--circuit", str(self.dir / "none.json"))
        self.assertIn("manifest not found", str(exit_.code))
        patched, exit_, _ = self.call_main("a.jpg", "--circuit", str(self.manifest_path), "--lab", str(self.dir / "none.json"))
        self.assertIn("lab file not found", str(exit_.code))
        self.checkpoints["wire"].unlink()
        patched, exit_, _ = self.call_main("a.jpg", "--circuit", str(self.manifest_path))
        self.assertIn("Checkpoint path(s) not found", str(exit_.code))
        self.assertIn("wire.pth", str(exit_.code))
        patched.assert_not_called()

    def test_the_exit_status_follows_validation_against_a_lab(self):
        def results(*oks):
            return [SimpleNamespace(report=SimpleNamespace(ok=ok)) for ok in oks]
        for oks, expected in (((True, True), None), ((True, False), 1), ((False,), 1)):
            with self.subTest(oks=oks):
                _, exit_, _ = self.call_main("a.jpg", "--circuit", str(self.manifest_path), "--lab", str(self.lab_path),
                                            run_circuit=mock.MagicMock(return_value=results(*oks)))
                self.assertEqual(None if exit_ is None else exit_.code, expected)
        # without a lab nothing was asked to pass, so the status stays 0
        _, exit_, _ = self.call_main("a.jpg", "--circuit", str(self.manifest_path), run_circuit=mock.MagicMock(return_value=results(False)))
        self.assertIsNone(exit_)

    def test_a_lab_run_that_produced_no_circuit_is_not_a_pass(self):
        # every image failed to rectify, so nothing was validated: that must not look like success
        _, exit_, _ = self.call_main("a.jpg", "--circuit", str(self.manifest_path), "--lab", str(self.lab_path),
                                    run_circuit=mock.MagicMock(return_value=[]))
        self.assertIn("nothing was validated", str(exit_.code))

    def test_single_model_commands_still_use_run_and_not_run_circuit(self):
        with mock.patch.object(sys, "argv", ["inference.py", "a.jpg", "--component-type", "led", "--model", "l.pt", "--conf", "0.4", "--device", "cpu"]), \
                mock.patch.object(Path, "exists", return_value=True), \
                mock.patch.object(inference, "run") as run, mock.patch.object(inference, "run_circuit") as run_circuit:
            inference.main()
        run_circuit.assert_not_called()
        self.assertEqual(run.call_args.args[0], Path("l.pt"))
        self.assertEqual(run.call_args.kwargs, {"model_type": "yolo", "out_dir": Path("results"), "component_type": "led", "device": "cpu", "conf": 0.4})

    def test_single_model_confidence_arguments_are_unchanged(self):
        self.assertEqual(inference.confidence_kwargs("yolo", 0.4), {"conf": 0.4})
        self.assertEqual(inference.confidence_kwargs("rf-detr", 0.4), {"threshold": 0.4})
        self.assertEqual(inference.confidence_kwargs("yolo", None), {})

    def run_whole_command(self, prediction_overrides=None, lab=True):
        """inference.main() end to end with MOCKED models, photo loading and rectify. Returns (SystemExit or None, out dir)."""
        manifest = load_manifest(self.manifest_path, COMPONENT_CONFIGS)
        models = {}
        for spec in manifest.models:
            model = mock.MagicMock()
            pairs = {**BLINK, **(prediction_overrides or {})}[spec.component_type]
            model.predict.return_value = prediction_for(spec, pairs)
            models[spec.checkpoint] = model
        rect = SimpleNamespace(ok=True, photo_to_canonical=HOMOGRAPHY, canonical=CANONICAL_IMAGE)
        argv = ["inference.py", "board01.jpg", "--circuit", str(self.manifest_path), "-o", str(self.dir / "out")] + (["--lab", str(self.lab_path)] if lab else [])
        with mock.patch.object(sys, "argv", argv), mock.patch.object(inference, "RFDETRKeypointPreview", side_effect=lambda **kw: models[kw["pretrain_weights"]]), \
                mock.patch.object(inference, "rectify", return_value=rect), mock.patch.object(inference, "load_photo", return_value=RAW_IMAGE), \
                mock.patch("builtins.print"):
            try:
                inference.main()
            except SystemExit as exit_:
                return exit_, self.dir / "out"
        return None, self.dir / "out"

    def test_the_whole_command_writes_one_circuit_and_passes_a_matching_lab(self):
        exit_, out = self.run_whole_command()
        self.assertIsNone(exit_)
        netlist = Netlist.from_json((out / "circuit" / "blink" / "vision-json" / "board01.json").read_text())
        self.assertEqual(types_of(netlist), ["led", "mcu", "resistor", "wire", "wire"])
        self.assertTrue(json.loads((out / "circuit" / "blink" / "report" / "board01.json").read_text())["ok"])

    def test_the_whole_command_exits_with_status_1_for_a_wrong_circuit(self):
        exit_, out = self.run_whole_command({"wire": BLINK["wire"][:1]})
        self.assertEqual(exit_.code, 1)
        report = json.loads((out / "circuit" / "blink" / "report" / "board01.json").read_text())
        self.assertFalse(report["ok"])
        self.assertTrue((out / "circuit" / "blink" / "vision-json" / "board01.json").exists())  # the circuit is still written


if __name__ == "__main__":
    unittest.main()
