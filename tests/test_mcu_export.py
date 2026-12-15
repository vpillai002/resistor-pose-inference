"""The netlist that automatic MCU localization saves is the one that is validated, and Stone's own CLI agrees with it.

Simulated: the component predictions (no model runs) and the MCU localization (synthetic geometry through the real
``HoleMapper.map_located`` assignment, not a photo). Real: the hole assignment, ``lab_view``, the saved JSON, and the
installed Breadboard-Classifier checker, which is run both in-process and as ``python -m breadboard check`` on the file.
"""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from breadboard.check import check
from breadboard.graph import equivalent
from breadboard.netlist import Component, Netlist, Pin

from metro_integration import adapt_observation, lab_view
from tests.test_circuit import make_manifest
from tests.test_component_conversion import lab_netlist
from tests import test_metro_integration as metro
from tests.test_metro_integration import blink_predictions, diagnostics, neighbor, observe


def stone_check(netlist_path, lab_path=None):
    """Stone's original CLI on a saved file: (exit status, finding kinds)."""
    command = [sys.executable, "-m", "breadboard", "check", str(netlist_path), "--json"]
    if lab_path is not None:
        command += ["--lab", str(lab_path)]
    done = subprocess.run(command, capture_output=True, text=True, check=False)
    return done.returncode, [finding["kind"] for finding in json.loads(done.stdout)]


class ExportTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.directory = Path(self.folder.name)
        self.assignment = observe(20)
        self.lab = lab_netlist()
        self.lab_path = self.directory / "lab.json"
        self.lab_path.write_text(self.lab.to_json())

    def run_auto(self, predictions=None, lab="default", assignment=None):
        lab = self.lab if lab == "default" else lab
        assignment = assignment or self.assignment
        (result,) = metro.MetroCombinedTests.run_photos(
            self, self.directory, [assignment], [predictions or blink_predictions(assignment)], lab=lab)
        report = json.loads(result.report_path.read_text())
        return result, report

    def hole(self, pin):
        return self.assignment.pins[pin]["physical_holes_py_name"]

    def test_saved_json_of_a_correct_circuit_passes_stones_cli(self):
        result, report = self.run_auto()
        status, kinds = stone_check(result.json_path, self.lab_path)
        self.assertEqual((status, kinds), (0, []))
        self.assertTrue(report["ok"] and report["lab_compared"])
        self.assertEqual(report["mcu"]["exported_pins"], ["D2", "GND"])

    def test_saved_json_and_internal_validation_are_one_circuit(self):
        cases = {
            "correct": None,
            "no resistor": {**blink_predictions(self.assignment), "resistor": []},
            "wire in the wrong pin's column": {
                **blink_predictions(self.assignment), "wire": [(neighbor(self.hole("D3")), "a1"),
                                                               *blink_predictions(self.assignment)["wire"][1:]]},
        }
        for name, predictions in cases.items():
            with self.subTest(name):
                result, report = self.run_auto(predictions)
                saved = Netlist.from_json(json.loads(result.json_path.read_text()))
                self.assertEqual(saved.to_json(), result.netlist.to_json())
                in_process = sorted(f.kind for f in check(saved, self.lab))
                self.assertEqual(sorted(f["kind"] for f in report["findings"]), in_process)
                status, cli_kinds = stone_check(result.json_path, self.lab_path)
                self.assertEqual(sorted(cli_kinds), in_process)
                self.assertEqual(status == 0, report["ok"])

    def test_incorrect_wiring_is_still_reported(self):
        predictions = {**blink_predictions(self.assignment), "resistor": []}
        result, report = self.run_auto(predictions)
        self.assertFalse(report["ok"])
        self.assertIn("missing_component", [f["kind"] for f in report["findings"]])
        self.assertEqual(stone_check(result.json_path, self.lab_path)[0], 1)

    def test_a_pin_the_lab_does_not_use_is_kept_when_a_part_reaches_it(self):
        predictions = blink_predictions(self.assignment)
        predictions["wire"] = [(neighbor(self.hole("D3")), "a1"), predictions["wire"][1]]  # signal wire in D3's column
        result, report = self.run_auto(predictions)
        self.assertEqual(set(result.netlist.mcu().pins), {"D2", "D3", "GND"})
        self.assertFalse(report["ok"])
        status, kinds = stone_check(result.json_path, self.lab_path)
        self.assertEqual(status, 1)
        self.assertTrue(kinds)
        self.assertEqual(report["mcu"]["exported_pins"], ["D2", "D3", "GND"])

    def test_an_unrelated_pin_in_a_used_strip_cannot_be_filtered_out(self):
        predictions = blink_predictions(self.assignment)
        predictions["led"] = [("b2", neighbor(self.hole("D13")))]  # LED cathode in D13's column
        result, report = self.run_auto(predictions)
        self.assertIn("D13", result.netlist.mcu().pins)
        self.assertEqual(stone_check(result.json_path, self.lab_path)[0], 1)
        self.assertFalse(report["ok"])

    def test_a_part_in_an_mcu_pin_hole_is_still_a_conflict(self):
        predictions = blink_predictions(self.assignment)
        predictions["wire"] = [(self.hole("D13"), "a1"), predictions["wire"][1]]
        result, report = self.run_auto(predictions)
        self.assertIn("shared_hole", [c["kind"] for c in report["conflicts"]])
        self.assertFalse(report["ok"])

    def test_required_pin_is_kept_even_when_nothing_is_connected_to_it(self):
        predictions = blink_predictions(self.assignment)
        predictions["wire"] = predictions["wire"][1:]  # nothing reaches D2
        result, report = self.run_auto(predictions)
        self.assertIn("D2", result.netlist.mcu().pins)
        self.assertFalse(report["ok"])
        status, kinds = stone_check(result.json_path, self.lab_path)
        self.assertEqual(status, 1)
        self.assertTrue(kinds)

    def test_a_missing_required_pin_blocks_validation_and_the_export_cannot_pass(self):
        lab = Netlist(components=[
            Component("MCU", "mcu", origin="factory", pins={"D2": Pin("net:D2"), "GND": Pin("net:GND"), "RAW": Pin("net:RAW")}),
            Component("C1", "resistor", pins={"1": Pin("net:D2"), "2": Pin("net:mid")}),
            Component("C2", "led", pins={"anode": Pin("net:mid"), "cathode": Pin("net:GND")}),
            Component("C3", "resistor", pins={"1": Pin("net:RAW"), "2": Pin("net:mid")}),
        ])
        lab_path = self.directory / "raw_lab.json"
        lab_path.write_text(lab.to_json())
        result, report = self.run_auto(lab=lab)
        self.assertFalse(report["ok"])
        self.assertFalse(report["validated"] or report["lab_compared"])
        self.assertIn("RAW", " ".join(report["problems"]))
        self.assertEqual(report["mcu"]["export_basis"], "unfiltered")
        self.assertEqual(len(result.netlist.mcu().pins), 25)
        self.assertEqual(stone_check(result.json_path, lab_path)[0], 1)

    def test_full_localization_is_kept_in_the_report(self):
        result, report = self.run_auto()
        evidence = report["mcu"]
        self.assertEqual(len(evidence["physical_pins"]), 28)
        self.assertEqual(len(evidence["electrical_pins"]), 25)
        self.assertEqual(set(evidence["omitted_contacts"]), {"GND2", "AREF", "USB"})
        self.assertEqual(len(evidence["geometry"]["candidate"]), 28)
        self.assertEqual(evidence["export_basis"], "lab anchors and used strips")
        self.assertEqual(evidence["lab_anchor_pins"], evidence["exported_pins"])
        self.assertEqual(len(result.netlist.mcu().pins), 2)  # the saved file is the reduced one

    def test_without_a_lab_the_export_keeps_ground_and_the_pins_parts_reach(self):
        result, report = self.run_auto(lab=None)
        self.assertEqual(set(result.netlist.mcu().pins), {"D2", "GND"})
        self.assertEqual(report["mcu"]["export_basis"], "ground and used strips")
        self.assertIsNone(report["mcu"]["lab_anchor_pins"])
        self.assertFalse(report["lab_compared"])
        self.assertTrue(report["ok"], report["problems"] + report["findings"])
        self.assertEqual(stone_check(result.json_path), (0, []))

    def test_without_a_lab_a_part_on_an_unexpected_pin_still_shows(self):
        predictions = blink_predictions(self.assignment)
        predictions["wire"] = [(neighbor(self.hole("5V")), "a1"), predictions["wire"][1]]
        result, report = self.run_auto(predictions, lab=None)
        self.assertEqual(set(result.netlist.mcu().pins), {"5V", "GND"})
        self.assertIn("5V", report["mcu"]["exported_pins"])
        self.assertEqual(stone_check(result.json_path)[1], [f["kind"] for f in report["findings"]])

    def test_without_a_lab_a_part_on_an_omitted_contact_blocks_validation(self):
        omitted = self.assignment.pins["AREF"]["physical_holes_py_name"]
        predictions = blink_predictions(self.assignment)
        predictions["wire"] = [(neighbor(omitted), "a1"), predictions["wire"][1]]
        result, report = self.run_auto(predictions, lab=None)
        self.assertFalse(report["validated"] or report["ok"])
        self.assertIn("AREF", " ".join(report["problems"]))
        self.assertEqual(report["mcu"]["export_basis"], "unfiltered")

    def test_a_lab_without_an_mcu_is_not_compared_and_exports_like_no_lab(self):
        lab = Netlist(components=[Component("C1", "resistor", pins={"1": Pin("net:a"), "2": Pin("net:b")}),
                                  Component("C2", "led", pins={"anode": Pin("net:b"), "cathode": Pin("net:a")})])
        result, report = self.run_auto(lab=lab)
        self.assertFalse(report["lab_compared"] or report["ok"])
        self.assertEqual(set(result.netlist.mcu().pins), {"D2", "GND"})


class LabViewUnitTests(unittest.TestCase):
    def test_export_for_each_basis_comes_from_the_same_function(self):
        evidence = diagnostics()
        mcu = adapt_observation(observe(), evidence)
        parts = [Component("W", "wire", pins={"1": Pin(neighbor(mcu.pins["D13"].hole)), "2": Pin("a63")})]
        for lab, expected in ((None, {"GND", "D13"}), (lab_netlist(), {"D2", "GND", "D13"})):
            view, problems, _ = lab_view(Netlist(components=[mcu, *parts]), lab, evidence)
            self.assertFalse(problems)
            self.assertEqual(set(view.mcu().pins), expected)
            self.assertEqual(evidence.exported_pins, sorted(expected))

    def test_blocked_export_is_unfiltered(self):
        evidence = diagnostics()
        mcu = adapt_observation(observe(), evidence)
        lab = Netlist(components=[Component("MCU", "mcu", pins={"RAW": Pin("a1")})])
        view, problems, _ = lab_view(Netlist(components=[mcu]), lab, evidence)
        self.assertTrue(problems)
        self.assertEqual(set(view.mcu().pins), set(mcu.pins))
        self.assertEqual(evidence.export_basis, "unfiltered")


class ManualMcuUnchangedTests(unittest.TestCase):
    def test_manual_mcu_is_exported_exactly_as_configured(self):
        assignment = observe(20)
        pins = {"D2": assignment.pins["D2"]["physical_holes_py_name"], "GND": assignment.pins["GND1"]["physical_holes_py_name"],
                "D3": assignment.pins["D3"]["physical_holes_py_name"]}
        manifest = make_manifest(mcu_spec={"hole_labels": "physical", "pins": pins})
        with tempfile.TemporaryDirectory() as directory:
            (result,) = metro.MetroCombinedTests.run_photos(self, directory, [], [blink_predictions(assignment)], manifest=manifest)
            evidence = json.loads(result.report_path.read_text())["mcu"]
        self.assertEqual({name: pin.hole for name, pin in result.netlist.mcu().pins.items()}, pins)
        self.assertEqual(evidence["provenance"], "manual")
        self.assertIsNone(evidence["export_basis"])


if __name__ == "__main__":
    unittest.main()
