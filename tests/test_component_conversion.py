"""Simulated-prediction tests for resistor and LED conversion.

No model is loaded and nothing is downloaded: predictions are synthetic ``supervision.KeyPoints`` built from the
real canonical hole coordinates of Breadboard-Classifier's ``template_holes()``.

What is real and what is mocked:
- Real: ``helpers`` conversion, ``remap_keypoints``, ``inference.predict_yolo``'s conversion of ultralytics
  ``Results`` objects (built from synthetic tensors), and Breadboard-Classifier's ``Netlist`` and ``equivalent``.
- Mocked: the YOLO and RF-DETR model objects (their ``predict`` just returns the simulated prediction), image loading,
  and ``rectify``. No test here performs real model inference or real board rectification, so none of them show how
  an actual checkpoint behaves.

Run from the project root with:
    uv run python -m unittest discover -s tests -t .
"""

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np
import supervision as sv
import torch
from ultralytics.engine.results import Results

import inference
import helpers
from helpers import hole_at, keypoints_to_components, remap_keypoints
from inference import COMPONENT_CONFIGS, DEFAULT_RESISTOR_MODEL, build_parser

from breadboard.board import node_of
from breadboard.check import check
from breadboard.graph import equivalent
from breadboard.netlist import COMPONENT_TYPES, Component, Netlist, NetlistError, Pin
from breadboard.rectify import template_holes as dependency_template_holes
from physical_holes import physical_holes
from physical_holes import physical_holes as template_holes
from rfdetr.config import RFDETRKeypointPreviewConfig
from ultralytics.cfg import get_cfg

HOLES = template_holes()


def xy(hole, dx=0.0, dy=0.0):
    """Canonical pixel position of a real hole, optionally nudged by a few pixels."""
    x, y = HOLES[hole]
    return (x + dx, y + dy)


def make_keypoints(detections, class_id=0):
    """detections: list of (endpoint_positions, confidence) -> sv.KeyPoints for a standalone model."""
    return sv.KeyPoints(
        xy=np.array([pts for pts, _ in detections], dtype=np.float32),
        class_id=np.full(len(detections), class_id, dtype=int),
        detection_confidence=np.array([conf for _, conf in detections], dtype=np.float32),
    )


def convert(keypoints, component_type, **kwargs):
    cfg = COMPONENT_CONFIGS[component_type]
    return keypoints_to_components(
        cfg.class_names,
        keypoints,
        pin_keypoint_masks=cfg.pin_keypoint_masks,
        pin_names=cfg.pin_names,
        component_attrs=cfg.component_attrs,
        **kwargs,
    )


def mcu(**pins):
    return Component(id="MCU", type="mcu", pins={k: Pin(v) for k, v in pins.items()}, origin="factory")


class LedConversionTests(unittest.TestCase):
    def test_endpoints_map_to_expected_holes(self):
        (led,) = convert(make_keypoints([([xy("b24"), xy("b28")], 0.9)]), "led")
        self.assertEqual(led.pins["anode"].hole, "b24")
        self.assertEqual(led.pins["cathode"].hole, "b28")

    def test_slightly_offset_coordinates_snap_to_nearest_hole(self):
        pitch = abs(HOLES["b24"][0] - HOLES["b25"][0])
        off = 0.3 * pitch  # well under half a pitch, so the nearest hole is unambiguous
        (led,) = convert(make_keypoints([([xy("b24", off, -off), xy("b28", -off, off)], 0.9)]), "led")
        self.assertEqual([led.pins["anode"].hole, led.pins["cathode"].hole], ["b24", "b28"])

    def test_component_shape_and_unknown_direction(self):
        (led,) = convert(make_keypoints([([xy("b24"), xy("b28")], 0.9)]), "led")
        self.assertEqual(led.type, "led")
        self.assertEqual(led.id, "led-b24-b28")
        self.assertEqual(list(led.pins), ["anode", "cathode"])
        self.assertEqual(led.attrs, {"direction": "unknown"})
        self.assertFalse(led.direction_known)
        self.assertAlmostEqual(led.pins["anode"].confidence, 0.9, places=5)

    def test_json_round_trip_with_real_netlist(self):
        components = convert(make_keypoints([([xy("b24"), xy("b28")], 0.75)]), "led")
        text = Netlist(components=components, name="board leds").to_json()

        data = json.loads(text)
        self.assertEqual(data["name"], "board leds")
        self.assertEqual(
            data["components"],
            [{
                "id": "led-b24-b28",
                "type": "led",
                "pins": {
                    "anode": {"hole": "b24", "confidence": 0.75},
                    "cathode": {"hole": "b28", "confidence": 0.75},
                },
                "attrs": {"direction": "unknown"},
            }],
        )

        restored = Netlist.from_json(text)
        self.assertEqual(restored.to_json(), text)
        led = restored["led-b24-b28"]
        self.assertFalse(led.direction_known)
        self.assertEqual(led.pins["anode"].hole, "b24")

    def test_reversed_endpoint_order_does_not_imply_polarity(self):
        forward = convert(make_keypoints([([xy("b24"), xy("b28")], 0.9)]), "led")[0]
        backward = convert(make_keypoints([([xy("b28"), xy("b24")], 0.9)]), "led")[0]

        # same span, so same id (and same dedup key); only the leg labels follow keypoint order
        self.assertEqual(forward.id, backward.id)
        self.assertEqual({p.hole for p in forward.pins.values()}, {p.hole for p in backward.pins.values()})
        for led in (forward, backward):
            self.assertEqual(led.attrs, {"direction": "unknown"})
            self.assertFalse(led.direction_known)

    def test_duplicate_detections_are_deduplicated(self):
        keypoints = make_keypoints([
            ([xy("b24"), xy("b28")], 0.60),
            ([xy("b28", 1, 1), xy("b24", -1, 1)], 0.95),  # same holes, reversed and slightly offset
            ([xy("d40"), xy("d44")], 0.80),
        ])
        components = convert(keypoints, "led")
        self.assertEqual(sorted(c.id for c in components), ["led-b24-b28", "led-d40-d44"])
        kept = next(c for c in components if c.id == "led-b24-b28")
        self.assertAlmostEqual(kept.pins["anode"].confidence, 0.95, places=5)

    def test_components_do_not_share_attrs(self):
        a, b = convert(make_keypoints([([xy("b24"), xy("b28")], 0.9), ([xy("d40"), xy("d44")], 0.9)]), "led")
        a.attrs["color"] = "red"
        self.assertEqual(b.attrs, {"direction": "unknown"})
        self.assertEqual(COMPONENT_CONFIGS["led"].component_attrs, [{"direction": "unknown"}])

    def test_pin_name_count_must_match_selected_keypoints(self):
        keypoints = make_keypoints([([xy("b24"), xy("b28")], 0.9)])
        with self.assertRaises(ValueError):
            keypoints_to_components(["led"], keypoints, pin_names=[["anode"]])


class DownstreamUnknownDirectionTests(unittest.TestCase):
    """Checks Breadboard-Classifier's handling of the direction: unknown LEDs produced here."""

    @staticmethod
    def blink(led_a, led_b, led_type="led"):
        resistor = convert(make_keypoints([([xy("a10"), xy("a20")], 0.9)]), "resistor")
        led = convert(make_keypoints([([xy(led_a), xy(led_b)], 0.9)]), led_type)
        return Netlist(components=[mcu(D2="a10", GND="a30"), *resistor, *led])

    @staticmethod
    def reference(reverse=False):
        a, b = ("a30", "a20") if reverse else ("a20", "a30")
        return Netlist(components=[
            mcu(D2="a10", GND="a30"),
            Component(id="C1", type="resistor", pins={"1": Pin("a10"), "2": Pin("a20")}),
            Component(id="C2", type="led", pins={"anode": Pin(a), "cathode": Pin(b)}),
        ])

    def test_unknown_direction_led_matches_either_way_round(self):
        for led_a, led_b in (("a20", "a30"), ("a30", "a20")):
            with self.subTest(endpoints=(led_a, led_b)):
                student = self.blink(led_a, led_b)
                self.assertTrue(equivalent(student, self.reference()))
                self.assertTrue(equivalent(student, self.reference(reverse=True)))

    def test_known_direction_led_is_still_checked_for_polarity(self):
        # Control: without direction: unknown the same pipeline output would be treated as polarised
        student = self.blink("a30", "a20")
        student["led-a20-a30"].attrs.clear()
        self.assertFalse(equivalent(student, self.reference()))

    def test_unknown_direction_led_still_needs_the_right_holes(self):
        student = self.blink("a20", "a31")
        self.assertFalse(equivalent(student, self.reference()))


class ResistorRegressionTests(unittest.TestCase):
    PAIR = ([xy("e16"), xy("i16")], 0.75)  # exactly representable in float32, so JSON compares exactly

    def test_legacy_call_without_new_arguments_is_unchanged(self):
        keypoints = make_keypoints([self.PAIR])
        (res,) = keypoints_to_components(
            inference.CLASS_NAMES, keypoints, pin_keypoint_masks=inference.PIN_KEYPOINT_MASKS
        )
        self.assertEqual(res.type, "resistor")
        self.assertEqual(res.id, "resistor-e16-i16")
        self.assertEqual(list(res.pins), ["1", "2"])
        self.assertEqual([p.hole for p in res.pins.values()], ["e16", "i16"])
        self.assertEqual(res.attrs, {})

    def test_legacy_call_json_structure(self):
        (res,) = keypoints_to_components(
            ["resistor"], make_keypoints([self.PAIR]), pin_keypoint_masks=np.array([[1, 1]], dtype=bool)
        )
        data = json.loads(Netlist(components=[res], name="img resistors").to_json())
        self.assertEqual(data["components"], [{
            "id": "resistor-e16-i16",
            "type": "resistor",
            "pins": {"1": {"hole": "e16", "confidence": 0.75}, "2": {"hole": "i16", "confidence": 0.75}},
        }])

    def test_resistor_config_matches_legacy_output(self):
        keypoints = make_keypoints([self.PAIR, ([xy("d28"), xy("c23")], 0.7)])
        legacy = keypoints_to_components(
            inference.CLASS_NAMES, keypoints, pin_keypoint_masks=inference.PIN_KEYPOINT_MASKS
        )
        configured = convert(keypoints, "resistor")
        self.assertEqual(
            Netlist(components=legacy).to_json(), Netlist(components=configured).to_json()
        )

    def test_resistor_deduplication_and_offset_snapping(self):
        keypoints = make_keypoints([
            ([xy("e16"), xy("i16")], 0.5),
            ([xy("i16", 2, -2), xy("e16", -2, 2)], 0.9),
        ])
        (res,) = convert(keypoints, "resistor")
        self.assertAlmostEqual(res.pins["1"].confidence, 0.9, places=5)
        self.assertEqual(res.id, "resistor-e16-i16")


class CliAndRunTests(unittest.TestCase):
    def test_component_type_defaults_to_resistor_and_is_independent_of_model_type(self):
        parser = build_parser()
        self.assertEqual(parser.parse_args(["img.jpg"]).component_type, "resistor")
        for model_type in ("yolo", "rf-detr"):
            args = parser.parse_args(["img.jpg", "--model-type", model_type, "--component-type", "led"])
            self.assertEqual((args.model_type, args.component_type), (model_type, "led"))
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            parser.parse_args(["img.jpg", "--component-type", "capacitor"])

    def run_in(self, out_dir, model_type, holes, model_name="fake", **run_kwargs):
        """Runs inference.run() with a MOCKED model returning a simulated prediction, writing into out_dir."""
        keypoints = make_keypoints([([xy(holes[0]), xy(holes[1])], 0.9)])
        image = np.full((340, 1024, 3), 255, dtype=np.uint8)
        fake_model = mock.MagicMock()
        fake_model.predict.return_value = keypoints
        suffix = ".pth" if model_type == "rf-detr" else ".pt"
        with mock.patch.object(inference, "load_images", lambda paths, rectify: iter([(image, Path("board01.jpg"))])), \
                mock.patch.object(inference, "RFDETRKeypointPreview", return_value=fake_model), \
                mock.patch.object(inference, "YOLO", return_value=fake_model), \
                mock.patch.object(inference, "predict_yolo", lambda model, img, **kw: keypoints), \
                mock.patch("builtins.print"):
            inference.run(
                Path(f"{model_name}{suffix}"), [Path("board01.jpg")], "canonical", "canonical",
                model_type=model_type, out_dir=out_dir, **run_kwargs,
            )

    def run_pipeline(self, model_type, holes, **run_kwargs):
        """Runs inference.run() with a faked model returning a simulated prediction. Returns the parsed JSON."""
        with tempfile.TemporaryDirectory() as tmp:
            self.run_in(Path(tmp), model_type, holes, **run_kwargs)
            # resistor outputs keep the original <out>/<checkpoint stem> layout, LED outputs go under <out>/led
            root = Path(tmp) / ("led" if run_kwargs.get("component_type") == "led" else "") / "fake"
            self.assertTrue((root / "annotated" / "board01.png").exists())
            return json.loads((root / "vision-json" / "board01.json").read_text())

    def test_run_writes_led_json_for_both_model_frameworks(self):
        for model_type in ("yolo", "rf-detr"):
            with self.subTest(model_type=model_type):
                data = self.run_pipeline(model_type, ("b24", "b28"), component_type="led")
                self.assertEqual(data["name"], "board01 leds")
                (comp,) = data["components"]
                self.assertEqual(comp["type"], "led")
                self.assertEqual(comp["attrs"], {"direction": "unknown"})
                self.assertEqual({k: v["hole"] for k, v in comp["pins"].items()}, {"anode": "b24", "cathode": "b28"})
                Netlist.from_json(data)  # loads with the real downstream implementation

    def test_run_defaults_to_resistor_output(self):
        for model_type in ("yolo", "rf-detr"):
            with self.subTest(model_type=model_type):
                data = self.run_pipeline(model_type, ("e16", "i16"))
                self.assertEqual(data["name"], "board01 resistors")
                (comp,) = data["components"]
                self.assertEqual((comp["type"], comp["id"]), ("resistor", "resistor-e16-i16"))
                self.assertNotIn("attrs", comp)
                self.assertEqual(list(comp["pins"]), ["1", "2"])

    def test_run_rejects_unknown_component_type(self):
        with self.assertRaises(SystemExit):
            inference.run(Path("fake.pt"), [], "canonical", "canonical", model_type="yolo", component_type="capacitor")

    def test_resistor_and_led_outputs_do_not_overwrite_each_other(self):
        # the same checkpoint filename and image name are used for both component types
        for first, second in (("resistor", "led"), ("led", "resistor")):
            with self.subTest(order=(first, second)), tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp)
                holes = {"resistor": ("e16", "i16"), "led": ("b24", "b28")}
                for component_type in (first, second):
                    self.run_in(out, "yolo", holes[component_type], model_name="shared", component_type=component_type)

                # resistor outputs keep their original location, LED outputs are separate
                resistor_json = out / "shared" / "vision-json" / "board01.json"
                led_json = out / "led" / "shared" / "vision-json" / "board01.json"
                self.assertTrue((out / "shared" / "annotated" / "board01.png").exists())
                self.assertTrue((out / "led" / "shared" / "annotated" / "board01.png").exists())

                resistor_data = json.loads(resistor_json.read_text())
                led_data = json.loads(led_json.read_text())
                self.assertEqual(resistor_data["name"], "board01 resistors")
                self.assertEqual([c["type"] for c in resistor_data["components"]], ["resistor"])
                self.assertEqual(led_data["name"], "board01 leds")
                self.assertEqual([c["type"] for c in led_data["components"]], ["led"])


class CheckpointRequirementTests(unittest.TestCase):
    """An LED run must never silently fall back to the resistor checkpoint.

    This only checks that a checkpoint was chosen explicitly. Nothing can tell from a path whether the file
    really is an LED model.
    """

    @staticmethod
    def call_main(*argv):
        """Runs inference.main() with a MOCKED run(). Returns (the run mock, the SystemExit or None)."""
        with mock.patch.object(sys, "argv", ["inference.py", "img.jpg", *argv]), \
                mock.patch.object(Path, "exists", return_value=True), \
                mock.patch.object(inference, "run") as run:
            try:
                inference.main()
            except SystemExit as e:
                return run, e
        return run, None

    def test_resolve_model_path(self):
        self.assertEqual(inference.resolve_model_path("resistor", None), DEFAULT_RESISTOR_MODEL)
        self.assertEqual(inference.resolve_model_path("resistor", Path("r.pt")), Path("r.pt"))
        self.assertEqual(inference.resolve_model_path("led", Path("l.pt")), Path("l.pt"))
        with self.assertRaises(SystemExit):
            inference.resolve_model_path("led", None)

    def test_cli_led_without_model_is_rejected(self):
        run, exit_ = self.call_main("--component-type", "led")
        self.assertIsNotNone(exit_)
        self.assertIn("--model", str(exit_.code))
        run.assert_not_called()

    def test_cli_led_with_explicit_model_is_accepted(self):
        run, exit_ = self.call_main("--component-type", "led", "--model", "somewhere/leds.pt")
        self.assertIsNone(exit_)
        run.assert_called_once()
        self.assertEqual(run.call_args.args[0], Path("somewhere/leds.pt"))
        self.assertEqual(run.call_args.kwargs["component_type"], "led")

    def test_cli_resistor_default_checkpoint_is_preserved(self):
        run, exit_ = self.call_main()
        self.assertIsNone(exit_)
        self.assertEqual(run.call_args.args[0], DEFAULT_RESISTOR_MODEL)
        self.assertEqual(run.call_args.kwargs["component_type"], "resistor")

        run, exit_ = self.call_main("--model", "mine.pt")
        self.assertEqual(run.call_args.args[0], Path("mine.pt"))

    def test_run_led_without_checkpoint_is_rejected_before_loading_anything(self):
        for model_type in ("yolo", "rf-detr"):
            with self.subTest(model_type=model_type), tempfile.TemporaryDirectory() as tmp, \
                    mock.patch.object(inference, "YOLO") as yolo, \
                    mock.patch.object(inference, "RFDETRKeypointPreview") as rfdetr:
                with self.assertRaises(SystemExit):
                    inference.run(None, [], "canonical", "canonical", model_type=model_type,
                                  out_dir=Path(tmp), component_type="led")
                yolo.assert_not_called()
                rfdetr.assert_not_called()
                self.assertEqual(list(Path(tmp).iterdir()), [])  # no output directories were created

    def test_run_resistor_without_checkpoint_uses_the_default(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(inference, "RFDETRKeypointPreview") as rfdetr:
            inference.run(None, [], "canonical", "canonical", model_type="rf-detr", out_dir=Path(tmp))
            rfdetr.assert_called_once_with(pretrain_weights=DEFAULT_RESISTOR_MODEL)
            self.assertTrue((Path(tmp) / DEFAULT_RESISTOR_MODEL.stem / "vision-json").is_dir())


class LedPolarityDefaultTests(unittest.TestCase):
    """The conversion helper must not imply a known LED direction just because attrs were left out."""

    KP = make_keypoints([([xy("b24"), xy("b28")], 0.75)])
    PIN_NAMES = [["anode", "cathode"]]

    def led(self, **kwargs):
        (led,) = keypoints_to_components(["led"], self.KP, pin_names=self.PIN_NAMES, **kwargs)
        return led

    def test_omitted_attrs_default_to_unknown_direction(self):
        for component_attrs in (None, [{}]):
            with self.subTest(component_attrs=component_attrs):
                led = self.led(component_attrs=component_attrs)
                self.assertEqual(led.attrs, {"direction": "unknown"})
                self.assertFalse(led.direction_known)

    def test_other_attrs_do_not_drop_the_unknown_direction(self):
        led = self.led(component_attrs=[{"color": "red"}])
        self.assertEqual(led.attrs, {"color": "red", "direction": "unknown"})

    def test_the_default_does_not_modify_the_callers_config(self):
        config = [{"color": "red"}]
        self.led(component_attrs=config)
        self.assertEqual(config, [{"color": "red"}])

    def test_resistor_attrs_are_untouched(self):
        kp = make_keypoints([([xy("e16"), xy("i16")], 0.75)])
        (plain,) = keypoints_to_components(["resistor"], kp)
        (with_attrs,) = keypoints_to_components(["resistor"], kp, component_attrs=[{"ohms": 330}])
        self.assertEqual(plain.attrs, {})
        self.assertEqual(with_attrs.attrs, {"ohms": 330})

    def test_established_polarity_can_be_requested_explicitly(self):
        # keypoint order is taken as anode then cathode, so a reversed prediction is a different LED
        kp = make_keypoints([([xy("b24"), xy("b28")], 0.9), ([xy("b28"), xy("b24")], 0.8)])
        forward, backward = keypoints_to_components(
            ["led"], kp, pin_names=self.PIN_NAMES, polarity_known=[True], dedup=False
        )
        for led in (forward, backward):
            self.assertEqual(led.attrs, {})
            self.assertTrue(led.direction_known)
        self.assertEqual((forward.pins["anode"].hole, backward.pins["anode"].hole), ("b24", "b28"))
        Netlist.from_json(Netlist(components=[forward, backward]).to_json())  # still valid for the dependency

    def test_known_polarity_is_refused_with_deduplication(self):
        # dedup merges reversed detections, which would silently discard a known polarity
        with self.assertRaisesRegex(ValueError, "polarity-aware deduplication"):
            self.led(polarity_known=[True])

    def test_known_polarity_conflicts_with_an_explicit_unknown_direction(self):
        with self.assertRaisesRegex(ValueError, "known polarity"):
            keypoints_to_components(
                ["led"], self.KP, pin_names=self.PIN_NAMES,
                component_attrs=[{"direction": "unknown"}], polarity_known=[True], dedup=False,
            )

    def test_led_config_is_unknown_even_without_its_attrs(self):
        cfg = COMPONENT_CONFIGS["led"]
        (led,) = keypoints_to_components(cfg.class_names, self.KP, pin_keypoint_masks=cfg.pin_keypoint_masks,
                                         pin_names=cfg.pin_names)
        self.assertFalse(led.direction_known)


class PredictionValidationTests(unittest.TestCase):
    PAIR = [xy("b24"), xy("b28")]

    def test_out_of_range_class_id_is_rejected(self):
        for component_type in ("led", "resistor"):
            with self.subTest(component_type=component_type):
                with self.assertRaisesRegex(ValueError, "class_id 1, but class_names only defines"):
                    convert(make_keypoints([(self.PAIR, 0.9)], class_id=1), component_type)

    def test_negative_class_id_is_rejected(self):
        # -1 would otherwise silently index the last entry of every per-class list
        for component_type in ("led", "resistor"):
            with self.subTest(component_type=component_type):
                with self.assertRaisesRegex(ValueError, "class_id -1, but class_names only defines"):
                    convert(make_keypoints([(self.PAIR, 0.9)], class_id=-1), component_type)

    def test_missing_class_id_is_rejected(self):
        kp = sv.KeyPoints(xy=np.array([self.PAIR], dtype=np.float32), detection_confidence=np.array([0.9], dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "class_id is required"):
            convert(kp, "led")

    def test_no_detections_gives_no_components(self):
        self.assertEqual(convert(sv.KeyPoints.empty(), "led"), [])
        self.assertEqual(convert(sv.KeyPoints.empty(), "resistor"), [])

    def test_wrong_keypoint_count_is_rejected(self):
        for component_type in ("led", "resistor"):
            for points in (self.PAIR + [xy("b30")], self.PAIR[:1]):
                with self.subTest(component_type=component_type, keypoints=len(points)):
                    with self.assertRaisesRegex(ValueError, rf"has {len(points)} keypoints, but the pin mask"):
                        convert(make_keypoints([(points, 0.9)]), component_type)

    def test_per_class_config_must_cover_the_detected_class(self):
        kp = make_keypoints([(self.PAIR, 0.9)], class_id=1)
        names = ["resistor", "led"]
        full = dict(pin_keypoint_masks=np.array([[1, 1], [1, 1]], dtype=bool), pin_names=[["1", "2"], ["anode", "cathode"]],
                    component_attrs=[{}, {}], polarity_known=[False, False])
        self.assertEqual([c.type for c in keypoints_to_components(names, kp, **full)], ["led"])
        for key in full:
            with self.subTest(short=key):
                short = {**full, key: full[key][:1]}
                with self.assertRaisesRegex(ValueError, f"{key} has no entry for class_id 1"):
                    keypoints_to_components(names, kp, **short)


def yolo_results(detections, names=None):
    """A real ultralytics Results built from synthetic tensors. detections: list of (box xyxy, conf, class, keypoints)."""
    boxes = torch.tensor([[*box, conf, cls] for box, conf, cls, _ in detections], dtype=torch.float32).reshape(-1, 6)
    kps = torch.tensor([pts for *_, pts in detections], dtype=torch.float32).reshape(-1, 2, 2)
    return Results(orig_img=np.zeros((340, 1024, 3), np.uint8), path="board01.jpg",
                   names=names or {0: "led"}, boxes=boxes, keypoints=kps)


class AdapterTests(unittest.TestCase):
    """predict_yolo and the RF-DETR hand-off. The YOLO result conversion is real; the model objects are MOCKED."""

    IMAGE = np.arange(340 * 1024 * 3, dtype=np.uint8).reshape(340, 1024, 3)

    @staticmethod
    def led_result():
        return yolo_results([
            ((100, 50, 200, 90), 0.75, 0, [xy("b24"), xy("b28")]),
            ((300, 60, 380, 100), 0.5, 0, [xy("d40"), xy("d44")]),
        ])

    def test_predict_yolo_converts_real_ultralytics_results(self):
        model = mock.MagicMock()
        model.predict.return_value = [self.led_result()]
        kp = inference.predict_yolo(model, self.IMAGE, conf=0.4)

        (call,) = model.predict.call_args_list
        np.testing.assert_array_equal(call.args[0], self.IMAGE[..., ::-1])  # ultralytics treats numpy images as BGR
        self.assertEqual(call.kwargs, {"conf": 0.4})
        np.testing.assert_allclose(kp.xy, [[xy("b24"), xy("b28")], [xy("d40"), xy("d44")]], atol=1e-3)
        self.assertEqual(kp.class_id.tolist(), [0, 0])
        np.testing.assert_allclose(kp.detection_confidence, [0.75, 0.5])
        np.testing.assert_allclose(kp.data["xyxy"], [[100, 50, 200, 90], [300, 60, 380, 100]])

        leds = convert(kp, "led")
        self.assertEqual(sorted(c.id for c in leds), ["led-b24-b28", "led-d40-d44"])
        self.assertTrue(all(not c.direction_known for c in leds))

    def test_predict_yolo_without_detections(self):
        model = mock.MagicMock()
        model.predict.return_value = [yolo_results([])]
        kp = inference.predict_yolo(model, self.IMAGE)
        self.assertEqual(len(kp), 0)
        self.assertEqual(convert(kp, "led"), [])

    def test_multi_class_yolo_output_is_rejected_by_a_standalone_led_config(self):
        # a model that also detects another class is outside the standalone LED contract (class 0 only)
        model = mock.MagicMock()
        model.predict.return_value = [yolo_results([((0, 0, 10, 10), 0.9, 1, [xy("b24"), xy("b28")])], names={0: "led", 1: "x"})]
        with self.assertRaisesRegex(ValueError, "class_id 1"):
            convert(inference.predict_yolo(model, self.IMAGE), "led")

    def run_with_model(self, model_type, prediction, out_dir, **run_kwargs):
        """run() with a MOCKED model whose predict() returns the given prediction. predict_yolo is NOT mocked."""
        fake_model = mock.MagicMock()
        fake_model.predict.return_value = prediction
        image = np.full((340, 1024, 3), 255, dtype=np.uint8)
        with mock.patch.object(inference, "load_images", lambda paths, rectify: iter([(image, Path("board01.jpg"))])), \
                mock.patch.object(inference, "RFDETRKeypointPreview", return_value=fake_model), \
                mock.patch.object(inference, "YOLO", return_value=fake_model), \
                mock.patch("builtins.print"):
            inference.run(Path("m.pth" if model_type == "rf-detr" else "m.pt"), [Path("board01.jpg")], "canonical", "canonical",
                          model_type=model_type, out_dir=out_dir, **run_kwargs)
        return fake_model

    def test_run_through_the_real_yolo_adapter_writes_led_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = self.run_with_model("yolo", [self.led_result()], Path(tmp), component_type="led", conf=0.3)
            self.assertEqual(model.predict.call_args.kwargs, {"conf": 0.3})
            data = json.loads((Path(tmp) / "led" / "m" / "vision-json" / "board01.json").read_text())
        self.assertEqual(sorted(c["id"] for c in data["components"]), ["led-b24-b28", "led-d40-d44"])
        self.assertEqual({c["attrs"]["direction"] for c in data["components"]}, {"unknown"})

    def test_run_forwards_the_rf_detr_threshold_and_accepts_empty_predictions(self):
        for prediction in (make_keypoints([([xy("b24"), xy("b28")], 0.9)]), sv.KeyPoints.empty()):
            with self.subTest(detections=len(prediction)), tempfile.TemporaryDirectory() as tmp:
                model = self.run_with_model("rf-detr", prediction, Path(tmp), component_type="led", threshold=0.3)
                self.assertEqual(model.predict.call_args.kwargs, {"threshold": 0.3})
                data = json.loads((Path(tmp) / "led" / "m" / "vision-json" / "board01.json").read_text())
                self.assertEqual(len(data["components"]), len(prediction))


# photo -> canonical homography with scale, shear, translation and perspective, so raw coordinates are far from the holes
HOMOGRAPHY = np.array([[0.9, 0.05, 20.0], [0.02, 1.1, -5.0], [1e-4, 2e-4, 1.0]])


def to_raw(canonical_points):
    """Inverse of HOMOGRAPHY: where canonical points would be in the raw photo."""
    pts = np.asarray(canonical_points, dtype=np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, np.linalg.inv(HOMOGRAPHY)).reshape(np.shape(canonical_points)).astype(np.float32)


class RawSpaceTests(unittest.TestCase):
    """Model run on raw photos, with keypoints remapped to canonical space. rectify and image loading are MOCKED."""

    CANONICAL = [xy("b24"), xy("b28")]

    def raw_keypoints(self, with_box=True):
        raw = to_raw([self.CANONICAL])
        data = {"xyxy": np.array([[*raw[0].min(axis=0) - 5, *raw[0].max(axis=0) + 5]], dtype=np.float32)} if with_box else {}
        return sv.KeyPoints(xy=raw, class_id=np.array([0]), detection_confidence=np.array([0.9], dtype=np.float32), data=data)

    def test_remap_keypoints_maps_raw_points_and_boxes_to_canonical(self):
        kp = self.raw_keypoints()
        before = kp.xy.copy()
        out = remap_keypoints(kp, HOMOGRAPHY)

        np.testing.assert_allclose(out.xy, [self.CANONICAL], atol=1e-2)
        np.testing.assert_array_equal(kp.xy, before)  # the input is not modified
        x1, y1, x2, y2 = kp.data["xyxy"][0]
        corners = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32).reshape(-1, 1, 2)
        warped = cv2.perspectiveTransform(corners, HOMOGRAPHY).reshape(4, 2)
        np.testing.assert_allclose(out.data["xyxyxyxy"][0], warped, atol=1e-2)
        np.testing.assert_allclose(out.data["xyxy"][0], [*warped.min(axis=0), *warped.max(axis=0)], atol=1e-2)

    def test_remap_keypoints_without_a_box(self):
        out = remap_keypoints(self.raw_keypoints(with_box=False), HOMOGRAPHY)
        np.testing.assert_allclose(out.xy, [self.CANONICAL], atol=1e-2)
        self.assertNotIn("xyxyxyxy", out.data)

    def test_raw_coordinates_would_snap_to_the_wrong_holes_without_remapping(self):
        # guards the tests below: they only prove remapping if the raw positions really land on other holes
        raw_holes = [hole_at(p) for p in self.raw_keypoints().xy[0]]
        self.assertNotEqual(raw_holes, ["b24", "b28"])

    def run_raw(self, out_dir, rect_ok=True, model_space="raw", keypoints=None, **run_kwargs):
        """Returns (rectify mock, recorded should_rectify flags)."""
        flags = []
        raw_image = np.full((480, 640, 3), 255, dtype=np.uint8)

        def load_images(paths, should_rectify):
            flags.append(should_rectify)
            return iter([(raw_image, Path("board01.jpg"))])

        rect = SimpleNamespace(ok=rect_ok, photo_to_canonical=HOMOGRAPHY, canonical=np.full((340, 1024, 3), 255, np.uint8))
        model = mock.MagicMock()
        model.predict.return_value = keypoints if keypoints is not None else self.raw_keypoints()
        with mock.patch.object(inference, "load_images", load_images), \
                mock.patch.object(inference, "rectify", return_value=rect) as rectify, \
                mock.patch.object(inference, "RFDETRKeypointPreview", return_value=model), \
                mock.patch("builtins.print"):
            inference.run(Path("raw.pth"), [Path("board01.jpg")], "raw", model_space, model_type="rf-detr",
                          out_dir=out_dir, **run_kwargs)
        return rectify, flags

    def test_run_remaps_raw_predictions_before_snapping_to_holes(self):
        with tempfile.TemporaryDirectory() as tmp:
            rectify, flags = self.run_raw(Path(tmp), component_type="led")
            data = json.loads((Path(tmp) / "led" / "raw" / "vision-json" / "board01.json").read_text())
        (led,) = data["components"]
        self.assertEqual({k: v["hole"] for k, v in led["pins"].items()}, {"anode": "b24", "cathode": "b28"})
        self.assertEqual(flags, [False])  # a raw-space model is not given a rectified image
        rectify.assert_called_once()

    def test_run_skips_images_that_fail_to_rectify(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.run_raw(Path(tmp), rect_ok=False, component_type="led")
            self.assertFalse((Path(tmp) / "led" / "raw" / "vision-json" / "board01.json").exists())

    def test_canonical_model_on_raw_input_rectifies_the_image_and_does_not_remap(self):
        canonical_kp = sv.KeyPoints(xy=np.array([self.CANONICAL], dtype=np.float32), class_id=np.array([0]),
                                    detection_confidence=np.array([0.9], dtype=np.float32))
        with tempfile.TemporaryDirectory() as tmp:
            rectify, flags = self.run_raw(Path(tmp), model_space="canonical", keypoints=canonical_kp, component_type="led")
            data = json.loads((Path(tmp) / "led" / "raw" / "vision-json" / "board01.json").read_text())
        self.assertEqual(flags, [True])  # load_images does the rectification
        rectify.assert_not_called()
        self.assertEqual({k: v["hole"] for k, v in data["components"][0]["pins"].items()}, {"anode": "b24", "cathode": "b28"})


# ---------------------------------------------------------------------------------------------------------------------
# Jumper wires. As above, predictions are simulated and the YOLO / RF-DETR model objects are MOCKED. The few tests that
# call real library code (the config classes in DeviceApiTests, the checker, Netlist) say so.
# ---------------------------------------------------------------------------------------------------------------------

def wire_keypoints(pairs, conf=0.9):
    return make_keypoints([([xy(a), xy(b)], conf) for a, b in pairs])


def convert_wires(pairs, conf=0.9):
    return convert(wire_keypoints(pairs, conf), "wire")


class WireConversionTests(unittest.TestCase):
    def test_endpoints_map_to_expected_holes(self):
        # a wire across the centre channel, and one between a rail and a board column
        for a, b in (("f10", "a10"), ("i27", "p2-:21"), ("p1+:9", "e3")):
            with self.subTest(wire=(a, b)):
                (wire,) = convert_wires([(a, b)])
                self.assertEqual([wire.pins["1"].hole, wire.pins["2"].hole], [a, b])

    def test_slightly_offset_endpoints_snap_to_the_nearest_hole(self):
        pitch = abs(HOLES["b24"][0] - HOLES["b25"][0])
        off = 0.3 * pitch  # well under half a pitch, so the nearest hole is unambiguous
        kp = make_keypoints([([xy("b24", off, -off), xy("i40", -off, off)], 0.9)])
        (wire,) = convert(kp, "wire")
        self.assertEqual([wire.pins["1"].hole, wire.pins["2"].hole], ["b24", "i40"])

    def test_power_rail_endpoints(self):
        (to_rail,) = convert_wires([("i27", "p2-:21")])
        (rail_to_rail,) = convert_wires([("p1+:5", "p2+:30")])
        self.assertEqual(to_rail.id, "wire-i27-p2-:21")
        self.assertEqual(rail_to_rail.id, "wire-p1+:5-p2+:30")
        for wire in (to_rail, rail_to_rail):
            restored = Netlist.from_json(Netlist(components=[wire]).to_json())[wire.id]
            self.assertEqual({k: p.hole for k, p in restored.pins.items()}, {k: p.hole for k, p in wire.pins.items()})
        self.assertEqual(node_of("p2-:21"), node_of("p2-:40"))  # a rail is one run, so any hole on it is the same node

    def test_pin_names_and_attributes_follow_the_dependency_wire_schema(self):
        self.assertEqual(COMPONENT_TYPES["wire"], (("1", "2"), False))  # real Breadboard-Classifier schema
        (wire,) = convert_wires([("f10", "a10")])
        self.assertEqual(wire.type, "wire")
        self.assertEqual(wire.id, "wire-a10-f10")
        self.assertEqual(list(wire.pins), ["1", "2"])
        self.assertEqual(wire.attrs, {})
        self.assertFalse(wire.polarised)
        self.assertEqual(wire.origin, "student")
        self.assertAlmostEqual(wire.pins["1"].confidence, 0.9, places=5)

    def test_a_wire_cannot_carry_a_direction(self):
        # the dependency only allows a direction on an LED, so the wire config must never add one
        (wire,) = convert_wires([("f10", "a10")])
        self.assertNotIn("direction", wire.attrs)
        with self.assertRaisesRegex(NetlistError, "only an LED may have a direction"):
            Component(id="W", type="wire", pins={"1": Pin("a10"), "2": Pin("f10")}, attrs={"direction": "unknown"})

    def test_json_round_trip_with_real_netlist(self):
        components = convert_wires([("f10", "a10")], conf=0.75)
        text = Netlist(components=components, name="board wires").to_json()
        self.assertEqual(json.loads(text)["components"], [{
            "id": "wire-a10-f10",
            "type": "wire",
            "pins": {"1": {"hole": "f10", "confidence": 0.75}, "2": {"hole": "a10", "confidence": 0.75}},
        }])
        restored = Netlist.from_json(text)
        self.assertEqual(restored.to_json(), text)
        wire = restored["wire-a10-f10"]
        self.assertEqual(wire.type, "wire")
        self.assertEqual(wire.attrs, {})
        self.assertEqual({k: p.hole for k, p in wire.pins.items()}, {"1": "f10", "2": "a10"})

    def test_reversed_endpoint_order_is_the_same_wire(self):
        (forward,) = convert_wires([("f10", "a10")])
        (backward,) = convert_wires([("a10", "f10")])
        # the id and hole set do not depend on order, only which end is called "1"
        self.assertEqual(forward.id, backward.id)
        self.assertEqual({p.hole for p in forward.pins.values()}, {p.hole for p in backward.pins.values()})
        self.assertEqual(forward.pins["1"].hole, backward.pins["2"].hole)
        self.assertEqual(forward.attrs, backward.attrs)

    def test_duplicate_detections_are_deduplicated(self):
        kp = make_keypoints([
            ([xy("f10"), xy("a10")], 0.60),
            ([xy("a10", 1, 1), xy("f10", -1, 1)], 0.95),  # same holes, reversed and slightly offset
            ([xy("a30"), xy("f30")], 0.80),
        ])
        wires = convert(kp, "wire")
        self.assertEqual(sorted(w.id for w in wires), ["wire-a10-f10", "wire-a30-f30"])
        kept = next(w for w in wires if w.id == "wire-a10-f10")
        self.assertAlmostEqual(kept.pins["1"].confidence, 0.95, places=5)

    def test_wires_between_the_same_columns_in_different_halves_are_different_wires(self):
        wires = convert_wires([("a10", "f10"), ("a10", "j10")])
        self.assertEqual(len(wires), 2)  # f10 and j10 are the same strip but different holes

    def test_prediction_validation_applies_to_wires(self):
        with self.assertRaisesRegex(ValueError, "class_id 1, but class_names only defines"):
            convert(make_keypoints([([xy("f10"), xy("a10")], 0.9)], class_id=1), "wire")
        with self.assertRaisesRegex(ValueError, "has 3 keypoints, but the pin mask"):
            convert(make_keypoints([([xy("f10"), xy("a10"), xy("a12")], 0.9)]), "wire")
        self.assertEqual(convert(sv.KeyPoints.empty(), "wire"), [])


class WireConfigTests(unittest.TestCase):
    def test_wire_config(self):
        cfg = COMPONENT_CONFIGS["wire"]
        self.assertEqual(cfg.class_names, ["wire"])  # class id 0
        np.testing.assert_array_equal(cfg.pin_keypoint_masks, [[True, True]])  # two electrical endpoints
        self.assertIsNone(cfg.pin_names)  # the default "1", "2"
        self.assertIsNone(cfg.component_attrs)
        self.assertIsNone(cfg.default_model)  # a checkpoint must be given explicitly
        self.assertEqual(cfg.output_subdir, "wire")
        self.assertEqual(cfg.netlist_label, "wires")
        self.assertIsNone(cfg.default_rfdetr_device)

    def test_existing_configs_are_unchanged(self):
        resistor, led = COMPONENT_CONFIGS["resistor"], COMPONENT_CONFIGS["led"]
        self.assertEqual((resistor.class_names, resistor.default_model, resistor.output_subdir, resistor.netlist_label),
                         (["resistor"], DEFAULT_RESISTOR_MODEL, "", "resistors"))
        self.assertEqual((led.class_names, led.pin_names, led.component_attrs, led.default_model, led.output_subdir, led.netlist_label),
                         (["led"], [["anode", "cathode"]], [{"direction": "unknown"}], None, "led", "leds"))

    def test_cli_accepts_wire_for_either_framework(self):
        parser = build_parser()
        for model_type in ("yolo", "rf-detr"):
            args = parser.parse_args(["img.jpg", "--model-type", model_type, "--component-type", "wire"])
            self.assertEqual((args.model_type, args.component_type), (model_type, "wire"))

    def test_wire_requires_an_explicit_checkpoint(self):
        with self.assertRaises(SystemExit):
            inference.resolve_model_path("wire", None)
        self.assertEqual(inference.resolve_model_path("wire", Path("w.pt")), Path("w.pt"))

        run, exit_ = CheckpointRequirementTests.call_main("--component-type", "wire")
        self.assertIsNotNone(exit_)
        self.assertIn("--model", str(exit_.code))
        run.assert_not_called()

        run, exit_ = CheckpointRequirementTests.call_main("--component-type", "wire", "--model", "somewhere/wires.pt")
        self.assertIsNone(exit_)
        self.assertEqual(run.call_args.args[0], Path("somewhere/wires.pt"))
        self.assertEqual(run.call_args.kwargs["component_type"], "wire")

    def test_run_without_a_checkpoint_is_rejected_before_loading_anything(self):
        for model_type in ("yolo", "rf-detr"):
            with self.subTest(model_type=model_type), tempfile.TemporaryDirectory() as tmp, \
                    mock.patch.object(inference, "YOLO") as yolo, \
                    mock.patch.object(inference, "RFDETRKeypointPreview") as rfdetr:
                with self.assertRaises(SystemExit):
                    inference.run(None, [], "canonical", "canonical", model_type=model_type,
                                  out_dir=Path(tmp), component_type="wire")
                yolo.assert_not_called()
                rfdetr.assert_not_called()
                self.assertEqual(list(Path(tmp).iterdir()), [])


def simulate_run(out_dir, model_type, prediction, model_name="fake", component_type="resistor", device=None, **predict_kwargs):
    """inference.run() with MOCKED YOLO / RF-DETR classes whose predict() returns the given prediction.

    For "yolo" the prediction must be a list of ultralytics Results, which the real predict_yolo converts. For "rf-detr"
    it is the sv.KeyPoints that model.predict() would return. Returns the mocks so tests can see how they were called.
    """
    model = mock.MagicMock()
    model.predict.return_value = prediction
    rfdetr_cls = mock.MagicMock(return_value=model)
    yolo_cls = mock.MagicMock(return_value=model)
    image = np.full((340, 1024, 3), 255, dtype=np.uint8)
    suffix = ".pth" if model_type == "rf-detr" else ".pt"
    with mock.patch.object(inference, "load_images", lambda paths, rectify: iter([(image, Path("board01.jpg"))])), \
            mock.patch.object(inference, "RFDETRKeypointPreview", rfdetr_cls), \
            mock.patch.object(inference, "YOLO", yolo_cls), \
            mock.patch("builtins.print"):
        inference.run(Path(f"{model_name}{suffix}"), [Path("board01.jpg")], "canonical", "canonical",
                      model_type=model_type, out_dir=out_dir, component_type=component_type, device=device, **predict_kwargs)
    return SimpleNamespace(model=model, rfdetr=rfdetr_cls, yolo=yolo_cls)


def prediction_for(model_type, holes, names=None):
    """What a model would return for one detection between two holes."""
    if model_type == "rf-detr":
        return make_keypoints([([xy(holes[0]), xy(holes[1])], 0.9)])
    return [yolo_results([((100, 50, 200, 90), 0.9, 0, [xy(holes[0]), xy(holes[1])])], names=names or {0: "wire"})]


class WireRunTests(unittest.TestCase):
    def test_run_writes_wire_json_for_both_frameworks(self):
        for model_type in ("yolo", "rf-detr"):
            with self.subTest(model_type=model_type), tempfile.TemporaryDirectory() as tmp:
                simulate_run(Path(tmp), model_type, prediction_for(model_type, ("f10", "a10")), component_type="wire")
                root = Path(tmp) / "wire" / "fake"
                self.assertTrue((root / "annotated" / "board01.png").exists())
                data = json.loads((root / "vision-json" / "board01.json").read_text())
                self.assertEqual(data["name"], "board01 wires")
                (comp,) = data["components"]
                self.assertEqual((comp["type"], comp["id"]), ("wire", "wire-a10-f10"))
                self.assertEqual({k: v["hole"] for k, v in comp["pins"].items()}, {"1": "f10", "2": "a10"})
                self.assertNotIn("attrs", comp)  # no polarity or direction
                Netlist.from_json(data)  # loads with the real downstream implementation

    def test_resistor_led_and_wire_outputs_do_not_overwrite_each_other(self):
        holes = {"resistor": ("e16", "i16"), "led": ("b24", "b28"), "wire": ("f10", "a10")}
        expected = {"resistor": Path("shared"), "led": Path("led") / "shared", "wire": Path("wire") / "shared"}
        for order in (("resistor", "led", "wire"), ("wire", "led", "resistor"), ("led", "wire", "resistor")):
            with self.subTest(order=order), tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp)
                for component_type in order:  # the same checkpoint filename and image name every time
                    simulate_run(out, "rf-detr", prediction_for("rf-detr", holes[component_type]),
                                 model_name="shared", component_type=component_type)
                self.assertEqual(len({str(p) for p in expected.values()}), 3)
                for component_type, subdir in expected.items():
                    data = json.loads((out / subdir / "vision-json" / "board01.json").read_text())
                    self.assertEqual([c["type"] for c in data["components"]], [component_type])
                    self.assertTrue((out / subdir / "annotated" / "board01.png").exists())


class PhysicalHoleMappingTests(unittest.TestCase):
    """Locks down the current physical hole labels (physical_holes.py) so a wire change cannot alter them unnoticed.

    These describe the convention as it is today: base-grid labels are rotated by 180 degrees relative to
    Breadboard-Classifier's own template (row letter reversed, column -> 64 - column) and rail labels are not.
    They do not say the convention is right, only that it has not changed.
    """

    MIRROR = dict(zip("abcdefghij", "jihgfedcba"))

    @classmethod
    def expected_label(cls, name):
        if name[0] in cls.MIRROR and name[1:].isdigit():
            return f"{cls.MIRROR[name[0]]}{64 - int(name[1:])}"
        return name

    def test_the_converter_uses_the_physical_labels(self):
        self.assertIs(helpers.template_holes, physical_holes)
        self.assertEqual(helpers.template_holes(), physical_holes())
        self.assertNotEqual(physical_holes(), dependency_template_holes())

    def test_label_rule_is_unchanged_and_no_coordinate_moves(self):
        original, physical = dependency_template_holes(), physical_holes()
        self.assertEqual((len(original), len(physical)), (830, 830))
        self.assertEqual(set(original), set(physical))
        for name, position in original.items():
            self.assertEqual(physical[self.expected_label(name)], position, name)

    def test_known_labels(self):
        original, physical = dependency_template_holes(), physical_holes()
        self.assertEqual(physical["f52"], original["e12"])  # physical_holes.py's own checks
        self.assertEqual(physical["e52"], original["f12"])
        self.assertEqual(physical["j63"], original["a1"])
        self.assertEqual(physical["a1"], original["j63"])
        for rail in ("p1+:9", "p1-:50", "p2+:1", "p2-:21"):  # rails are not relabelled
            self.assertEqual(physical[rail], original[rail], rail)

    def test_every_hole_snaps_to_its_own_label(self):
        for name, position in physical_holes().items():
            self.assertEqual(hole_at(position), name)

    def test_strips_are_unchanged_so_circuit_topology_is_the_same_in_either_frame(self):
        def strips(holes):
            groups = {}
            for name, position in holes.items():
                groups.setdefault(node_of(name), set()).add(position)
            return {frozenset(group) for group in groups.values()}
        self.assertEqual(strips(dependency_template_holes()), strips(physical_holes()))

    def test_the_checker_gives_the_same_verdicts_for_the_same_pixels_in_either_frame(self):
        by_position = {position: name for name, position in dependency_template_holes().items()}

        def in_original_frame(netlist):
            return Netlist(components=[
                Component(id=c.id, type=c.type, attrs=dict(c.attrs), origin=c.origin,
                          pins={k: Pin(by_position[physical_holes()[p.hole]]) for k, p in c.pins.items()})
                for c in netlist])

        for label, circuit in (("good", blink_circuit()),
                               ("ground wire one column off", blink_circuit(ground_wire=("a31", "f30"))),
                               ("shorted wire", Netlist(components=[mcu(D2="f10", GND="f30"), *convert_wires([("a40", "b40")])]))):
            with self.subTest(circuit=label):
                kinds = lambda net: [f.kind for f in check(net, lab_netlist())]
                self.assertEqual(kinds(circuit), kinds(in_original_frame(circuit)))
                self.assertEqual(equivalent(circuit, lab_netlist()), equivalent(in_original_frame(circuit), lab_netlist()))


def lab_netlist():
    """D2 -> resistor -> LED -> GND, written with nets and no places, as a lab is."""
    return Netlist(components=[
        Component(id="MCU", type="mcu", origin="factory", pins={"D2": Pin("net:D2"), "GND": Pin("net:GND")}),
        Component(id="C1", type="resistor", pins={"1": Pin("net:D2"), "2": Pin("net:mid")}),
        Component(id="C2", type="led", pins={"anode": Pin("net:mid"), "cathode": Pin("net:GND")}),
    ])


def blink_circuit(*, power_wire=("f10", "a10"), ground_wire=("a30", "f30"), with_resistor=True):
    """MCU D2 (f10) -> wire -> resistor -> LED -> wire -> MCU GND (f30), every part converted from simulated predictions."""
    wires = convert_wires([w for w in (power_wire, ground_wire) if w])
    resistor = convert(make_keypoints([([xy("a10"), xy("a20")], 0.9)]), "resistor") if with_resistor else []
    led_from = "a20" if with_resistor else "a10"
    led = convert(make_keypoints([([xy(led_from), xy("a30")], 0.9)]), "led")
    return Netlist(components=[mcu(D2="f10", GND="f30"), *wires, *resistor, *led])


class WireCheckerTests(unittest.TestCase):
    """Wires from the converter run through the real Breadboard-Classifier checker. Only rules the wire can trigger."""

    def test_a_correct_circuit_with_wires_matches_the_lab(self):
        circuit = blink_circuit()
        self.assertTrue(equivalent(circuit, lab_netlist()))
        self.assertEqual(check(circuit), [])
        self.assertEqual(check(circuit, lab_netlist()), [])

    def test_reversed_wire_endpoints_do_not_change_the_verdict(self):
        circuit = blink_circuit(power_wire=("a10", "f10"), ground_wire=("f30", "a30"))
        self.assertTrue(equivalent(circuit, lab_netlist()))
        self.assertEqual(check(circuit, lab_netlist()), [])

    def test_a_wire_with_both_ends_in_one_strip_is_a_shorted_component(self):
        (wire,) = convert_wires([("a40", "b40")])
        (finding,) = check(Netlist(components=[mcu(D2="f10", GND="f30"), wire]))
        self.assertEqual(finding.kind, "shorted_component")
        self.assertEqual(finding.components, (wire.id,))
        self.assertEqual(set(finding.holes), {"a40", "b40"})
        self.assertIn("same strip", finding.message)

    def test_a_wire_with_both_ends_on_one_rail_is_a_shorted_component(self):
        (wire,) = convert_wires([("p1+:5", "p1+:30")])
        (finding,) = check(Netlist(components=[mcu(D2="f10", GND="f30"), wire]))
        self.assertEqual((finding.kind, finding.components), ("shorted_component", (wire.id,)))
        self.assertIn("same rail", finding.message)

    def test_a_wire_across_the_centre_channel_is_not_shorted(self):
        # the same column in the two halves is two strips, so this wire joins them
        (wire,) = convert_wires([("a40", "f40")])
        self.assertEqual(check(Netlist(components=[mcu(D2="f10", GND="f30"), wire])), [])

    def test_a_wire_between_power_and_ground_is_a_short_circuit(self):
        (wire,) = convert_wires([("f12", "f30")])
        supply = Component(id="MCU", type="mcu", origin="factory", pins={"5V": Pin("f12"), "GND": Pin("f30")})
        kinds = [f.kind for f in check(Netlist(components=[supply, wire]))]
        self.assertIn("short_circuit", kinds)

    def test_a_wire_one_column_off_is_reported_against_the_lab(self):
        circuit = blink_circuit(ground_wire=("a31", "f30"))
        self.assertFalse(equivalent(circuit, lab_netlist()))
        self.assertEqual([f.kind for f in check(circuit, lab_netlist())], ["wrong_connection"])

    def test_a_missing_wire_is_not_a_match(self):
        circuit = blink_circuit(ground_wire=None)
        self.assertFalse(equivalent(circuit, lab_netlist()))
        self.assertNotEqual(check(circuit, lab_netlist()), [])

    def test_the_other_sanity_rules_still_see_through_wires(self):
        # D2 -> wire -> LED, no resistor: the wires make this a powered LED with nothing limiting its current
        self.assertEqual([f.kind for f in check(blink_circuit(with_resistor=False))], ["led_without_resistor"])


class DeviceTests(unittest.TestCase):
    """--device / device=. YOLO and RF-DETR take it in different places, so each is checked on its own."""

    CASES = ("resistor", "led", "wire")
    HOLES = {"resistor": ("e16", "i16"), "led": ("b24", "b28"), "wire": ("f10", "a10")}

    def run_case(self, model_type, component_type, **kwargs):
        with tempfile.TemporaryDirectory() as tmp:
            return simulate_run(Path(tmp), model_type, prediction_for(model_type, self.HOLES[component_type], names={0: component_type}),
                                component_type=component_type, **kwargs)

    def test_cpu_can_be_requested_for_every_component_type_on_rf_detr(self):
        for component_type in self.CASES:
            with self.subTest(component_type=component_type):
                mocks = self.run_case("rf-detr", component_type, device="cpu")
                mocks.rfdetr.assert_called_once_with(pretrain_weights=Path("fake.pth"), device="cpu")
                self.assertNotIn("device", mocks.model.predict.call_args.kwargs)  # RF-DETR's predict takes no device

    def test_cpu_can_be_requested_for_every_component_type_on_yolo(self):
        for component_type in self.CASES:
            with self.subTest(component_type=component_type):
                mocks = self.run_case("yolo", component_type, device="cpu")
                mocks.yolo.assert_called_once_with(Path("fake.pt"))  # YOLO's constructor takes no device
                self.assertEqual(mocks.model.predict.call_args.kwargs, {"device": "cpu"})

    def test_default_behaviour_is_unchanged(self):
        # RF-DETR: only the LED is pinned to the CPU (Mac compatibility), the others are left to RF-DETR
        for component_type, expected in (("resistor", {}), ("led", {"device": "cpu"}), ("wire", {})):
            with self.subTest(model="rf-detr", component_type=component_type):
                mocks = self.run_case("rf-detr", component_type)
                mocks.rfdetr.assert_called_once_with(pretrain_weights=Path("fake.pth"), **expected)
        # YOLO: no device is passed unless one is asked for, for any component type including the LED
        for component_type in self.CASES:
            with self.subTest(model="yolo", component_type=component_type):
                mocks = self.run_case("yolo", component_type)
                mocks.yolo.assert_called_once_with(Path("fake.pt"))
                self.assertEqual(mocks.model.predict.call_args.kwargs, {})

    def test_an_explicit_device_overrides_the_led_cpu_default(self):
        mocks = self.run_case("rf-detr", "led", device="cuda:0")
        mocks.rfdetr.assert_called_once_with(pretrain_weights=Path("fake.pth"), device="cuda:0")

    def test_device_is_combined_with_the_confidence_arguments(self):
        yolo = self.run_case("yolo", "wire", device="cpu", conf=0.3)
        self.assertEqual(yolo.model.predict.call_args.kwargs, {"conf": 0.3, "device": "cpu"})
        rfdetr = self.run_case("rf-detr", "wire", device="cpu", threshold=0.3)
        self.assertEqual(rfdetr.model.predict.call_args.kwargs, {"threshold": 0.3})

    def test_per_component_default_devices(self):
        self.assertEqual({k: v.default_rfdetr_device for k, v in COMPONENT_CONFIGS.items()},
                         {"resistor": None, "led": "cpu", "wire": None})

    def test_the_cli_passes_the_device_through(self):
        for component_type, model in (("resistor", None), ("led", "l.pt"), ("wire", "w.pth")):
            with self.subTest(component_type=component_type):
                argv = ["--component-type", component_type] + (["--model", model] if model else [])
                run, exit_ = CheckpointRequirementTests.call_main(*argv)
                self.assertIsNone(run.call_args.kwargs["device"])
                run, exit_ = CheckpointRequirementTests.call_main(*argv, "--device", "cpu")
                self.assertEqual(run.call_args.kwargs["device"], "cpu")


class DeviceApiTests(unittest.TestCase):
    """The device settings above are accepted by the real libraries. These call real RF-DETR / ultralytics code, but
    only their configuration, so no weights are loaded or downloaded."""

    def test_rf_detr_takes_the_device_as_a_model_config_field(self):
        self.assertEqual(RFDETRKeypointPreviewConfig(device="cpu").device, "cpu")

    def test_ultralytics_takes_the_device_as_a_predict_argument(self):
        cfg = get_cfg(overrides={"device": "cpu", "conf": 0.3})
        self.assertEqual((cfg.device, cfg.conf), ("cpu", 0.3))


if __name__ == "__main__":
    unittest.main()
