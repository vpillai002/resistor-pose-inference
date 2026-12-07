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
from helpers import hole_at, keypoints_to_components, remap_keypoints
from inference import COMPONENT_CONFIGS, DEFAULT_RESISTOR_MODEL, build_parser

from breadboard.graph import equivalent
from breadboard.netlist import Component, Netlist, Pin
from physical_holes import physical_holes as template_holes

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
            parser.parse_args(["img.jpg", "--component-type", "wire"])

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
            inference.run(Path("fake.pt"), [], "canonical", "canonical", model_type="yolo", component_type="wire")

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


if __name__ == "__main__":
    unittest.main()
