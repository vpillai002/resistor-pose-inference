"""Detect resistors, LEDs or jumper wires in an image with a YOLO or RF-DETR pose model.

This script processes input images or directories to identify and locate resistors
(or LEDs / jumper wires, with --component-type led / wire) using a specified pose estimation model. It supports both YOLO and RF-DETR
architectures and handles coordinate transformations between raw and canonical spaces.

With --circuit it instead runs several models (see circuit.py and the README) and writes one combined circuit per image.

Example Usage:
    uv run inference.py --model path/to/weights.pth --output ./results img1.jpg img2.jpg
    uv run inference.py --model path/to/led_weights.pt --component-type led img1.jpg
    uv run inference.py --model path/to/wire_weights.pt --component-type wire --device cpu img1.jpg
    uv run inference.py --circuit examples/circuit_manifest.json --lab examples/circuit_lab.json img1.jpg
"""

from helpers import keypoints_to_components, draw_keypoints, resize_width, remap_keypoints, draw_components
from circuit import (
    METRO_PROFILE, AutomaticMcuSpec, CircuitError, CircuitManifest, CircuitReport, McuSpec, build_mcu, find_conflicts,
    load_lab, load_manifest, merge_components, validate_circuit,
)
from metro_integration import (
    PROCESSING_ERRORS, McuObservation, adapt_observation, capture_reasons, diagnostic_json, draw_mcu,
    lab_view, load_capture,
)
from metro_mini.phase6.hole_mapping import HoleMapper

from breadboard.rectify import rectify, load_photo
from breadboard.netlist import Netlist

from typing import Literal

from dataclasses import asdict, dataclass
from collections import Counter

import json

from rfdetr import RFDETRKeypointPreview
from ultralytics import YOLO

from pathlib import Path

import numpy as np

import argparse
from PIL import Image

import supervision as sv

CLASS_NAMES = ["resistor"]
PIN_KEYPOINT_MASKS = np.array([[1, 1]], dtype=bool)
DEFAULT_RESISTOR_MODEL = Path("checkpoints/rf-detr-704-square-norm-synth10kv0-rp170.pth")

@dataclass(frozen=True)
class ComponentConfig:
    """How a standalone single-class model's class 0 maps to a Breadboard-Classifier component."""
    class_names: list[str]
    pin_keypoint_masks: np.ndarray
    # None keeps the default numbered pins ("1", "2") and no attrs
    pin_names: list[list[str]] | None = None
    component_attrs: list[dict] | None = None
    # name of the netlist is "<image stem> <netlist_label>"
    netlist_label: str = "resistors"
    # checkpoint used when none is given. None means the checkpoint must always be supplied explicitly
    default_model: Path | None = None
    # outputs go to <out_dir>/<output_subdir>/<checkpoint stem>; empty keeps the original <out_dir>/<checkpoint stem>
    output_subdir: str = ""
    # device RF-DETR is built on when --device is not given. None leaves RF-DETR to pick one itself.
    # YOLO ignores this: it only gets a device from an explicit --device
    default_rfdetr_device: str | None = None

COMPONENT_CONFIGS = {
    "resistor": ComponentConfig(CLASS_NAMES, PIN_KEYPOINT_MASKS, default_model=DEFAULT_RESISTOR_MODEL),
    # polarity is not established by the two endpoint keypoints, so the direction is left open.
    # There is deliberately no default checkpoint: the resistor checkpoint would be misread as LEDs
    "led": ComponentConfig(
        ["led"],
        np.array([[1, 1]], dtype=bool),
        pin_names=[["anode", "cathode"]],
        component_attrs=[{"direction": "unknown"}],
        netlist_label="leds",
        output_subdir="led",
        default_rfdetr_device="cpu",  # RF-DETR's automatic device choice failed on Mac CPUs for LED inference
    ),
    # A jumper wire is unpolarised and its two ends are interchangeable, so it keeps the default numbered pins
    # ("1", "2") that Breadboard-Classifier's wire type expects, and takes no direction attribute.
    # No default checkpoint, for the same reason as LEDs
    "wire": ComponentConfig(
        ["wire"],
        np.array([[1, 1]], dtype=bool),
        netlist_label="wires",
        output_subdir="wire",
    ),
}

def resolve_model_path(component_type: str, model_path: Path | None) -> Path:
    """The checkpoint to load: the explicit one, else the component type's default. Exits if there is neither.

    This only checks that a checkpoint was chosen on purpose. Nothing here can tell what a checkpoint was trained on.
    """
    if model_path is not None:
        return model_path
    default = COMPONENT_CONFIGS[component_type].default_model
    if default is None:
        raise SystemExit(f"Component type '{component_type}' has no default checkpoint. Pass the model checkpoint explicitly (--model)")
    return default

def is_image(path):
    try:
        with Image.open(path) as im:
            # no idea what this actually does, all the source code seems to do nothing
            # its probably already verified if it passes open()
            im.verify() 
            return True
    except:
        pass
    return False

def get_image_files(paths, *, include_unreadable=False):
    results = []
    known_extensions = Image.registered_extensions() if include_unreadable else ()
    for p in map(Path, paths):
        if p.is_dir():
            results.extend(f for f in sorted(p.iterdir()) if f.is_file() and (
                f.suffix.lower() in known_extensions or is_image(f)
            ))
        else:
            results.append(p)
    return results
    
def load_images(image_paths: list[Path], should_rectify: bool):
    for path in image_paths:
        image = load_photo(path)
        if should_rectify:
            norm = rectify(image)
            if norm is None or not norm.ok:
                print(f"Failed to rectify image {path.stem}, continuing...")
            else:
                yield norm.canonical, path
        else:
            yield image, path

def predict_yolo(model: YOLO, image: np.ndarray, **kwargs):
    # yolo assumes numpy images are BGR
    results = model.predict(image[..., ::-1], **kwargs)

    kp = sv.KeyPoints.from_ultralytics(results[0])
    det = sv.Detections.from_ultralytics(results[0])

    kp.data["xyxy"] = det.xyxy

    return kp

def infer_model_type(model_path: Path) -> Literal["rf-detr", "yolo"] | None:
    if model_path.suffix == ".pth":
        return "rf-detr"
    elif model_path.suffix == ".pt":
        return "yolo"
    else:
        return None

def confidence_kwargs(model_type: str, conf: float | None) -> dict:
    """The predict argument that sets the confidence threshold: YOLO calls it conf, RF-DETR threshold."""
    if conf is None:
        return {}
    match model_type:
        case "yolo":
            return {"conf": conf}
        case "rf-detr":
            return {"threshold": conf}
    return {}

def load_model(model_type: str, model_path: Path, config: "ComponentConfig", device: str | None = None, kwargs: dict | None = None):
    """Build a model once. Returns (model, predict_kwargs) where predict_kwargs are the arguments for every predict call.

    RF-DETR takes its device when it is constructed, YOLO takes it as a ``predict`` argument, so it is applied to each
    in its own way. Without ``device``, RF-DETR uses the component type's ``default_rfdetr_device`` and YOLO is left alone.
    """
    # kwargs are the predict arguments (conf / threshold). YOLO's device is one of them, RF-DETR's is not
    predict_kwargs = dict(kwargs or {})

    match model_type:
        case "rf-detr":
            rfdetr_device = device if device is not None else config.default_rfdetr_device
            model = RFDETRKeypointPreview(pretrain_weights=model_path, **({"device": rfdetr_device} if rfdetr_device is not None else {}))
        case "yolo":
            model = YOLO(model_path)
            if device is not None:
                predict_kwargs["device"] = device
        case _:
            raise SystemExit(f"Unknown model type '{model_type}'. Pass yolo or rf-detr explicitly to --model-type")
    return model, predict_kwargs

def predict_keypoints(model, model_type: str, image: np.ndarray, predict_kwargs: dict) -> sv.KeyPoints:
    match model_type:
        case "rf-detr":
            return model.predict(image, **predict_kwargs)
        case "yolo":
            return predict_yolo(model, image, **predict_kwargs)
        case _:
            raise ValueError("model_type must be one of 'rf-detr', 'yolo'")

def convert_keypoints(config: "ComponentConfig", keypoints: sv.KeyPoints):
    """Canonical space keypoints of a standalone model -> Breadboard-Classifier components, as its config says."""
    return keypoints_to_components(
        config.class_names,
        keypoints,
        pin_keypoint_masks=config.pin_keypoint_masks,
        pin_names=config.pin_names,
        component_attrs=config.component_attrs,
    )

def run(model_path: Path | None, image_paths: list[Path], input_space: Literal["canonical", "raw"], model_space: Literal["canonical", "raw"], model_type: Literal["rf-detr", "yolo"], out_dir: Path = Path("./results"), component_type: str = "resistor", device: str | None = None, **kwargs):
    """Run one standalone model over the images. ``device`` (e.g. "cpu") overrides the framework's own device choice.

    See ``load_model`` for how the device is applied to each framework. To run several models on the same images and
    get one circuit, see ``run_circuit``.
    """

    config = COMPONENT_CONFIGS.get(component_type)
    if config is None:
        raise SystemExit(f"Unknown component type '{component_type}'. Expected one of {sorted(COMPONENT_CONFIGS)}")

    model_path = resolve_model_path(component_type, model_path)

    if model_space == "raw" and input_space == "canonical":
        print(f"Warning: unable to map 'canonical' input images to the requested 'raw' space for inference")

    model, predict_kwargs = load_model(model_type, model_path, config, device, kwargs)

    json_dir = out_dir / config.output_subdir / model_path.stem / "vision-json"
    img_dir = out_dir / config.output_subdir / model_path.stem / "annotated"

    json_dir.mkdir(parents=True, exist_ok=True)
    img_dir.mkdir(parents=True, exist_ok=True)

    should_rectify = input_space != "canonical" and model_space == "canonical"

    for image, path in load_images(image_paths, should_rectify):
        keypoints = predict_keypoints(model, model_type, image, predict_kwargs)
        
        if model_space != "canonical" and input_space != "canonical":
            rect = rectify(image)
            if rect is None or not rect.ok:
                print(f"Warning: image {path.stem} failed to rectify. Continuing...")
                continue
            canonical_keypoints = remap_keypoints(keypoints, rect.photo_to_canonical)
            canonical_image = rect.canonical
        else:
            canonical_keypoints = keypoints
            canonical_image = image

        components = convert_keypoints(config, canonical_keypoints)

        h, w = canonical_image.shape[:2]

        annotated = draw_keypoints(image, keypoints)
        
        
        components_img = draw_components(components, res=np.array([w, h]))

        components_img_resized = resize_width(components_img, image.shape[1])

        vision_json_str = Netlist(
            components=components,
            name=f"{path.stem} {config.netlist_label}"
        ).to_json()

        out_json_file = json_dir / f"{path.stem}.json"
        out_json_file.write_text(vision_json_str)

        combined = np.vstack([image, annotated, components_img_resized])

        Image.fromarray(combined).save(img_dir / f"{path.stem}.png")

        print(f"Found {len(components)} components in {path}:")

        for c in components:
            print("-", c.type, [p.hole for p in c.pins.values()])

@dataclass
class CircuitResult:
    image: Path
    netlist: Netlist
    report: CircuitReport
    json_path: Path
    report_path: Path
    annotated_path: Path

def run_circuit(manifest: CircuitManifest, image_paths: list[Path], input_space: Literal["canonical", "raw"] = "raw", out_dir: Path = Path("./results"), lab: Netlist | None = None, lab_name: str | None = None) -> list[CircuitResult]:
    """Run every model in the manifest on each image and combine everything into one circuit per image.

    Each model is loaded once, and a raw image is rectified once however many models use it. Models that expect raw
    images get the raw photo and have their keypoints remapped to canonical space; models that expect canonical images
    get the rectified one. Every model's output is converted with its own component config, so each standalone model can
    use class id 0 without clashing with the others. The components and the per-image or manual MCU are merged
    into one ``Netlist``.

    Written to ``<out_dir>/circuit/<manifest name>/``: ``vision-json/<image>.json`` (the netlist, in the plain
    Breadboard-Classifier schema), ``annotated/<image>.png`` and ``report/<image>.json`` (conflicts and checker findings,
    kept out of the netlist). Conflicting detections are reported, never removed.

    Skipped images get reports and batch entries. Returns one result per circuit written.
    """
    unknown = sorted({s.component_type for s in manifest.models} - set(COMPONENT_CONFIGS))
    if unknown:
        raise CircuitError(f"unknown component type(s) {unknown}; expected from {sorted(COMPONENT_CONFIGS)}")
    automatic = manifest.mcu if isinstance(manifest.mcu, AutomaticMcuSpec) else None
    manual = manifest.mcu if isinstance(manifest.mcu, McuSpec) else None
    raw_models = [s.component_type for s in manifest.models if s.model_space == "raw"]
    if input_space == "canonical" and raw_models and not automatic:
        raise CircuitError(f"the {', '.join(raw_models)} model(s) expect raw images, but the input images are canonical, "
                           f"and canonical images cannot be mapped back to raw space")

    loaded = []
    for spec in (() if automatic and input_space != "raw" else manifest.models):
        config = COMPONENT_CONFIGS[spec.component_type]
        model, predict_kwargs = load_model(spec.framework, spec.checkpoint, config, spec.device, confidence_kwargs(spec.framework, spec.confidence))
        loaded.append((spec, config, model, predict_kwargs))

    root = out_dir / "circuit" / manifest.name
    json_dir, img_dir, report_dir = root / "vision-json", root / "annotated", root / "report"
    for directory in (json_dir, img_dir, report_dir):
        directory.mkdir(parents=True, exist_ok=True)

    results, batch = [], []
    mapper, mapper_error = None, None
    stems = Counter(path.stem for path in image_paths)
    reserved = set(stems)

    for index, path in enumerate(image_paths, 1):
        stem = path.stem
        if stems[stem] > 1:
            stem = f"{stem}-{index}"
            while stem in reserved:
                stem += "-"
            reserved.add(stem)
        report_path = report_dir / f"{stem}.json"
        json_path = json_dir / f"{stem}.json"
        annotated_path = img_dir / f"{stem}.png"
        entry = {"image": str(path), "report": str(report_path)}
        batch.append(entry)
        if automatic:
            observation = McuObservation("automatic", "rejected", automatic.calibration_profile,
                                         automatic.ground_contact)
        else:
            observation = McuObservation("manual", "configured") if manual else McuObservation("none", "absent")

        failure = None
        try:
            if automatic and input_space != "raw":
                raise ValueError("automatic MCU localization requires original raw photographs")
            if automatic:
                if automatic.calibration_profile != METRO_PROFILE:
                    raise ValueError(f"unsupported MCU calibration profile: {automatic.calibration_profile}")
                image, observation.capture = load_capture(path)
                reasons = capture_reasons(image, observation.capture)
                if reasons:
                    raise ValueError("; ".join(reasons))
            else:
                image = load_photo(path)
            rect = rectify(image) if input_space == "raw" else None
            if input_space == "raw" and (rect is None or not rect.ok):
                if rect is not None:
                    observation.geometry["rectification"] = {
                        key: getattr(rect, key, None) for key in ("confidence", "oriented", "column_margin")
                    }
                raise ValueError("breadboard rectification failed or numbering direction is uncertain")
        except PROCESSING_ERRORS as exc:
            failure = str(exc)

        if failure is not None:
            # A rerun with a rejected input must not leave an old circuit for that input.
            json_path.unlink(missing_ok=True)
            annotated_path.unlink(missing_ok=True)
            observation.status = "skipped" if not automatic else "rejected"
            observation.reasons.append(failure)
            report = CircuitReport(str(path), {}, False, lab_name, False, False, problems=[failure])
            report_path.write_text(json.dumps({**report.to_json(), "mcu": diagnostic_json(asdict(observation))}, indent=2))
            entry.update(status="skipped", ok=False, mcu_status=observation.status)
            print(f"Skipped {path}: {failure}")
            continue

        canonical_image = rect.canonical if rect is not None else image
        mcu = build_mcu(manual) if manual is not None else None
        if manual is not None:
            observation.electrical_pins = manual.pins.copy()
        if automatic:
            if mapper is None and mapper_error is None:
                try:
                    mapper = HoleMapper()
                except (*PROCESSING_ERRORS, IndexError) as exc:
                    mapper_error = f"could not initialize Metro Mini mapper: {exc}"
            if mapper_error is not None:
                observation.reasons.append(mapper_error)
            else:
                try:
                    mcu = adapt_observation(mapper.map_photo(image, rect.photo_to_canonical), observation)
                except (*PROCESSING_ERRORS, IndexError, TypeError) as exc:
                    observation.reasons.append(f"Metro Mini localization failed: {exc}")
            observation.geometry["rectification"] = {
                key: getattr(rect, key, None) for key in ("confidence", "oriented", "column_margin", "photo_to_canonical")
            }

        groups, canonical_keypoints = [], []
        for spec, config, model, predict_kwargs in loaded:
            if spec.model_space == "raw":
                keypoints = remap_keypoints(predict_keypoints(model, spec.framework, image, predict_kwargs), rect.photo_to_canonical)
            else:
                keypoints = predict_keypoints(model, spec.framework, canonical_image, predict_kwargs)
            canonical_keypoints.append(keypoints)
            groups.append(convert_keypoints(config, keypoints))

        components = merge_components(mcu, groups)
        conflicts = find_conflicts(components)
        netlist = Netlist(components=components, name=f"{path.stem} circuit")

        # What is saved is what is validated: the automatic MCU is reduced to the pins that matter (see lab_view)
        if automatic:
            netlist, blocks, extra_conflicts = lab_view(netlist, lab, observation)
        else:
            blocks, extra_conflicts = [], []
        json_path.write_text(netlist.to_json())

        report = validate_circuit(netlist, lab, conflicts + extra_conflicts, image=str(path), lab_name=lab_name,
                                  netlist_file=str(json_path), validation_blocks=blocks)
        report_path.write_text(json.dumps({**report.to_json(), "mcu": diagnostic_json(asdict(observation))}, indent=2,
                                          allow_nan=False))
        entry.update(status="written", ok=report.ok, mcu_status=observation.status, netlist=str(json_path))

        h, w = canonical_image.shape[:2]
        annotated = canonical_image
        for keypoints in canonical_keypoints:
            annotated = draw_keypoints(annotated, keypoints)
        annotated = draw_mcu(annotated, observation, rect.photo_to_canonical if rect is not None else None)
        # draw_components joins all of a component's pins with one line, which would run through every MCU pin
        components_img = draw_components([c for c in components if c.type != "mcu"], res=np.array([w, h]))
        Image.fromarray(np.vstack([annotated, components_img])).save(annotated_path)

        print(f"Circuit for {path}: {len(components)} components")
        for line in report.lines():
            print(line)

        results.append(CircuitResult(path, netlist, report, json_path, report_path, annotated_path))

    if automatic or len(results) < len(image_paths):
        (root / "batch.json").write_text(json.dumps(batch, indent=2))
    return results

class _RememberExplicit(argparse.Action):
    """Stores the value as usual and notes that it was typed, to tell it from the default (used to reject options that
    mean nothing in --circuit mode)."""
    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, values)
        namespace.explicit = getattr(namespace, "explicit", frozenset()) | {self.dest}

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Detect resistors, LEDs or jumper wires in an image using a pose model", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("inputs", nargs="+", help="image files or directories")
    parser.add_argument("-o", "--output", type=Path, default=Path("results"), help="path to the top level output directory")
    parser.add_argument("--model", type=Path, default=None, help=f"path to the rf-detr or yolo model checkpoint to use. Defaults to {DEFAULT_RESISTOR_MODEL} for resistors, and is required for --component-type led and wire")
    parser.add_argument("--model-space", choices=["canonical", "raw"], default="canonical", action=_RememberExplicit, help="what space is assumed by the model (rectified or not)")
    parser.add_argument("--input-space", choices=["canonical", "raw"], default="raw", help="what space the input images are in (rectified or not)")
    parser.add_argument("--model-type", choices=["yolo", "rf-detr"], help="autodetected from file extension if left empty")
    parser.add_argument("--conf", type=float, help="uses the default confidence from the checkpoint if left empty")
    parser.add_argument("--component-type", choices=sorted(COMPONENT_CONFIGS), default="resistor", action=_RememberExplicit, help="what component the model's class 0 detects (independent of --model-type)")
    parser.add_argument("--device", help="device to run the model on, e.g. cpu, cuda, cuda:0 or mps. Leave empty to let the framework choose (RF-DETR LED models default to cpu)")
    parser.add_argument("--circuit", type=Path, metavar="MANIFEST", help="run every model in this circuit manifest (json) on the images and write one combined circuit per image. The per-model options above (--model, --model-type, --model-space, --conf, --component-type, --device) are set in the manifest instead")
    parser.add_argument("--lab", type=Path, help="with --circuit, a lab json (the intended circuit) to check each circuit against. Exits with status 1 if any circuit does not pass")

    return parser

def main_circuit(args, parser: argparse.ArgumentParser):
    explicit = getattr(args, "explicit", frozenset())
    clashing = [flag for flag, given in (
        ("--model", args.model is not None),
        ("--model-type", args.model_type is not None),
        ("--conf", args.conf is not None),
        ("--device", args.device is not None),
        ("--component-type", "component_type" in explicit),
        ("--model-space", "model_space" in explicit),
    ) if given]
    if clashing:
        parser.error(f"{', '.join(clashing)} cannot be used with --circuit: set them per model in the manifest")

    try:
        manifest = load_manifest(args.circuit, COMPONENT_CONFIGS)
        lab = load_lab(args.lab) if args.lab is not None else None
        if not (isinstance(manifest.mcu, AutomaticMcuSpec) and args.input_space == "canonical"):
            missing = [str(s.checkpoint) for s in manifest.models if not s.checkpoint.exists()]
            if missing:
                raise CircuitError(f"Checkpoint path(s) not found: {', '.join(missing)}")
        images = get_image_files(args.inputs, include_unreadable=True)
        results = run_circuit(manifest, images, args.input_space, args.output, lab, args.lab.name if args.lab else None)
    except CircuitError as e:
        raise SystemExit(str(e))

    if lab is not None:
        if not results:
            raise SystemExit("No circuit was produced (no image could be rectified), so nothing was validated against the lab")
        if len(results) < len(images) or not all(r.report.ok for r in results):
            raise SystemExit(1)
    elif isinstance(manifest.mcu, AutomaticMcuSpec):
        if not results or len(results) < len(images) or not all(r.report.ok for r in results):
            raise SystemExit(1)

def main():
    parser = build_parser()
    args = parser.parse_args()

    if args.circuit is not None:
        return main_circuit(args, parser)
    if args.lab is not None:
        parser.error("--lab only applies together with --circuit")

    model_path = resolve_model_path(args.component_type, args.model)

    image_paths = get_image_files(args.inputs)

    model_type = args.model_type if args.model_type is not None else infer_model_type(model_path)

    if model_type is None:
        raise SystemExit("Unable to determine model type from path. Pass yolo or rf-detr explicitly to --model-type")

    if not model_path.exists():
        raise SystemExit(f"Checkpoint path not found: {model_path}")

    extra_args = confidence_kwargs(model_type, args.conf)

    run(model_path, image_paths, args.input_space, args.model_space, model_type=model_type, out_dir=args.output, component_type=args.component_type, device=args.device, **extra_args)

if __name__ == "__main__":
    main()



        

