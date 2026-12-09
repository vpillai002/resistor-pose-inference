"""Detect resistors, LEDs or jumper wires in an image with a YOLO or RF-DETR pose model.

This script processes input images or directories to identify and locate resistors
(or LEDs / jumper wires, with --component-type led / wire) using a specified pose estimation model. It supports both YOLO and RF-DETR
architectures and handles coordinate transformations between raw and canonical spaces.

Example Usage:
    uv run inference.py --model path/to/weights.pth --output ./results img1.jpg img2.jpg
    uv run inference.py --model path/to/led_weights.pt --component-type led img1.jpg
    uv run inference.py --model path/to/wire_weights.pt --component-type wire --device cpu img1.jpg
"""

from helpers import keypoints_to_components, draw_keypoints, resize_width, remap_keypoints, draw_components

from breadboard.rectify import rectify, load_photo
from breadboard.netlist import Netlist

from typing import Literal

from dataclasses import dataclass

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

def get_image_files(paths):
    results = []
    for p in map(Path, paths):
        if p.is_dir():
            results.extend(f for f in sorted(p.iterdir()) if is_image(f))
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

def run(model_path: Path | None, image_paths: list[Path], input_space: Literal["canonical", "raw"], model_space: Literal["canonical", "raw"], model_type: Literal["rf-detr", "yolo"], out_dir: Path = Path("./results"), component_type: str = "resistor", device: str | None = None, **kwargs):
    """Run one standalone model over the images. ``device`` (e.g. "cpu") overrides the framework's own device choice.

    RF-DETR takes its device when it is constructed, YOLO takes it as a ``predict`` argument, so it is applied to each
    in its own way. Without ``device``, RF-DETR uses the component type's ``default_rfdetr_device`` and YOLO is left alone.
    """

    config = COMPONENT_CONFIGS.get(component_type)
    if config is None:
        raise SystemExit(f"Unknown component type '{component_type}'. Expected one of {sorted(COMPONENT_CONFIGS)}")

    model_path = resolve_model_path(component_type, model_path)
    
    if model_space == "raw" and input_space == "canonical":
        print(f"Warning: unable to map 'canonical' input images to the requested 'raw' space for inference")

    # kwargs are the predict arguments (conf / threshold). YOLO's device is one of them, RF-DETR's is not
    predict_kwargs = dict(kwargs)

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

    json_dir = out_dir / config.output_subdir / model_path.stem / "vision-json"
    img_dir = out_dir / config.output_subdir / model_path.stem / "annotated"

    json_dir.mkdir(parents=True, exist_ok=True)
    img_dir.mkdir(parents=True, exist_ok=True)

    should_rectify = input_space != "canonical" and model_space == "canonical"

    for image, path in load_images(image_paths, should_rectify):
        match model_type:
            case "rf-detr":
                keypoints = model.predict(image, **predict_kwargs)
            case "yolo":
                keypoints = predict_yolo(model, image, **predict_kwargs)
            case _:
                raise ValueError("model_type must be one of 'rf-detr', 'yolo'")
        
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

        components = keypoints_to_components(
            config.class_names,
            canonical_keypoints,
            pin_keypoint_masks=config.pin_keypoint_masks,
            pin_names=config.pin_names,
            component_attrs=config.component_attrs,
        )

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

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Detect resistors, LEDs or jumper wires in an image using a pose model", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("inputs", nargs="+", help="image files or directories")
    parser.add_argument("-o", "--output", type=Path, default=Path("results"), help="path to the top level output directory")
    parser.add_argument("--model", type=Path, default=None, help=f"path to the rf-detr or yolo model checkpoint to use. Defaults to {DEFAULT_RESISTOR_MODEL} for resistors, and is required for --component-type led and wire")
    parser.add_argument("--model-space", choices=["canonical", "raw"], default="canonical", help="what space is assumed by the model (rectified or not)")
    parser.add_argument("--input-space", choices=["canonical", "raw"], default="raw", help="what space the input images are in (rectified or not)")
    parser.add_argument("--model-type", choices=["yolo", "rf-detr"], help="autodetected from file extension if left empty")
    parser.add_argument("--conf", type=float, help="uses the default confidence from the checkpoint if left empty")
    parser.add_argument("--component-type", choices=sorted(COMPONENT_CONFIGS), default="resistor", help="what component the model's class 0 detects (independent of --model-type)")
    parser.add_argument("--device", help="device to run the model on, e.g. cpu, cuda, cuda:0 or mps. Leave empty to let the framework choose (RF-DETR LED models default to cpu)")

    return parser

def main():
    args = build_parser().parse_args()

    model_path = resolve_model_path(args.component_type, args.model)

    image_paths = get_image_files(args.inputs)

    model_type = args.model_type if args.model_type is not None else infer_model_type(model_path)

    if model_type is None:
        raise SystemExit("Unable to determine model type from path. Pass yolo or rf-detr explicitly to --model-type")

    if not model_path.exists():
        raise SystemExit(f"Checkpoint path not found: {model_path}")

    extra_args = {}

    if args.conf is not None:
        match model_type:
            case "yolo":
                extra_args = {"conf": args.conf}
            case "rf-detr":
                extra_args = {"threshold": args.conf}

    run(model_path, image_paths, args.input_space, args.model_space, model_type=model_type, out_dir=args.output, component_type=args.component_type, device=args.device, **extra_args)

if __name__ == "__main__":
    main()



        

