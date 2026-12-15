"""Translate Metro Mini observations into the combined circuit's electrical model."""

from dataclasses import asdict, dataclass, field
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

from breadboard.netlist import MCU_PINS, Component, Netlist, Pin
from circuit import GROUND_CONTACTS, Conflict, McuSpec, build_mcu, to_physical_label
from metro_mini.phase5.pin_projection import PIN_IDS
from metro_mini.phase6.hole_mapping import HoleResult
from physical_holes import physical_holes

IMAGE_SIZE = (3072, 4080)
PROCESSING_ERRORS = (OSError, ValueError, RuntimeError, cv2.error, np.linalg.LinAlgError)


@dataclass
class McuObservation:
    provenance: str
    status: str
    calibration_profile: str | None = None
    ground_contact: str | None = None
    coordinate_convention: str = "physical"
    reasons: list[str] = field(default_factory=list)
    physical_pins: dict = field(default_factory=dict)
    electrical_pins: dict[str, str] = field(default_factory=dict)
    omitted_contacts: dict[str, str] = field(default_factory=dict)
    capture: dict = field(default_factory=dict)
    geometry: dict = field(default_factory=dict)
    lab_anchor_pins: list[str] | None = None
    exported_pins: list[str] | None = None
    export_basis: str | None = None


def diagnostic_json(value):
    """Convert mapper arrays to JSON and represent nonfinite measurements as null."""
    if isinstance(value, np.ndarray):
        return diagnostic_json(value.tolist())
    if isinstance(value, np.generic):
        return diagnostic_json(value.item())
    if isinstance(value, dict):
        return {key: diagnostic_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [diagnostic_json(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def load_capture(path: Path) -> tuple[np.ndarray, dict]:
    """Decode once, in the same EXIF-upright RGB space as breadboard.load_photo."""
    with Image.open(path) as photo:
        exif = photo.getexif()
        details = exif.get_ifd(34665)
        image = np.array(ImageOps.exif_transpose(photo).convert("RGB"))
        metadata = {"upright_size": list(image.shape[1::-1])}
        for tag, name in [(271, "make"), (272, "model"), (274, "orientation"),
                          (37386, "focal_length_mm"), (41988, "digital_zoom"),
                          (42036, "lens_model")]:
            value = details.get(tag, exif.get(tag))
            if value is not None:
                metadata[name] = str(value)
    return image, metadata


def capture_reasons(image: np.ndarray, metadata: dict) -> list[str]:
    reasons = []
    if tuple(image.shape[1::-1]) != IMAGE_SIZE or image.ndim != 3 or image.shape[2] != 3:
        reasons.append(f"capture profile requires upright 3072 × 4080 RGB, got {image.shape}")
    if "digital_zoom" in metadata:
        try:
            zoom = Fraction(metadata["digital_zoom"])
            if zoom not in (0.0, 1.0):
                reasons.append(f"capture profile requires no digital zoom, EXIF reports {zoom}")
        except (ValueError, ZeroDivisionError):
            reasons.append("could not read EXIF digital zoom")
    return reasons


def adapt_observation(result: HoleResult, observation: McuObservation) -> Component | None:
    """Keep diagnostic evidence even when localization or schema conversion fails."""
    observation.physical_pins = result.pins
    observation.reasons.extend(result.reasons)
    observation.geometry = {"checks": result.checks, "candidate": result.candidate,
                            "nearest": result.nearest}
    if result.located is not None:
        observation.geometry["projection"] = asdict(result.located)
    if result.status != "assigned":
        if not observation.reasons:
            observation.reasons.append(f"mapper status: {result.status}")
        return None

    if (observation.reasons or result.located is None or result.located.status != "confirmed"
            or not result.checks.get("methods_agree") or not result.checks.get("nearest_agrees")
            or result.checks.get("nearest_duplicates") != 0):
        observation.reasons.append("assigned result lacks consistent localization confirmation")
        return None

    if set(result.pins) != set(PIN_IDS):
        observation.reasons.append("expected exactly the 28 named Metro Mini V2 contacts")
        return None
    if observation.ground_contact not in GROUND_CONTACTS:
        observation.reasons.append("an explicit GND1 or GND2 selection is required")
        return None
    try:
        holes = {}
        for name, pin in result.pins.items():
            printed = pin["hole"]
            if not isinstance(printed, str) or not printed or printed[0] not in "abcdefghij":
                raise ValueError(f"{name} must occupy a terminal hole")
            converted = to_physical_label(printed, "breadboard-classifier")
            if converted != pin["physical_holes_py_name"]:
                raise ValueError(f"{name} has inconsistent hole conventions")
            if not np.isfinite(pin["offset_mm"]):
                raise ValueError(f"{name} has a nonfinite offset")
            holes[name] = converted
        if len(set(holes.values())) != len(holes):
            raise ValueError("duplicate MCU physical hole assignments")
        if any(not np.isfinite(value) for value in result.checks.values()):
            raise ValueError("nonfinite geometric checks")
        omitted = {name: hole for name, hole in holes.items()
                   if name not in MCU_PINS and name != observation.ground_contact}
        electrical = {name: hole for name, hole in holes.items() if name in MCU_PINS}
        electrical["GND"] = holes[observation.ground_contact]
        component = build_mcu(McuSpec(electrical))
    except (KeyError, TypeError, ValueError) as exc:
        observation.reasons.append(f"invalid mapper assignment: {exc}")
        return None
    observation.status = "assigned"
    observation.omitted_contacts = omitted
    observation.electrical_pins = electrical
    return component


def lab_view(netlist: Netlist, lab: Netlist | None, observation: McuObservation
             ) -> tuple[Netlist, list[str], list[Conflict]]:
    """The circuit that is both exported and validated: ``(netlist, validation blocks, extra conflicts)``.

    The detected MCU carries all 25 electrical pins, but Breadboard-Classifier matches labelled MCU pins exactly, so a
    pin on an unused strip makes a correct circuit differ from a lab that names fewer pins. The exported MCU therefore
    keeps only the pins the lab requires (the selected ground when there is no lab) plus every pin whose strip a
    detected part reaches. The second set is what keeps wiring mistakes visible: a part in the wrong pin's column makes
    that pin appear, and the checker reports it. If anything blocks validation (a required pin the MCU lacks, or a part
    reaching an omitted contact) the MCU is exported unfiltered and nothing is compared with the lab.
    """
    mcu = netlist.mcu()
    if mcu is None:
        return netlist, observation.reasons, []
    parts = [c for c in netlist if c.type != "mcu"]
    used_nodes = {node for c in parts for pin in c.pins.values()
                  for node in (pin.node, *pin.alternative_nodes)}
    problems, conflicts = [], []
    for name, hole in observation.omitted_contacts.items():
        if Pin(hole).node in used_nodes:
            problems.append(f"detected circuit reaches {name} at {hole}, which the selected MCU representation omits")
        for c in parts:
            if any(pin.hole == hole for pin in c.pins.values()):
                conflicts.append(Conflict("shared_hole", (hole,), (mcu.id, c.id), ("mcu", c.type)))

    lab_mcu = lab.mcu() if lab is not None else None
    required = set(lab_mcu.pins) if lab_mcu is not None else {"GND"} & set(mcu.pins)
    missing = required - set(mcu.pins)
    if missing:
        problems.append(f"missing required automatic lab anchors: {', '.join(sorted(missing))}")
    if problems:
        observation.exported_pins, observation.export_basis = sorted(mcu.pins), "unfiltered"
        return netlist, problems, conflicts

    pins = {name: pin.hole for name, pin in mcu.pins.items()
            if name in required or pin.node in used_nodes}
    observation.exported_pins = sorted(pins)
    observation.export_basis = "lab anchors and used strips" if lab_mcu is not None else "ground and used strips"
    if lab_mcu is not None:
        observation.lab_anchor_pins = sorted(pins)
    return Netlist(components=[build_mcu(McuSpec(pins)), *parts], name=netlist.name), problems, conflicts


def draw_mcu(image: np.ndarray, observation: McuObservation, homography: np.ndarray | None) -> np.ndarray:
    if observation.status not in {"assigned", "configured"}:
        return image
    canvas = Image.fromarray(image)
    draw = ImageDraw.Draw(canvas)
    holes = physical_holes()
    projection = observation.geometry.get("projection", {}).get("insertion_px", {})
    pins = ({name: entry["physical_holes_py_name"] for name, entry in observation.physical_pins.items()}
            if observation.status == "assigned" else observation.electrical_pins)

    for name, hole in pins.items():
        x, y = holes[hole]
        # Draw a leader to the fitted insertion point in the rectified view.
        if homography is not None and name in projection:
            px, py, scale = homography @ [*projection[name], 1]
            if scale and np.isfinite([px, py, scale]).all():
                px, py = px / scale, py / scale
                draw.line((x, y, px, py), fill="#ffcf52", width=2)
                draw.point((px, py), fill="white")
        color = "#ffcf52" if name in observation.omitted_contacts else "#53f5ff"
        draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=color, outline="black")
        label_name = f"GND={name}" if name == observation.ground_contact else name
        label = f"{label_name} {hole}"
        # Adjacent header pins are one pitch apart. Vertical labels retain the pin order.
        font_box = draw.textbbox((0, 0), label, stroke_width=1)
        tile = Image.new("RGBA", (font_box[2] + 2, font_box[3] + 2))
        ImageDraw.Draw(tile).text((1, 1), label, fill=color, stroke_width=1, stroke_fill="black")
        tile = tile.transpose(Image.Transpose.ROTATE_90)
        row_y = round(y - tile.height - 4 if y < image.shape[0] / 2 else y + 4)
        canvas.paste(tile, (round(x - tile.width / 2), row_y), tile)
    return np.asarray(canvas)
