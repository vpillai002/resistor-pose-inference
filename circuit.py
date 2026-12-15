"""Combined circuit support: a manifest of component models and MCU configuration, merging the detected
components into one netlist, reporting conflicts between them, and validating the result with Breadboard-Classifier.

Nothing here loads a model or touches an image: ``inference.run_circuit`` does that and uses this module for everything
else. Hole names are always in the physical convention of ``physical_holes.py``, the same one ``helpers.hole_at`` gives
to detected components.
"""

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

from breadboard.check import check
from breadboard.netlist import MCU_PINS, Component, Netlist, NetlistError, Pin
from breadboard.rectify import template_holes as breadboard_template_holes
from physical_holes import physical_holes

FRAMEWORKS = ("rf-detr", "yolo")
MODEL_SPACES = ("canonical", "raw")
# Which naming an MCU pin's hole is written in. Both name the same 830 holes, with the same coordinates.
HOLE_LABELS = ("physical", "breadboard-classifier")

MCU_ID = "MCU"

MANIFEST_KEYS = ("description", "models", "mcu")
MODEL_KEYS = ("component_type", "checkpoint", "framework", "model_space", "confidence", "device")
MODEL_REQUIRED = ("component_type", "checkpoint", "framework", "model_space")
MCU_KEYS = ("hole_labels", "pins")
AUTO_MCU_KEYS = ("mode", "calibration_profile", "ground_contact")
METRO_PROFILE = "metro-mini-v2-development-phone"
GROUND_CONTACTS = ("GND1", "GND2")


class CircuitError(ValueError):
    """A circuit that cannot be built or run as configured."""


class ManifestError(CircuitError):
    """A circuit manifest that is not valid. The message lists every problem found."""


@dataclass(frozen=True)
class ModelSpec:
    component_type: str
    checkpoint: Path
    framework: str
    model_space: str
    confidence: float | None = None
    device: str | None = None


@dataclass(frozen=True)
class McuSpec:
    # pin name -> hole, already converted to the physical convention
    pins: dict[str, str]


@dataclass(frozen=True)
class AutomaticMcuSpec:
    calibration_profile: str
    ground_contact: str


@dataclass(frozen=True)
class CircuitManifest:
    name: str
    models: tuple[ModelSpec, ...]
    mcu: McuSpec | AutomaticMcuSpec | None = None
    description: str = ""


# ---------------------------------------------------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------------------------------------------------

def to_physical_label(hole: str, convention: str) -> str:
    """The name of a hole in the physical convention, given its name in either convention.

    Both conventions name the same holes at the same coordinates, so a hole is converted by its position. Raises
    KeyError if ``hole`` is not a hole name in ``convention``.
    """
    if convention == "physical":
        if hole not in physical_holes():
            raise KeyError(hole)
        return hole
    original = breadboard_template_holes()
    if hole not in original:
        raise KeyError(hole)
    by_position = {position: name for name, position in physical_holes().items()}
    return by_position[original[hole]]


def build_mcu(spec: McuSpec) -> Component:
    """The Breadboard-Classifier ``mcu`` component for pins in repository coordinates."""
    return Component(id=MCU_ID, type="mcu", origin="factory", pins={name: Pin(hole) for name, hole in spec.pins.items()})


def _unknown_keys(raw: dict, allowed: Sequence[str], where: str, errors: list[str]) -> None:
    for key in sorted(set(raw) - set(allowed), key=str):
        errors.append(f"{where}: unknown key '{key}' (allowed: {', '.join(allowed)})")


def _choice(raw: dict, key: str, choices: Sequence[str], where: str, errors: list[str]) -> bool:
    value = raw.get(key)
    if key in raw and not (isinstance(value, str) and value in choices):
        errors.append(f"{where}.{key}: {value!r} is not valid, expected one of {', '.join(choices)}")
        return False
    return key in raw


def _parse_model(raw: Any, where: str, component_types: Sequence[str], errors: list[str]) -> ModelSpec | None:
    if not isinstance(raw, dict):
        errors.append(f"{where}: must be an object, not {type(raw).__name__}")
        return None
    start = len(errors)
    _unknown_keys(raw, MODEL_KEYS, where, errors)
    for key in MODEL_REQUIRED:
        if key not in raw:
            errors.append(f"{where}: missing required key '{key}'")

    _choice(raw, "component_type", component_types, where, errors)
    _choice(raw, "framework", FRAMEWORKS, where, errors)
    _choice(raw, "model_space", MODEL_SPACES, where, errors)

    checkpoint = raw.get("checkpoint")
    if "checkpoint" in raw and not (isinstance(checkpoint, str) and checkpoint.strip()):
        errors.append(f"{where}.checkpoint: must be a non-empty path string, not {checkpoint!r}")

    confidence = raw.get("confidence")
    if confidence is not None and not (isinstance(confidence, (int, float)) and not isinstance(confidence, bool) and 0 <= confidence <= 1):
        errors.append(f"{where}.confidence: must be a number from 0 to 1, not {confidence!r}")

    device = raw.get("device")
    if device is not None and not (isinstance(device, str) and device.strip()):
        errors.append(f"{where}.device: must be a non-empty string such as 'cpu', not {device!r}")

    if len(errors) > start:
        return None
    return ModelSpec(raw["component_type"], Path(checkpoint), raw["framework"], raw["model_space"],
                     None if confidence is None else float(confidence), device)


def _parse_mcu(raw: Any, errors: list[str]) -> McuSpec | AutomaticMcuSpec | None:
    where = "mcu"
    if not isinstance(raw, dict):
        errors.append(f"{where}: must be an object with 'hole_labels' and 'pins', not {type(raw).__name__}")
        return None
    start = len(errors)
    if "mode" in raw:
        if not _choice(raw, "mode", ("automatic",), where, errors):
            return None
        _unknown_keys(raw, AUTO_MCU_KEYS, where, errors)
        for key, choices in (("calibration_profile", (METRO_PROFILE,)), ("ground_contact", GROUND_CONTACTS)):
            if key not in raw:
                errors.append(f"{where}: missing required key '{key}'")
            else:
                _choice(raw, key, choices, where, errors)
        if len(errors) == start:
            return AutomaticMcuSpec(raw["calibration_profile"], raw["ground_contact"])
        return None
    _unknown_keys(raw, MCU_KEYS, where, errors)
    if "hole_labels" not in raw:
        errors.append(f"{where}: missing required key 'hole_labels' (which hole names the pins use: {', '.join(HOLE_LABELS)})")
    else:
        _choice(raw, "hole_labels", HOLE_LABELS, where, errors)
    pins = raw.get("pins")
    if not isinstance(pins, dict) or not pins:
        errors.append(f"{where}.pins: must be a non-empty object of MCU pin name -> hole, for example {{\"D2\": \"f10\"}}")
        return None
    if len(errors) > start:
        return None

    unknown = [name for name in pins if name not in MCU_PINS]
    if unknown:
        errors.append(f"{where}.pins: unknown MCU pin name(s) {unknown}; valid names are {', '.join(MCU_PINS)}")
    converted: dict[str, str] = {}
    for name, hole in pins.items():
        try:
            if not isinstance(hole, str):
                raise KeyError(hole)
            converted[name] = to_physical_label(hole, raw["hole_labels"])
        except KeyError:
            errors.append(f"{where}.pins.{name}: {hole!r} is not a breadboard hole in the '{raw['hole_labels']}' labels "
                          f"(hole names are lower case, like 'f10' or 'p1+:9')")
    if len(errors) > start:
        return None

    used: dict[str, list[str]] = {}
    for name, hole in converted.items():
        used.setdefault(hole, []).append(name)
    for hole, names in used.items():
        if len(names) > 1:
            errors.append(f"{where}.pins: {' and '.join(names)} are both in hole {hole}, but a hole holds one pin")
    if len(errors) > start:
        return None

    spec = McuSpec(converted)
    try:
        build_mcu(spec)  # the dependency's own validation of pin names and holes
    except NetlistError as e:
        errors.append(f"{where}: {e}")
        return None
    return spec


def parse_manifest(data: Any, component_types: Iterable[str], name: str = "circuit") -> CircuitManifest:
    """Validate a decoded manifest. Raises ManifestError listing every problem, not just the first."""
    types = tuple(sorted(component_types))
    if not isinstance(data, dict):
        raise ManifestError(f"invalid circuit manifest: the top level must be a JSON object, not {type(data).__name__}")
    errors: list[str] = []
    _unknown_keys(data, MANIFEST_KEYS, "manifest", errors)

    description = data.get("description", "")
    if not isinstance(description, str):
        errors.append("manifest.description: must be a string")
        description = ""

    specs: list[ModelSpec] = []
    models = data.get("models")
    if not isinstance(models, list) or not models:
        errors.append("manifest.models: must be a non-empty list of model specifications")
    else:
        first_index: dict[str, int] = {}
        for i, raw in enumerate(models):
            spec = _parse_model(raw, f"models[{i}]", types, errors)
            if spec is None:
                continue
            if spec.component_type in first_index:
                errors.append(f"models[{i}]: component_type '{spec.component_type}' is already used by "
                              f"models[{first_index[spec.component_type]}]; use one model per component type")
                continue
            first_index[spec.component_type] = i
            specs.append(spec)

    mcu = _parse_mcu(data["mcu"], errors) if "mcu" in data else None

    if errors:
        raise ManifestError("invalid circuit manifest:\n" + "\n".join(f"  - {e}" for e in errors))
    return CircuitManifest(name=name, models=tuple(specs), mcu=mcu, description=description)


def load_manifest(path: Path, component_types: Iterable[str]) -> CircuitManifest:
    path = Path(path)
    try:
        data = json.loads(path.read_text())
    except FileNotFoundError:
        raise ManifestError(f"circuit manifest not found: {path}") from None
    except json.JSONDecodeError as e:
        raise ManifestError(f"circuit manifest {path} is not valid JSON: {e}") from None
    try:
        return parse_manifest(data, component_types, name=path.stem)
    except ManifestError as e:
        raise ManifestError(f"{path}: {e}") from None


def load_lab(path: Path) -> Netlist:
    """A lab (the intended circuit) in the Breadboard-Classifier netlist format."""
    path = Path(path)
    try:
        return Netlist.from_json(json.loads(path.read_text()))
    except FileNotFoundError:
        raise CircuitError(f"lab file not found: {path}") from None
    except json.JSONDecodeError as e:
        raise CircuitError(f"lab file {path} is not valid JSON: {e}") from None
    except (NetlistError, KeyError, TypeError, AttributeError) as e:
        raise CircuitError(f"lab file {path} is not a valid circuit: {e}") from None


# ---------------------------------------------------------------------------------------------------------------------
# Merging and conflicts
# ---------------------------------------------------------------------------------------------------------------------

def merge_components(mcu: Component | None, groups: Iterable[Sequence[Component]]) -> list[Component]:
    """The MCU (if configured) followed by every model's components, in order. Component ids must be unique."""
    components = ([mcu] if mcu is not None else []) + [c for group in groups for c in group]
    duplicated = sorted(cid for cid, n in Counter(c.id for c in components).items() if n > 1)
    if duplicated:
        raise CircuitError(f"duplicate component id(s) {duplicated}: every component in one circuit needs its own id")
    return components


@dataclass(frozen=True)
class Conflict:
    """Two or more components claiming the same hole(s). Reported only: nothing is removed or changed."""
    kind: str  # "identical_endpoints" (the same holes in full) or "shared_hole" (one hole)
    holes: tuple[str, ...]
    components: tuple[str, ...]
    types: tuple[str, ...]

    @property
    def cross_model(self) -> bool:
        """True when the components are of different types, so came from different models (or the MCU)."""
        return len(set(self.types)) > 1

    def describe(self) -> str:
        who = " and ".join(f"{cid} ({kind})" for cid, kind in zip(self.components, self.types))
        scope = "different models" if self.cross_model else "the same model"
        if self.kind == "identical_endpoints":
            return f"{who} occupy identical endpoints ({', '.join(self.holes)}); detections from {scope}"
        return f"{who} both use hole {self.holes[0]}; detections from {scope}"

    def to_json(self) -> dict[str, Any]:
        return {"kind": self.kind, "holes": list(self.holes), "components": list(self.components),
                "types": list(self.types), "cross_model": self.cross_model, "message": self.describe()}


def find_conflicts(components: Sequence[Component]) -> list[Conflict]:
    """Components that share a hole. A hole holds one lead, so these are detections that cannot all be right.

    Identical endpoints (for example a resistor and a wire between the same two holes) are reported once, not again for
    each of their holes.
    """
    by_holes: dict[frozenset[str], list[Component]] = {}
    occupants: dict[str, dict[str, str]] = {}
    for c in components:
        holes = frozenset(p.hole for p in c.pins.values() if p.placed)
        by_holes.setdefault(holes, []).append(c)
        for hole in holes:
            occupants.setdefault(hole, {})[c.id] = c.type

    conflicts: list[Conflict] = []
    identical: list[set[str]] = []
    for holes, group in by_holes.items():
        if len(group) > 1:
            conflicts.append(Conflict("identical_endpoints", tuple(sorted(holes)), tuple(c.id for c in group), tuple(c.type for c in group)))
            identical.append({c.id for c in group})
    for hole in sorted(occupants):
        who = occupants[hole]
        if len(who) > 1 and not any(set(who) <= ids for ids in identical):
            conflicts.append(Conflict("shared_hole", (hole,), tuple(who), tuple(who.values())))
    return conflicts


# ---------------------------------------------------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------------------------------------------------

def _finding_to_json(finding: Any) -> dict[str, Any]:
    return {
        "kind": finding.kind,
        "severity": finding.severity,
        "message": finding.message,
        "components": list(finding.components),
        "holes": list(finding.holes),
        "suggestion": finding.suggestion,
        "scope": finding.scope,
        "detail": finding.detail,
    }


@dataclass
class CircuitReport:
    """What checking one circuit found. Kept apart from the netlist json, which keeps the Breadboard-Classifier schema.

    ``validated`` is False when the checker could not give a meaningful answer (no MCU), and then ``ok`` is False too:
    a circuit is only ``ok`` if it was validated, has no findings and has no conflicts.
    """
    image: str
    components: dict[str, int]
    mcu_configured: bool
    lab: str | None
    validated: bool
    lab_compared: bool
    problems: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    findings: list[dict[str, Any]] = field(default_factory=list)
    conflicts: list[Conflict] = field(default_factory=list)
    netlist: str | None = None

    @property
    def ok(self) -> bool:
        return self.validated and not self.findings and not self.conflicts

    def to_json(self) -> dict[str, Any]:
        return {
            "image": self.image,
            "netlist": self.netlist,
            "ok": self.ok,
            "validated": self.validated,
            "lab": self.lab,
            "lab_compared": self.lab_compared,
            "mcu_configured": self.mcu_configured,
            "components": self.components,
            "problems": self.problems,
            "notes": self.notes,
            "findings": self.findings,
            "conflicts": [c.to_json() for c in self.conflicts],
        }

    def lines(self) -> list[str]:
        """A short human readable summary."""
        counts = ", ".join(f"{n} {kind}" for kind, n in sorted(self.components.items())) or "no components"
        status = "OK" if self.ok else ("NOT VALIDATED" if not self.validated else "PROBLEMS FOUND")
        out = [f"{status}: {counts}"]
        out += [f"  problem: {p}" for p in self.problems]
        out += [f"  note: {n}" for n in self.notes]
        out += [f"  conflict: {c.describe()}" for c in self.conflicts]
        out += [f"  finding ({f['kind']}): {f['message']}" + (f" {f['suggestion']}" if f["suggestion"] else "") for f in self.findings]
        if self.ok:
            out.append("  matches the lab" if self.lab_compared else "  no problems found by the general rules (no lab given, so nothing was compared)")
        return out


def validate_circuit(netlist: Netlist, lab: Netlist | None = None, conflicts: Sequence[Conflict] = (), *,
                     image: str = "", lab_name: str | None = None, netlist_file: str | None = None,
                     validation_blocks: Sequence[str] = (),
                     lab_student: Netlist | None = None) -> CircuitReport:
    """Check a combined circuit with the Breadboard-Classifier checker.

    Without an MCU the circuit is reported as NOT validated and is never compared with the lab: the checker's power rules
    have no supply to work from, and a circuit with no labelled MCU pins can match any lab with the same shape, so a pass
    would mean nothing. The general rules still run, because their findings (such as a wire with both ends in one strip)
    are real whatever else is missing.
    """
    has_mcu = netlist.mcu() is not None
    report = CircuitReport(
        image=image,
        components=dict(Counter(c.type for c in netlist)),
        mcu_configured=has_mcu,
        lab=lab_name,
        validated=has_mcu and not validation_blocks,
        lab_compared=False,
        conflicts=list(conflicts),
        netlist=netlist_file,
        problems=list(validation_blocks),
    )
    if not has_mcu and not validation_blocks:
        report.problems.append("no MCU in this circuit, so it was not validated: the power rules and the comparison with a lab need "
                               "the MCU's pins (add an 'mcu' section to the manifest)")
    elif has_mcu and "GND" not in netlist.mcu().pins:
        report.notes.append("the MCU has no GND pin, so the rules that need a ground connection cannot find one")

    compare = lab is not None and report.validated
    if lab is not None and lab.mcu() is None:
        report.problems.append("the lab has no MCU, so it cannot anchor a comparison and the circuit was not compared with it")
        report.validated = False
        compare = False

    findings = check(lab_student if lab_student is not None else netlist, lab) if compare else check(netlist)
    report.lab_compared = compare
    report.findings = [_finding_to_json(f) for f in findings]
    return report
