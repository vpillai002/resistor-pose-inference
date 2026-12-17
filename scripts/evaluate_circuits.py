#!/usr/bin/env python3
"""Evaluate saved combined-circuit inference results against the confirmed ground truth.

This is a standalone, read-only analysis of results that already exist. It never runs a model, never rectifies a photo
and never writes to an experiment directory. The generated evaluation_report.md describes the methodology.

    uv run --offline python scripts/evaluate_circuits.py --run-stone-cli --terminal-log gnd2=<log>

Coordinate convention. The ground truth is written in the breadboard's printed labels, which are Breadboard-Classifier's
template labels. The exported netlists use ``physical_holes.py``, the same holes turned 180 degrees. Everything is
converted to the printed labels, *by hole position* and never by matching strings, before any comparison. Electrical
strips come from ``breadboard.board.node_of`` on the printed labels.

Endpoint matching. For each photo and component type, predicted components are paired one-to-one with ground-truth
components (Hungarian assignment) to maximise the number of agreeing endpoints. Endpoints are unordered, so each pair
uses the better of its two orientations. A pair is allowed only if at least one endpoint agrees under the criterion
being scored, and that criterion is either ``exact`` (the same hole) or ``strip`` (the same electrical node). Matching
by endpoints says where a component's legs are, not that its body was found: body detection is not evaluated here.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from breadboard.board import node_of, parse_hole  # noqa: E402
from breadboard.graph import equivalent  # noqa: E402
from breadboard.netlist import COMPONENT_TYPES, MCU_PINS, Component, Netlist, Pin  # noqa: E402
from breadboard.rectify import template_holes as printed_template_holes  # noqa: E402
from physical_holes import physical_holes  # noqa: E402

TYPES = ("resistor", "led", "wire")
CRITERIA = ("exact", "strip")
GROUPINGS = ("as_provided", "anchor_consistent")
DEFAULT_EXPERIMENTS = {
    "baseline": ("results_final_batch/circuit/final_circuit_manifest", {"resistor": 0.50, "led": 0.10, "wire": 0.60}),
    "low_confidence": ("results_final_low_conf/circuit/final_circuit_low_conf", {"resistor": 0.25, "led": 0.10, "wire": 0.40}),
    "balanced": ("results_final_balanced/circuit/final_circuit_balanced", {"resistor": 0.35, "led": 0.10, "wire": 0.60}),
    "gnd2": ("results_final_gnd2/circuit/final_circuit_gnd2", {"resistor": 0.35, "led": 0.10, "wire": 0.60}),
}
# Pairs of experiments that differ only in the configured ground contact (a, b): reported side by side.
DEFAULT_COMPARISON = ("balanced", "gnd2")
PINS_FILE = REPO / "metro_mini" / "phase5" / "metro_mini_v2_pins.json"


# --------------------------------------------------------------------------------------------------------------------
# Coordinates
# --------------------------------------------------------------------------------------------------------------------


class Coordinates:
    """Converts hole names between the exported (physical_holes.py) convention and the printed one, by position."""

    def __init__(self, printed: dict | None = None, physical: dict | None = None):
        printed = printed if printed is not None else printed_template_holes()
        physical = physical if physical is not None else physical_holes()
        at_position = {}
        for name, xy in printed.items():
            at_position.setdefault((round(xy[0], 3), round(xy[1], 3)), name)
        if len(at_position) != len(printed):
            raise ValueError("two printed holes share a position")
        self.physical_to_printed, self.printed_to_physical = {}, {}
        for name, xy in physical.items():
            target = at_position.get((round(xy[0], 3), round(xy[1], 3)))
            if target is None:
                raise ValueError(f"physical hole {name} has no printed hole at its position")
            self.physical_to_printed[name] = target
            self.printed_to_physical[target] = name
        if len(self.printed_to_physical) != len(physical):
            raise ValueError("the physical to printed mapping is not one-to-one")

    def printed(self, hole: str) -> str:
        """The printed label of a hole given in the exported (physical_holes.py) convention."""
        return self.physical_to_printed[hole]

    def physical(self, hole: str) -> str:
        return self.printed_to_physical[hole]


def strip_of(printed_hole: str) -> str:
    """The electrical node of a printed hole, from Breadboard-Classifier's own connectivity rules."""
    return node_of(printed_hole)


def same_endpoint(a: str, b: str, criterion: str) -> bool:
    return a == b if criterion == "exact" else strip_of(a) == strip_of(b)


# --------------------------------------------------------------------------------------------------------------------
# Ground truth
# --------------------------------------------------------------------------------------------------------------------


@dataclass
class Part:
    id: str
    type: str
    holes: tuple[str, str]  # printed labels, unordered
    confidence: float | None = None
    raw: tuple[str, str] | None = None  # the label as exported, before conversion


@dataclass
class GtConfig:
    id: str
    placement: str
    anchors: dict[str, str]
    usb_direction: str
    parts: list[Part]
    photos: list[str]  # file stems, as grouped in the manifest


@dataclass
class GroundTruth:
    configs: dict[str, GtConfig]
    meta: dict = field(default_factory=dict)

    def config_of_photo(self) -> dict[str, str]:
        return {p: c.id for c in self.configs.values() for p in c.photos}


def _hole(text: str) -> str:
    hole = text.strip().lower()
    parse_hole(hole)
    return hole


def load_ground_truth(path: Path) -> GroundTruth:
    data = json.loads(Path(path).read_text())
    configs = {}
    for c in data["configurations"]:
        parts = []
        for r in c.get("resistors", []):
            parts.append(Part(r["component_id"], "resistor", tuple(_hole(h) for h in r["holes"])))
        for led in c.get("leds", []):
            parts.append(Part(led["component_id"], "led", (_hole(led["anode_long_leg"]), _hole(led["cathode_short_leg"]))))
        for w in c.get("jumper_wires", []):
            parts.append(Part(w["component_id"], "wire", tuple(_hole(h) for h in w["endpoints"])))
        anchors = {pin: _hole(h) for pin, h in c["mcu"]["anchor_pins"].items()}
        photos = [Path(p["actual_filename"]).stem for p in c["photos"]]
        configs[c["configuration_id"]] = GtConfig(c["configuration_id"], c.get("placement", ""), anchors,
                                                  c["mcu"].get("usb_direction", ""), parts, photos)
    meta = {k: data.get(k) for k in ("status", "schema_version", "verification_notes", "capture_plan")}
    meta["verified_flags"] = {c["configuration_id"]: c.get("verified") for c in data["configurations"]}
    meta["deviations"] = {c["configuration_id"]: c.get("deviations") for c in data["configurations"]}
    return GroundTruth(configs, meta)


def derive_mcu(config: GtConfig, pins_file: Path = PINS_FILE) -> dict[str, str]:
    """Printed hole of every Metro Mini contact, from the two anchors, the orientation and the CAD pin order.

    The anchors are D0 and A5, which sit in the same column at the far end from the USB connector. The CAD file gives
    each pin's distance from the USB end in 0.1 inch steps, and the ground truth says USB points toward higher
    column numbers, so a pin ``k`` steps nearer the USB end is ``k`` columns higher.
    """
    if "toward row 63" not in config.usb_direction:
        raise ValueError(f"{config.id}: unsupported USB direction {config.usb_direction!r}")
    pins = json.loads(Path(pins_file).read_text())["pins"]
    d0, a5 = config.anchors["0"], config.anchors["A5"]
    if d0[1:] != a5[1:]:
        raise ValueError(f"{config.id}: D0 {d0} and A5 {a5} are not in one column")
    column = int(d0[1:])
    out = {}
    for pin in pins:
        row = d0[0] if pin["row"] == "digital" else a5[0]
        out[pin["id"]] = f"{row}{column + 14 - pin['position_from_usb']}"
    for hole in out.values():
        parse_hole(hole)
    return out


def gt_touched(config: GtConfig) -> list[str]:
    """Metro Mini contacts whose strip a ground-truth part touches."""
    derived_nodes = {strip_of(h): pin for pin, h in derive_mcu(config).items()}
    return sorted({derived_nodes[strip_of(h)] for p in config.parts for h in p.holes if strip_of(h) in derived_nodes})


def gt_issues(gt: GroundTruth, photo_dir: Path | None) -> list[dict]:
    """Things about the ground truth file that a reader of the results should know. None of them is corrected."""
    issues = []

    def add(kind, detail):
        issues.append({"kind": kind, "detail": detail})

    flags = gt.meta.get("verified_flags", {})
    status = gt.meta.get("status") or ""
    if "not_verified" in status or any(v is not True for v in flags.values()):
        add("file_marked_unverified", f"status={status!r}; per-configuration verified flags={flags}. "
            f"The confirmation has not been written into the file")
    if any(gt.meta["deviations"].values()):
        add("recorded_deviations", str(gt.meta["deviations"]))
    seen = Counter(p for c in gt.configs.values() for p in c.photos)
    for photo, n in seen.items():
        if n > 1:
            add("photo_in_two_configurations", photo)
    if photo_dir is not None:
        for photo in seen:
            if not any((photo_dir / f"{photo}{ext}").exists() for ext in (".jpg", ".jpeg", ".JPG", ".png")):
                add("photo_file_missing", photo)
    for c in gt.configs.values():
        holes = Counter(h for p in c.parts for h in p.holes)
        for hole, n in holes.items():
            if n > 1:
                add("hole_used_twice", f"{c.id}: {hole}")
        add("mcu_pins_touched_by_parts", f"{c.id}: {gt_touched(c)}")
    return issues


# --------------------------------------------------------------------------------------------------------------------
# Matching
# --------------------------------------------------------------------------------------------------------------------


def endpoint_matches(pred: tuple[str, str], gt: tuple[str, str], criterion: str) -> tuple[int, tuple[bool, bool]]:
    """Agreeing endpoints of two unordered pairs, using the better orientation: (count, flags per ground-truth endpoint)."""
    best = (-1, (False, False))
    for a, b in ((pred[0], pred[1]), (pred[1], pred[0])):
        flags = (same_endpoint(a, gt[0], criterion), same_endpoint(b, gt[1], criterion))
        if sum(flags) > best[0]:
            best = (sum(flags), flags)
    return best


@dataclass
class Match:
    pred: int
    gt: int
    endpoints: int
    flags: tuple[bool, bool]


def match_parts(preds: list[Part], gts: list[Part], criterion: str) -> tuple[list[Match], list[int], list[int]]:
    """One-to-one optimal matching: (matches, unmatched prediction indexes, missed ground-truth indexes).

    Maximises the number of agreeing endpoints, then the number of pairs. A pair needs at least one agreeing endpoint.
    """
    if not preds or not gts:
        return [], list(range(len(preds))), list(range(len(gts)))
    score = np.zeros((len(preds), len(gts)))
    info = {}
    for i, p in enumerate(preds):
        for j, g in enumerate(gts):
            n, flags = endpoint_matches(p.holes, g.holes, criterion)
            info[i, j] = (n, flags)
            score[i, j] = n + 0.001 if n >= 1 else 0.0
    rows, cols = linear_sum_assignment(-score)
    matches = [Match(int(i), int(j), *info[i, j]) for i, j in zip(rows, cols) if score[i, j] > 0]
    used_p, used_g = {m.pred for m in matches}, {m.gt for m in matches}
    return (sorted(matches, key=lambda m: m.gt), [i for i in range(len(preds)) if i not in used_p],
            [j for j in range(len(gts)) if j not in used_g])


def duplicate_predictions(preds: list[Part], criterion: str = "exact") -> int:
    """Predictions that repeat an earlier prediction of the same type (the same two endpoints, in either order)."""
    seen, repeats = set(), 0
    for p in preds:
        key = tuple(sorted(p.holes if criterion == "exact" else (strip_of(h) for h in p.holes)))
        repeats += key in seen
        seen.add(key)
    return repeats


def prf(tp: int, predicted: int, expected: int) -> dict:
    precision = tp / predicted if predicted else None
    recall = tp / expected if expected else None
    if precision and recall:
        f1 = 2 * precision * recall / (precision + recall)
    else:
        f1 = 0.0 if predicted and expected else None
    return {"tp": tp, "predicted": predicted, "expected": expected, "precision": precision, "recall": recall, "f1": f1}


def score_type(preds: list[Part], gts: list[Part], criterion: str) -> dict:
    """Counts and endpoint metrics of one component type in one photo, under one matching criterion."""
    matches, extra, missed = match_parts(preds, gts, criterion)
    return {
        "expected": len(gts), "predicted": len(preds), "matched": len(matches),
        "unmatched_predictions": len(extra), "missed": len(missed),
        "endpoints_correct": sum(m.endpoints for m in matches), "endpoints_in_matched": 2 * len(matches),
        "endpoints_expected": 2 * len(gts), "endpoints_predicted": 2 * len(preds),
        "both_correct": sum(m.endpoints == 2 for m in matches),
        "matches": matches, "unmatched_idx": extra, "missed_idx": missed,
    }


# --------------------------------------------------------------------------------------------------------------------
# Experiments
# --------------------------------------------------------------------------------------------------------------------


@dataclass
class PhotoResult:
    stem: str
    exported: bool
    export_error: str
    parts: dict[str, list[Part]]
    mcu_components: int
    report: dict
    batch: dict


@dataclass
class Experiment:
    name: str
    directory: Path
    thresholds: dict
    photos: dict[str, PhotoResult]
    problems: list[str] = field(default_factory=list)


def load_experiment(name: str, directory: Path, thresholds: dict, coords: Coordinates) -> Experiment:
    directory = Path(directory)
    batch = {Path(e["image"]).stem: e for e in json.loads((directory / "batch.json").read_text())}
    photos, problems = {}, []
    for stem, entry in sorted(batch.items()):
        report_path, netlist_path = directory / "report" / f"{stem}.json", directory / "vision-json" / f"{stem}.json"
        report = json.loads(report_path.read_text()) if report_path.exists() else {}
        parts = {t: [] for t in TYPES}
        exported, error, mcu_components = False, "", 0
        if netlist_path.exists():
            try:
                raw = json.loads(netlist_path.read_text())
                Netlist.from_json(raw)  # the real Breadboard-Classifier loader and validator
                exported = True
                for c in raw["components"]:
                    if c["type"] == "mcu":
                        mcu_components += 1
                        continue
                    if c["type"] not in parts:
                        problems.append(f"{stem}: unexpected component type {c['type']}")
                        continue
                    names = ("anode", "cathode") if c["type"] == "led" else ("1", "2")
                    holes = tuple(c["pins"][n]["hole"] for n in names)
                    conf = min(c["pins"][n].get("confidence", 1.0) for n in names)
                    parts[c["type"]].append(Part(c["id"], c["type"], tuple(coords.printed(h) for h in holes), conf, holes))
            except Exception as exc:  # a broken file is reported as a failed export, not a crash
                exported, error = False, f"{type(exc).__name__}: {exc}"
        else:
            error = "no vision-json file"
        photos[stem] = PhotoResult(stem, exported, error, parts, mcu_components, report, entry)
    return Experiment(name, directory, thresholds, photos, problems)


def mcu_status(report: dict) -> str:
    """assigned / unconfirmed (only one method accepted the photo) / rejected (anything else)."""
    mcu = report.get("mcu", {})
    if mcu.get("status") == "assigned":
        return "assigned"
    if any("unconfirmed" in r for r in mcu.get("reasons", [])):
        return "unconfirmed"
    return "rejected"


def detected_mcu(report: dict) -> dict[str, str]:
    """Printed hole of each contact the detector assigned (empty unless assigned)."""
    mcu = report.get("mcu", {})
    if mcu.get("status") != "assigned":
        return {}
    return {pin: v["hole"] for pin, v in (mcu.get("physical_pins") or {}).items()}


def verify_report_conventions(experiments: list[Experiment], coords: Coordinates) -> dict:
    """Check the conversion against the detector's own two-convention report: every pin, every assigned photo."""
    checked, bad = 0, []
    for e in experiments:
        for stem, p in e.photos.items():
            for pin, v in (p.report.get("mcu", {}).get("physical_pins") or {}).items():
                checked += 1
                if coords.printed(v["physical_holes_py_name"]) != v["hole"]:
                    bad.append((e.name, stem, pin, v["hole"], v["physical_holes_py_name"]))
    return {"pins_checked": checked, "disagreements": len(bad), "examples": bad[:5]}


def infer_regrouping(gt: GroundTruth, experiments: list[Experiment]) -> dict:
    """Which ground-truth configuration each photo's group really is, judged from the MCU anchors alone.

    This is a consistency check, not a correction of the ground truth: for every photo whose MCU was assigned, find the
    configuration whose D0 and A5 anchors equal the detected D0 and A5 holes. A group is regrouped only if all of its
    assigned photos agree on one configuration, and the photos whose MCU was not assigned inherit the group's result.
    The detector's output selects *which* ground truth to compare with; it never supplies ground truth.
    """
    anchor_to_config = {tuple(sorted(c.anchors.items())): c.id for c in gt.configs.values()}
    photo_config = gt.config_of_photo()
    per_photo = {}
    for e in experiments:
        for stem, p in e.photos.items():
            pins = detected_mcu(p.report)
            if pins:
                key = tuple(sorted({"0": pins["D0"], "A5": pins["A5"]}.items()))
                per_photo.setdefault(stem, set()).add(anchor_to_config.get(key))
    result = {"per_photo": {}, "groups": {}, "notes": []}
    for c in gt.configs.values():
        votes = {s: per_photo[s] for s in c.photos if s in per_photo}
        flat = set().union(*votes.values()) if votes else set()
        if len(flat) == 1 and None not in flat:
            target, basis = next(iter(flat)), "anchor_match"
        else:
            target, basis = c.id, "unresolved" if votes else "no_assigned_photo"
            if votes:
                result["notes"].append(f"{c.id}: assigned photos disagree or match no configuration ({sorted(map(str, flat))})")
        result["groups"][c.id] = {"as_provided": c.id, "anchor_consistent": target, "basis": basis,
                                  "assigned_photos": len(votes), "photos": len(c.photos)}
    targets = [g["anchor_consistent"] for g in result["groups"].values()]
    if len(set(targets)) != len(targets):
        result["notes"].append("the anchor-consistent mapping is not a permutation; falling back to the grouping as provided")
        for g in result["groups"].values():
            g["anchor_consistent"] = g["as_provided"]
    for stem, cfg in photo_config.items():
        g = result["groups"][cfg]
        if g["basis"] == "anchor_match":
            basis = "anchor_match" if stem in per_photo else "inherited_from_group"
        else:
            basis = g["basis"]
        result["per_photo"][stem] = {"as_provided": cfg, "anchor_consistent": g["anchor_consistent"], "basis": basis}
    return result


# --------------------------------------------------------------------------------------------------------------------
# Per-photo evaluation
# --------------------------------------------------------------------------------------------------------------------


def to_netlist(parts: list[Part], mcu_pins: dict[str, str], name: str) -> Netlist:
    comps = [Component("MCU", "mcu", pins={p: Pin(h) for p, h in mcu_pins.items()}, origin="factory")]
    for i, part in enumerate(parts):
        names = COMPONENT_TYPES[part.type][0]
        attrs = {"direction": "unknown"} if part.type == "led" else {}
        comps.append(Component(f"{part.type}{i}", part.type, pins={n: Pin(h) for n, h in zip(names, part.holes)}, attrs=attrs))
    return Netlist(components=comps, name=name)


def gt_mcu_for_circuit(config: GtConfig) -> dict[str, str]:
    """The MCU pins the ground-truth parts touch, named as Breadboard-Classifier names them (a ground contact is GND)."""
    derived = derive_mcu(config)
    by_node = {strip_of(h): pin for pin, h in derived.items()}
    pins = {}
    for part in config.parts:
        for hole in part.holes:
            pin = by_node.get(strip_of(hole))
            if pin is None:
                continue
            name = "GND" if pin.startswith("GND") else pin
            if name in MCU_PINS:
                pins.setdefault(name, derived[pin])
    return pins


def evaluate_photo(stem: str, config: GtConfig, photo: PhotoResult) -> dict:
    out = {"stem": stem, "config": config.id, "exported": photo.exported, "scores": {}}
    gts = {t: [p for p in config.parts if p.type == t] for t in TYPES}
    for t in TYPES:
        out["scores"][t] = {c: score_type(photo.parts[t], gts[t], c) for c in CRITERIA}
        out["scores"][t]["duplicates_exact"] = duplicate_predictions(photo.parts[t])
        out["scores"][t]["duplicates_strip"] = duplicate_predictions(photo.parts[t], "strip")
    all_pred = [p for t in TYPES for p in photo.parts[t]]
    extra = {c: sum(out["scores"][t][c]["unmatched_predictions"] for t in TYPES) for c in CRITERIA}
    expected_all = sum(len(gts[t]) for t in TYPES)
    both = {c: sum(out["scores"][t][c]["both_correct"] for t in TYPES) for c in CRITERIA}
    out["reconstruction"] = {c: bool(photo.exported and both[c] == expected_all and extra[c] == 0) for c in CRITERIA}
    try:
        mcu = gt_mcu_for_circuit(config)
        out["graph_equivalent"] = bool(photo.exported and equivalent(to_netlist(all_pred, mcu, "predicted"),
                                                                      to_netlist(list(config.parts), mcu, "ground truth")))
    except Exception as exc:
        out["graph_equivalent"] = False
        out["graph_error"] = f"{type(exc).__name__}: {exc}"
    return out


def evaluate_mcu(config: GtConfig, photo: PhotoResult) -> dict:
    status = mcu_status(photo.report)
    pins = detected_mcu(photo.report)
    row = {"status": status, "reasons": " | ".join(photo.report.get("mcu", {}).get("reasons", [])),
           "gt_d0": config.anchors["0"], "gt_a5": config.anchors["A5"],
           "pred_d0": pins.get("D0", ""), "pred_a5": pins.get("A5", "")}
    for crit in CRITERIA:
        for key, pin, gt_hole in (("d0", "D0", config.anchors["0"]), ("a5", "A5", config.anchors["A5"])):
            row[f"{key}_{crit}"] = bool(pins) and same_endpoint(pins[pin], gt_hole, crit)
    derived = derive_mcu(config)
    others = [p for p in derived if p not in ("D0", "A5")]
    for crit in CRITERIA:
        row[f"derived_{crit}_correct"] = sum(bool(pins) and same_endpoint(pins[p], derived[p], crit) for p in others)
    row["derived_pins"] = len(others)
    row["exported_mcu_pins"] = ",".join(photo.report.get("mcu", {}).get("exported_pins") or [])
    row["ground_contact_configured"] = photo.report.get("mcu", {}).get("ground_contact", "")
    return row


# --------------------------------------------------------------------------------------------------------------------
# Whole run
# --------------------------------------------------------------------------------------------------------------------


def not_validated_reason(report: dict) -> str:
    """Why a circuit was not validated, from the pipeline's own problem text."""
    text = " ".join(report.get("problems", []))
    if "reaches GND2" in text or "reaches GND1" in text:
        return "part reaches the unselected ground contact"
    if "reaches" in text and "omits" in text:
        return "part reaches another omitted contact (USB, AREF)"
    if "not confirmed" in text:
        return "MCU not assigned"
    return "other"


def circuit_row(photo: PhotoResult) -> dict:
    report = photo.report
    conflicts = report.get("conflicts", [])
    if not photo.exported:
        status = "no_export"
    elif report.get("ok"):
        status = "general_rules_pass"
    elif not report.get("validated"):
        status = "not_validated"
    else:
        status = "problems_found"
    return {
        "exported": photo.exported, "report_status": status,
        "findings": len(report.get("findings", [])), "validation_problems": len(report.get("problems", [])),
        "conflicts_total": len(conflicts),
        "conflicts_shared_hole": sum(c["kind"] == "shared_hole" for c in conflicts),
        "conflicts_identical_endpoints": sum(c["kind"] == "identical_endpoints" for c in conflicts),
        "conflicts_cross_model": sum(bool(c.get("cross_model")) for c in conflicts),
        "conflicts_with_mcu": sum("mcu" in c.get("types", []) for c in conflicts),
        "problem_text": " | ".join(report.get("problems", [])),
        "not_validated_reason": not_validated_reason(report) if status == "not_validated" else "",
    }


def evaluate_all(gt: GroundTruth, experiments: list[Experiment], groupings: tuple[str, ...] = GROUPINGS) -> dict:
    regroup = infer_regrouping(gt, experiments)
    result = {"regrouping": regroup, "runs": {}}
    for grouping in groupings:
        for e in experiments:
            rows = []
            for stem, photo in e.photos.items():
                if stem not in regroup["per_photo"]:
                    continue
                cfg = gt.configs[regroup["per_photo"][stem][grouping]]
                rows.append({
                    "photo": stem, "config_as_provided": regroup["per_photo"][stem]["as_provided"], "config": cfg.id,
                    "regroup_basis": regroup["per_photo"][stem]["basis"],
                    "eval": evaluate_photo(stem, cfg, photo), "mcu": evaluate_mcu(cfg, photo), "circuit": circuit_row(photo),
                })
            result["runs"][grouping, e.name] = rows
    return result


_COUNTS = ("expected", "predicted", "matched", "unmatched_predictions", "missed", "endpoints_correct",
           "endpoints_in_matched", "endpoints_expected", "endpoints_predicted", "both_correct")


def ratio(num, den):
    return num / den if den else None


def aggregate(rows: list[dict]) -> dict:
    """Micro-averaged metrics over photos, with every numerator and denominator kept."""
    out = {"photos": len(rows), "types": {}, "circuit": {}, "mcu": {}}
    for t in TYPES + ("all",):
        out["types"][t] = {}
        members = TYPES if t == "all" else (t,)
        for c in CRITERIA:
            tot = Counter()
            for r in rows:
                for u in members:
                    for k in _COUNTS:
                        tot[k] += r["eval"]["scores"][u][c][k]
            tot = dict(tot)
            scores = prf(tot["endpoints_correct"], tot["endpoints_predicted"], tot["endpoints_expected"])
            tot.update({k: scores[k] for k in ("tp", "precision", "recall", "f1")})  # not its endpoint counts: they would overwrite the component counts
            tot["endpoint_accuracy_given_matched"] = ratio(tot["endpoints_correct"], tot["endpoints_in_matched"])
            tot["endpoint_accuracy_all_expected"] = ratio(tot["endpoints_correct"], tot["endpoints_expected"])
            tot["both_correct_given_matched"] = ratio(tot["both_correct"], tot["matched"])
            tot["both_correct_all_expected"] = ratio(tot["both_correct"], tot["expected"])
            out["types"][t][c] = tot
        out["types"][t]["duplicates_exact"] = sum(r["eval"]["scores"][u]["duplicates_exact"] for r in rows for u in members)
    circ = [r["circuit"] for r in rows]
    n = len(rows)
    out["circuit"] = {
        "photos": n,
        "exports": sum(c["exported"] for c in circ),
        "general_rules_pass": sum(c["report_status"] == "general_rules_pass" for c in circ),
        "problems_found": sum(c["report_status"] == "problems_found" for c in circ),
        "not_validated": sum(c["report_status"] == "not_validated" for c in circ),
        "conflicts_total": sum(c["conflicts_total"] for c in circ),
        "conflicts_shared_hole": sum(c["conflicts_shared_hole"] for c in circ),
        "conflicts_identical_endpoints": sum(c["conflicts_identical_endpoints"] for c in circ),
        "conflicts_cross_model": sum(c["conflicts_cross_model"] for c in circ),
        "conflicts_with_mcu": sum(c["conflicts_with_mcu"] for c in circ),
        "not_validated_unselected_ground": sum(c["not_validated_reason"] == "part reaches the unselected ground contact" for c in circ),
        "not_validated_other_omitted_contact": sum(c["not_validated_reason"].startswith("part reaches another") for c in circ),
        "not_validated_mcu_not_assigned": sum(c["not_validated_reason"] == "MCU not assigned" for c in circ),
        "photos_with_conflicts": sum(c["conflicts_total"] > 0 for c in circ),
        "reconstructed_exact": sum(r["eval"]["reconstruction"]["exact"] for r in rows),
        "reconstructed_strip": sum(r["eval"]["reconstruction"]["strip"] for r in rows),
        "graph_equivalent": sum(r["eval"]["graph_equivalent"] for r in rows),
        "fully_correct": sum(r["eval"]["reconstruction"]["strip"] and r["eval"]["graph_equivalent"]
                             and r["mcu"]["d0_strip"] and r["mcu"]["a5_strip"] for r in rows),
        "general_pass_but_not_reconstructed": sum(r["circuit"]["report_status"] == "general_rules_pass"
                                                  and not r["eval"]["reconstruction"]["strip"] for r in rows),
    }
    mcus = [r["mcu"] for r in rows]
    out["mcu"] = {
        "photos": n, "assigned": sum(m["status"] == "assigned" for m in mcus),
        "unconfirmed": sum(m["status"] == "unconfirmed" for m in mcus),
        "rejected": sum(m["status"] == "rejected" for m in mcus),
        "anchors_expected": 2 * n,
        "anchors_exact": sum(m["d0_exact"] + m["a5_exact"] for m in mcus),
        "anchors_strip": sum(m["d0_strip"] + m["a5_strip"] for m in mcus),
        "anchors_in_assigned": 2 * sum(m["status"] == "assigned" for m in mcus),
        "derived_pins_expected": sum(m["derived_pins"] for m in mcus),
        "derived_pins_exact": sum(m["derived_exact_correct"] for m in mcus),
        "derived_pins_strip": sum(m["derived_strip_correct"] for m in mcus),
        "derived_pins_in_assigned": sum(m["derived_pins"] for m in mcus if m["status"] == "assigned"),
    }
    return out


def parse_terminal_log(path: Path) -> dict[str, int]:
    """Photo stem -> component count from the ``Circuit for <image>: N components`` lines the pipeline prints."""
    counts = {}
    for line in Path(path).read_text(errors="replace").splitlines():
        match = re.match(r"Circuit for (.+): (\d+) components\s*$", line.strip())
        if match:
            counts[Path(match.group(1)).stem] = int(match.group(2))
    return counts


def reconcile(experiments: list[Experiment], terminal_logs: dict[str, Path] | None = None) -> list[dict]:
    """Component totals from sources that should agree: the saved reports, the saved netlists, the annotated images,
    and, where a terminal log was saved, the per-photo counts the pipeline printed."""
    rows = []
    for e in experiments:
        by_type, report_counts, lines = Counter(), Counter(), []
        for p in e.photos.values():
            for t in TYPES:
                by_type[t] += len(p.parts[t])
            report_counts.update(p.report.get("components", {}))
            total = sum(p.report.get("components", {}).values())
            lines.append(f"Circuit for {Path(p.batch['image'])}: {total} components")
        annotated = len(list((e.directory / "annotated").glob("*.png")))
        mcu_net = sum(p.mcu_components for p in e.photos.values())
        rows.append({
            "experiment": e.name, "photos": len(e.photos), "annotated_images": annotated,
            "netlist_totals": {t: by_type[t] for t in TYPES}, "report_totals": {t: report_counts.get(t, 0) for t in TYPES},
            "mcu_in_netlists": mcu_net, "mcu_in_reports": report_counts.get("mcu", 0),
            "agree": all(by_type[t] == report_counts.get(t, 0) for t in TYPES)
                     and mcu_net == report_counts.get("mcu", 0) and annotated == len(e.photos),
            "terminal_lines": lines,
        })
        log = (terminal_logs or {}).get(e.name)
        if log is not None:
            printed = parse_terminal_log(log)
            expected = {stem: sum(p.report.get("components", {}).values()) for stem, p in e.photos.items()}
            differing = {s: (printed.get(s), expected[s]) for s in expected if printed.get(s) != expected[s]}
            rows[-1]["terminal_log"] = {"file": str(log), "lines": len(printed), "printed_total": sum(printed.values()),
                                        "reports_total": sum(expected.values()), "differing_photos": differing,
                                        "agree": not differing and set(printed) == set(expected)}
            rows[-1]["agree"] = rows[-1]["agree"] and rows[-1]["terminal_log"]["agree"]
    return rows


def stone_cli_check(experiments: list[Experiment], root: Path) -> dict[str, list[dict]]:
    """Run Breadboard-Classifier's own CLI, ``python -m breadboard check <netlist> --json``, on every exported netlist.

    No ``--lab`` is passed, so this is the general-rule check only: it never compares the circuit with an intended lab,
    and a clean result says nothing about whether the circuit is the one that was built.
    """
    out = {}
    for e in experiments:
        rows = []
        for stem in sorted(e.photos):
            path = e.directory / "vision-json" / f"{stem}.json"
            proc = subprocess.run([sys.executable, "-m", "breadboard", "check", str(path), "--json"],
                                  cwd=root, capture_output=True, text=True)
            try:
                findings = json.loads(proc.stdout)
            except json.JSONDecodeError:
                findings = None
            rows.append({"experiment": e.name, "photo": stem, "exit_code": proc.returncode,
                         "findings": None if findings is None else len(findings),
                         "kinds": "" if not findings else ";".join(sorted({f["kind"] for f in findings})),
                         "readable": findings is not None})
        out[e.name] = rows
    return out


def ground_strip_endpoints(experiments: list[Experiment], gt: GroundTruth, result: dict, grouping: str = "as_provided") -> dict:
    """Endpoints that sit on each ground contact's strip, expected (ground truth) versus predicted, per experiment.

    The strips come from the ground-truth anchors and the CAD pin order, not from the detector. It shows whether a wrongly
    selected ground contact blocked validation because a prediction was one column off, or because the circuit really
    uses that contact.
    """
    out = {}
    for e in experiments:
        tally = Counter()
        for r in result["runs"][grouping, e.name]:
            cfg = gt.configs[r["config"]]
            strips = {c: strip_of(h) for c, h in derive_mcu(cfg).items() if c.startswith("GND")}
            for c, node in strips.items():
                tally[f"expected_{c}"] += sum(strip_of(h) == node for p in cfg.parts for h in p.holes)
                tally[f"predicted_{c}"] += sum(strip_of(h) == node for t in TYPES for p in e.photos[r["photo"]].parts[t] for h in p.holes)
        out[e.name] = dict(tally)
    return out


def stone_vs_pipeline(rows: list[dict]) -> list[str]:
    """Cells for the CLI-versus-pipeline table: each pipeline status, and how the CLI exit status split within it."""
    def within(status, code):
        members = [r for r in rows if r["pipeline_status"] == status]
        return f"{sum(r['exit_code'] == code for r in members)}/{len(members)}"
    n = lambda status: sum(r["pipeline_status"] == status for r in rows)
    return [f"{n('general_rules_pass')}", within("general_rules_pass", 0), f"{n('problems_found')}", within("problems_found", 1),
            f"{n('not_validated')}", within("not_validated", 0), within("not_validated", 1)]


def part_signature(parts: dict[str, list[Part]]) -> dict[str, list[tuple[str, str]]]:
    return {t: sorted(tuple(sorted(p.holes)) for p in parts[t]) for t in TYPES}


def compare_experiments(a: Experiment, b: Experiment, result: dict, grouping: str = "as_provided") -> dict:
    """Two runs that should differ in one setting: what changed per photo, and whether the detections themselves did."""
    rows_a = {r["photo"]: r for r in result["runs"][grouping, a.name]}
    rows_b = {r["photo"]: r for r in result["runs"][grouping, b.name]}
    rows = []
    for stem in sorted(rows_a):
        pa, pb = a.photos[stem], b.photos[stem]
        ra, rb = rows_a[stem], rows_b[stem]
        rows.append({
            "photo": stem, "config": ra["config"],
            "components_identical": part_signature(pa.parts) == part_signature(pb.parts),
            "mcu_pins_identical": detected_mcu(pa.report) == detected_mcu(pb.report),
            "status_a": ra["circuit"]["report_status"], "status_b": rb["circuit"]["report_status"],
            "reason_a": ra["circuit"]["not_validated_reason"], "reason_b": rb["circuit"]["not_validated_reason"],
            "findings_a": ra["circuit"]["findings"], "findings_b": rb["circuit"]["findings"],
            "conflicts_a": ra["circuit"]["conflicts_total"], "conflicts_b": rb["circuit"]["conflicts_total"],
            "exported_pins_a": len(pa.report.get("mcu", {}).get("exported_pins") or []),
            "exported_pins_b": len(pb.report.get("mcu", {}).get("exported_pins") or []),
            "reconstructed_a": ra["eval"]["reconstruction"]["strip"], "reconstructed_b": rb["eval"]["reconstruction"]["strip"],
        })
    return {"a": a.name, "b": b.name, "photos": len(rows), "rows": rows,
            "components_identical_photos": sum(r["components_identical"] for r in rows),
            "mcu_identical_photos": sum(r["mcu_pins_identical"] for r in rows),
            "status_changed_photos": sum(r["status_a"] != r["status_b"] for r in rows)}


# --------------------------------------------------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------------------------------------------------


def write_csv(path: Path, rows: list[dict]) -> None:
    columns = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")  # LF, so git does not flag the files
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if v is None else (round(v, 4) if isinstance(v, float) else v)) for k, v in r.items()})


def per_image_rows(result: dict) -> list[dict]:
    rows = []
    for (grouping, exp), photo_rows in result["runs"].items():
        for r in photo_rows:
            row = {"grouping": grouping, "experiment": exp, "photo": r["photo"], "config_as_provided": r["config_as_provided"],
                   "config_compared": r["config"], "regroup_basis": r["regroup_basis"], "mcu_status": r["mcu"]["status"]}
            for t in TYPES:
                s0 = r["eval"]["scores"][t]
                row[f"{t}_expected"], row[f"{t}_predicted"] = s0["strip"]["expected"], s0["strip"]["predicted"]
                row[f"{t}_duplicate_predictions"] = s0["duplicates_exact"]
                for c in CRITERIA:
                    for k in ("matched", "unmatched_predictions", "missed", "endpoints_correct", "both_correct"):
                        row[f"{t}_{c}_{k}"] = s0[c][k]
            for c in CRITERIA:
                for k in ("endpoints_correct", "endpoints_expected", "endpoints_predicted"):
                    row[f"all_{c}_{k}"] = sum(r["eval"]["scores"][t][c][k] for t in TYPES)
                row[f"reconstructed_{c}"] = r["eval"]["reconstruction"][c]
            row["graph_equivalent_gt_mcu"] = r["eval"]["graph_equivalent"]
            row.update(r["circuit"])
            rows.append(row)
    return rows


def per_component_rows(result: dict, gt: GroundTruth, experiments: dict[str, Experiment]) -> list[dict]:
    rows = []
    for (grouping, exp), photo_rows in result["runs"].items():
        for r in photo_rows:
            photo, cfg = experiments[exp].photos[r["photo"]], gt.configs[r["config"]]
            for t in TYPES:
                gts, preds = [p for p in cfg.parts if p.type == t], photo.parts[t]
                for c in CRITERIA:
                    s = r["eval"]["scores"][t][c]
                    base = {"grouping": grouping, "experiment": exp, "photo": r["photo"], "config": cfg.id, "type": t, "criterion": c}
                    by_gt = {m.gt: m for m in s["matches"]}
                    for j, g in enumerate(gts):
                        m = by_gt.get(j)
                        p = preds[m.pred] if m else None
                        rows.append({**base, "row_kind": "expected", "gt_id": g.id, "pred_id": p.id if p else "",
                                     "status": "missed" if not m else "both_endpoints_correct" if m.endpoints == 2 else "one_endpoint_correct",
                                     "gt_endpoints": "-".join(g.holes), "pred_endpoints_printed": "-".join(p.holes) if p else "",
                                     "pred_endpoints_exported": "-".join(p.raw) if p else "",
                                     "endpoints_correct": m.endpoints if m else 0, "pred_confidence": p.confidence if p else ""})
                    for i in s["unmatched_idx"]:
                        p = preds[i]
                        rows.append({**base, "row_kind": "unmatched_prediction", "gt_id": "", "pred_id": p.id,
                                     "status": "unmatched_prediction", "gt_endpoints": "",
                                     "pred_endpoints_printed": "-".join(p.holes), "pred_endpoints_exported": "-".join(p.raw),
                                     "endpoints_correct": 0, "pred_confidence": p.confidence})
    return rows


def mcu_rows(result: dict) -> list[dict]:
    return [{"grouping": g, "experiment": e, "photo": r["photo"], "config_compared": r["config"],
             "config_as_provided": r["config_as_provided"], **r["mcu"]}
            for (g, e), photo_rows in result["runs"].items() for r in photo_rows]


def summary_rows(aggregates: dict) -> list[dict]:
    rows = []

    def add(grouping, exp, scope, metric, num, den):
        rows.append({"grouping": grouping, "experiment": exp, "scope": scope, "metric": metric, "numerator": num,
                     "denominator": den, "value": ratio(num, den) if den != "" else None})

    for (grouping, exp), agg in aggregates.items():
        for t, by in agg["types"].items():
            for c in CRITERIA:
                s, scope = by[c], f"{t}/{c}"
                add(grouping, exp, scope, "components_matched_of_expected", s["matched"], s["expected"])
                add(grouping, exp, scope, "endpoint_accuracy_given_matched", s["endpoints_correct"], s["endpoints_in_matched"])
                add(grouping, exp, scope, "endpoint_accuracy_all_expected", s["endpoints_correct"], s["endpoints_expected"])
                add(grouping, exp, scope, "both_endpoints_given_matched", s["both_correct"], s["matched"])
                add(grouping, exp, scope, "both_endpoints_all_expected", s["both_correct"], s["expected"])
                add(grouping, exp, scope, "endpoint_precision", s["tp"], s["endpoints_predicted"])
                add(grouping, exp, scope, "endpoint_recall", s["tp"], s["endpoints_expected"])
                rows.append({"grouping": grouping, "experiment": exp, "scope": scope, "metric": "endpoint_f1",
                             "numerator": "", "denominator": "", "value": s["f1"]})
                add(grouping, exp, scope, "unmatched_predictions_of_predicted", s["unmatched_predictions"], s["predicted"])
                add(grouping, exp, scope, "missed_of_expected", s["missed"], s["expected"])
        for k, v in agg["circuit"].items():
            if k != "photos":
                add(grouping, exp, "circuit", k, v, "" if k.startswith("conflicts") else agg["circuit"]["photos"])
        den_of = {"anchors_exact": "anchors_expected", "anchors_strip": "anchors_expected",
                  "derived_pins_exact": "derived_pins_expected", "derived_pins_strip": "derived_pins_expected"}
        for k, v in agg["mcu"].items():
            if k != "photos":
                add(grouping, exp, "mcu", k, v, agg["mcu"][den_of[k]] if k in den_of else agg["mcu"]["photos"])
    return rows


def pct(num, den, digits=1):
    return "n/a" if not den else f"{100 * num / den:.{digits}f}% ({num}/{den})"


def f3(value):
    return "n/a" if value is None else f"{value:.3f}"


def table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def representative_images(result: dict, experiments: dict[str, Experiment], grouping: str, root: Path) -> dict:
    """A few best, worst and MCU-not-assigned photos per experiment, by strip-level endpoint F1 over all components."""
    picks = {}
    for exp in experiments:
        scored = []
        for r in result["runs"][grouping, exp]:
            sc = r["eval"]["scores"]
            tp = sum(sc[t]["strip"]["endpoints_correct"] for t in TYPES)
            pred = sum(sc[t]["strip"]["endpoints_predicted"] for t in TYPES)
            expected = sum(sc[t]["strip"]["endpoints_expected"] for t in TYPES)
            scored.append((prf(tp, pred, expected)["f1"] or 0.0, r["photo"], r))
        scored.sort(key=lambda x: (-x[0], x[1]))
        directory = experiments[exp].directory

        def ann(stem, directory=directory):
            path = directory / "annotated" / f"{stem}.png"
            return str(path.relative_to(root.resolve()) if path.is_relative_to(root.resolve()) else path)
        picks[exp] = {
            "best": [(s, round(f, 3), ann(s), r["eval"]["reconstruction"]["strip"]) for f, s, r in scored[:2]],
            "worst": [(s, round(f, 3), ann(s)) for f, s, r in scored[-2:]],
            "mcu_not_assigned": [(s, r["mcu"]["status"], ann(s)) for f, s, r in scored if r["mcu"]["status"] != "assigned"],
        }
    return picks


def build_report(gt, issues, regroup, convention, aggregates, experiments, reconciliation, picks, commands,
                 comparison=None, stone=None, groupings=GROUPINGS) -> str:
    L = []
    w = L.append
    names = list(experiments)
    n_changed = sum(1 for v in regroup["per_photo"].values() if v["as_provided"] != v["anchor_consistent"])
    n_photos = len(regroup["per_photo"])
    contacts = {n: sorted({p.report.get("mcu", {}).get("ground_contact", "") for p in experiments[n].photos.values()} - {""})
                for n in names}
    touched = sorted({pin for c in gt.configs.values() for pin in gt_touched(c)} & {"D2", "D3", "GND1", "GND2"})
    unverified = any(i["kind"] == "file_marked_unverified" for i in issues)
    logs = [r["experiment"] for r in reconciliation if "terminal_log" in r]
    w(f"# Final evaluation: {len(names)} experiments on {n_photos} photographs\n")
    w("Generated by `scripts/evaluate_circuits.py` from the saved results. No inference was rerun by the evaluator, and no input, ground "
      "truth or experiment output was modified.\n")
    w("## 1. Read this first\n")
    if n_changed == 0:
        w(f"- **Photo associations.** The ground truth's filename associations are used exactly as written. They are consistent with the "
          f"detector: for every photo whose MCU was assigned, the detected D0/A5 equal the anchors of the configuration the file assigns "
          f"(0 of {n_photos} photos would be regrouped; section 4). No inferred regrouping is applied.")
    else:
        w(f"- **The photo grouping in the ground truth conflicts with the detected MCU anchors for {n_changed} of {n_photos} photos** "
          "(section 4). The ground truth was not changed; both the grouping as provided and an anchor-consistent grouping are evaluated "
          "and labelled.")
    if unverified:
        w("- The ground-truth file still says `status: " + str(gt.meta.get("status")) + "` and `verified: false` for every configuration, with null "
          "resistor values. Levi's confirmation of the associations (and of GND2) was given to us directly; it is not written into the file.")
    w("- **Ground contact.** Configured per experiment: " + "; ".join(f"`{n}` = {'/'.join(contacts[n]) or 'unknown'}" for n in names) +
      f". The ground-truth parts touch {touched} (section 4). A part that reaches an omitted contact blocks validation, so a run that "
      "selects the contact the circuit does not use cannot be validated.")
    w("- Body detection is **not** evaluated. Everything below is about where a component's legs were placed (endpoint matching). "
      "Whether a component's body was found must be judged by looking at the annotated images.")
    w("- Stone's CLI result (its own section below) is the general-rule check only. No independently verified reference lab exists for these circuits, "
      "so **no lab equivalence is claimed**.")
    if logs:
        w(f"- A saved terminal log was reconciled for: {', '.join(logs)}. For the others the original terminal output was not saved, so "
          "their totals are reconciled against reports, netlists and images only.\n")
    else:
        w("- No terminal log was supplied, so totals are reconciled against reports, netlists and images only.\n")

    w("## 2. Method\n")
    w("**Inputs.** Ground truth (`--ground-truth`, default `evaluation/levi/three_circuit_configurations.json`). Predictions: each experiment's `vision-json/*.json` "
      "(loaded with the real `Netlist.from_json`), `report/*.json` and `batch.json`.\n")
    w("**Coordinates.** " + convention["text"] + "\n")
    w("**Electrical strips** are Breadboard-Classifier's `node_of` on printed labels: holes `a`-`e` of one column are one strip, `f`-`j` "
      "another, and each rail is one strip (the installed package models rails as continuous).\n")
    w("**Matching.** Per photo and component type, predicted and expected components are paired one-to-one (Hungarian assignment) to "
      "maximise agreeing endpoints, then pairs. Resistors, wires and unknown-polarity LEDs are unordered, so a pair uses the better of "
      "its two orientations. A pair is allowed only if at least one endpoint agrees under the criterion being scored: `exact` (same hole) "
      "or `strip` (same electrical strip). Each criterion has its own matching. A prediction in no pair is an *unmatched prediction*; an "
      "expected component in no pair is *missed*.\n")
    w("**Metrics** (micro-averaged over photos; every cell shows its denominator):\n")
    w("- *Given matched*: endpoints correct / (2 x matched components). It ignores missed components, so it overstates performance.")
    w("- *Over all expected*: endpoints correct / (2 x expected components). Missed components count as wrong; this is the honest headline.")
    w("- *Precision* = endpoints correct / (2 x predicted); *recall* = endpoints correct / (2 x expected); F1 is their harmonic mean.")
    w("- *Both endpoints*: components whose two endpoints are both correct.\n")
    w("**MCU.** Only the two anchors the ground truth names (D0, A5) are *verified*. The other 26 contacts are *derived*: the CAD pin "
      "order (`metro_mini/phase5/metro_mini_v2_pins.json`) puts each contact a fixed number of columns from the anchors, with USB toward "
      "higher column numbers as the ground truth states. That tests where the board was placed and its orientation, not the pinout "
      "itself, and it depends on the anchors being right. The detector's own predictions are never used as ground truth.\n")
    w("**Complete circuits.** A *general-rule pass* only means Breadboard-Classifier found nothing wrong with what was detected. "
      "*Reconstructed* means every expected component was matched with both endpoints correct and there are no extra predictions. "
      "*Graph-equivalent* means Breadboard-Classifier's `equivalent` treats the predicted components as the ground-truth circuit when both "
      "are given the ground-truth MCU pins (so it isolates the components from the MCU). *Fully correct* needs strip-level reconstruction, "
      "graph equivalence and both MCU anchors correct at strip level.\n")

    w("## 3. Experiments\n")
    w(table(["Experiment", "Resistor conf.", "LED conf.", "Wire conf.", "Ground contact", "Results directory"],
            [[n, experiments[n].thresholds.get("resistor"), experiments[n].thresholds.get("led"), experiments[n].thresholds.get("wire"),
              "/".join(contacts[n]), f"`{experiments[n].directory.name}`"] for n in names]))
    w("\nThresholds are as stated in the task. They are not stored in the saved results; the manifests "
      "`examples/final_circuit_*.json` agree with them. The ground contact is read from each report.\n")

    w("## 4. Ground-truth consistency checks (reported, not corrected)\n")
    w(table(["Check", "Detail"], [[i["kind"], i["detail"].replace("|", "/")] for i in issues]))
    w("\nThe ground-truth parts touch the Metro Mini contacts listed under `mcu_pins_touched_by_parts` (derived from the anchors and the CAD pin order).\n")
    w("### Photo grouping versus detected MCU anchors\n")
    w("`Anchor-consistent config` is a diagnostic only. The results below use the `Config as provided` column.\n")
    rows = []
    for stem, v in sorted(regroup["per_photo"].items(), key=lambda kv: (kv[1]["as_provided"], kv[0])):
        det = next((detected_mcu(experiments[n].photos[stem].report) for n in names if detected_mcu(experiments[n].photos[stem].report)), {})
        status = "/".join(sorted({mcu_status(experiments[n].photos[stem].report) for n in names}))
        a = gt.configs[v["as_provided"]].anchors
        rows.append([stem, v["as_provided"], f"{a['0']}/{a['A5']}", status, f"{det.get('D0', '-')}/{det.get('A5', '-')}",
                     v["anchor_consistent"], v["basis"]])
    w(table(["Photo", "Config as provided", "GT D0/A5", "MCU status", "Detected D0/A5", "Anchor-consistent config", "Basis"], rows))
    w("\n`inherited_from_group` means the photo's MCU was not assigned, so it follows the other photos of its group (the four 15 December "
      "photos were captured consecutively). Notes: " + ("; ".join(regroup["notes"]) or "none") + ".\n")

    section = 5
    for grouping, label in (("as_provided", "confirmed filename associations (the ground-truth file exactly)"),
                            ("anchor_consistent", "grouping consistent with the detected MCU anchors (sensitivity analysis)")):
        if grouping not in groupings:
            continue
        w(f"## {section}. Results: {label}\n")
        section += 1
        for crit, cl in (("strip", "electrical-strip"), ("exact", "exact-hole")):
            w(f"### Components, {cl} criterion\n")
            body = []
            for n in names:
                for t in TYPES + ("all",):
                    s = aggregates[grouping, n]["types"][t][crit]
                    body.append([n, t, s["expected"], s["predicted"], s["matched"], s["unmatched_predictions"], s["missed"],
                                 pct(s["endpoints_correct"], s["endpoints_in_matched"]), pct(s["endpoints_correct"], s["endpoints_expected"]),
                                 pct(s["both_correct"], s["matched"]), pct(s["both_correct"], s["expected"]),
                                 f"{f3(s['precision'])} ({s['tp']}/{s['endpoints_predicted']})",
                                 f"{f3(s['recall'])} ({s['tp']}/{s['endpoints_expected']})", f3(s["f1"])])
            w(table(["Experiment", "Type", "Expected (components)", "Predicted (components)", "Matched", "Unmatched pred.", "Missed",
                     "Endpoint acc. given matched", "Endpoint acc. over all expected", "Both endpoints / matched",
                     "Both endpoints / expected", "Endpoint precision", "Endpoint recall", "Endpoint F1"], body))
            w("")
        w("Duplicate predictions (a repeat of an earlier prediction of the same type with the same two holes; the pipeline already removes these, "
          "so a non-zero count would mean its de-duplication was bypassed):\n")
        w(table(["Experiment", "Resistor", "LED", "Wire"], [[n] + [aggregates[grouping, n]["types"][t]["duplicates_exact"] for t in TYPES] for n in names]))
        w("")
        w("### Complete circuits\n")
        body = []
        for n in names:
            c = aggregates[grouping, n]["circuit"]
            k = c["photos"]
            body.append([n, k, f"{c['exports']}/{k}", f"{c['general_rules_pass']}/{k}", f"{c['problems_found']}/{k}",
                         f"{c['not_validated']}/{k}", c["conflicts_shared_hole"], c["conflicts_identical_endpoints"],
                         c["conflicts_cross_model"], c["conflicts_with_mcu"], f"{c['photos_with_conflicts']}/{k}",
                         f"{c['reconstructed_exact']}/{k}", f"{c['reconstructed_strip']}/{k}", f"{c['graph_equivalent']}/{k}",
                         f"{c['fully_correct']}/{k}", c["general_pass_but_not_reconstructed"]])
        w(table(["Experiment", "Photos", "JSON exported", "General rules pass", "Problems found", "Not validated",
                 "Shared-hole conflicts", "Identical-endpoint conflicts", "Cross-model conflicts", "Conflicts involving MCU",
                 "Photos with a conflict", "Reconstructed (exact)", "Reconstructed (strip)", "Graph-equivalent", "Fully correct",
                 "General pass but not reconstructed"], body))
        w("\nWhy photos were not validated:\n")
        w(table(["Experiment", "Not validated", "Part reaches the ground contact that was not selected", "Part reaches another omitted contact (AREF/USB)",
                 "MCU not assigned"],
                [[n, f"{aggregates[grouping, n]['circuit']['not_validated']}/{aggregates[grouping, n]['circuit']['photos']}",
                  aggregates[grouping, n]["circuit"]["not_validated_unselected_ground"],
                  aggregates[grouping, n]["circuit"]["not_validated_other_omitted_contact"],
                  aggregates[grouping, n]["circuit"]["not_validated_mcu_not_assigned"]] for n in names]))
        w("\nReport status does not depend on the grouping; the reconstruction columns do. A general-rule pass is not a correct circuit: "
          "the last column counts photos that passed the general rules but were not reconstructed. Conflict counts are totals over photos "
          "(denominator: conflicts, not photos).\n")
        w("### MCU localization\n")
        body = []
        for n in names:
            m = aggregates[grouping, n]["mcu"]
            k = m["photos"]
            body.append([n, f"{m['assigned']}/{k}", f"{m['unconfirmed']}/{k}", f"{m['rejected']}/{k}",
                         pct(m["anchors_exact"], m["anchors_expected"]), pct(m["anchors_strip"], m["anchors_expected"]),
                         pct(m["anchors_exact"], m["anchors_in_assigned"]), pct(m["anchors_strip"], m["anchors_in_assigned"]),
                         pct(m["derived_pins_exact"], m["derived_pins_expected"]), pct(m["derived_pins_strip"], m["derived_pins_expected"]),
                         pct(m["derived_pins_strip"], m["derived_pins_in_assigned"])])
        w(table(["Experiment", "Assigned", "Unconfirmed", "Rejected", "D0+A5 exact (all photos)", "D0+A5 strip (all photos)",
                 "D0+A5 exact (assigned only)", "D0+A5 strip (assigned only)", "Derived pins exact (all)",
                 "Derived pins strip (all)", "Derived pins strip (assigned only)"], body))
        w("\n'All photos' counts a photo with no assigned MCU as wrong; 'assigned only' excludes it. Anchors: 2 per photo. Derived pins: 26 per photo.\n")

    if len(groupings) > 1:
        w(f"## {section}. Reading the two groupings together\n")
        section += 1
        w("Where the two groupings differ, the `as_provided` scores partly measure the labelling, not the models; `anchor_consistent` "
          "compares each photo with the configuration its MCU anchors indicate.\n")

    if comparison:
        a, b = comparison["a"], comparison["b"]
        ca, cb = aggregates["as_provided", a], aggregates["as_provided", b]
        w(f"## {section}. Ground contact comparison: `{a}` ({'/'.join(contacts[a])}) versus `{b}` ({'/'.join(contacts[b])})\n")
        section += 1
        w(f"The two runs use the same checkpoints, thresholds and photographs; the manifests differ only in `ground_contact`. Components "
          f"identical in **{comparison['components_identical_photos']}/{comparison['photos']}** photos, MCU contacts identical in "
          f"**{comparison['mcu_identical_photos']}/{comparison['photos']}**, validation status changed in "
          f"**{comparison['status_changed_photos']}/{comparison['photos']}**. Anything that differs below therefore comes from the "
          "contact selection (which MCU contacts are exported, and which parts block validation), not from detection.\n")
        rows = []
        for label, key in (("Components predicted (R+L+W)", None), ("Endpoint accuracy over all expected, strip", "endpoint_accuracy_all_expected"),
                           ("Endpoint F1, strip", "f1"), ("Endpoint accuracy over all expected, exact", "endpoint_accuracy_all_expected_exact"),
                           ("Endpoint F1, exact", "f1_exact")):
            def value(agg):
                strip, exact = agg["types"]["all"]["strip"], agg["types"]["all"]["exact"]
                if key is None:
                    return str(strip["predicted"])
                if key == "f1":
                    return f3(strip["f1"])
                if key == "f1_exact":
                    return f3(exact["f1"])
                if key == "endpoint_accuracy_all_expected_exact":
                    return pct(exact["endpoints_correct"], exact["endpoints_expected"])
                return pct(strip["endpoints_correct"], strip["endpoints_expected"])
            rows.append([label, value(ca), value(cb)])
        for label, k in (("MCU anchors D0+A5, strip, assigned photos", "anchors_strip"), ("MCU assigned", "assigned")):
            m = (lambda agg: pct(agg["mcu"][k], agg["mcu"]["anchors_in_assigned"]) if k == "anchors_strip"
                 else f"{agg['mcu'][k]}/{agg['mcu']['photos']}")
            rows.append([label, m(ca), m(cb)])
        for label, k in (("JSON exported", "exports"), ("General rules pass", "general_rules_pass"), ("Problems found", "problems_found"),
                         ("Not validated", "not_validated"), ("Not validated: part reaches the unselected ground contact", "not_validated_unselected_ground"),
                         ("Not validated: part reaches another omitted contact", "not_validated_other_omitted_contact"),
                         ("Not validated: MCU not assigned", "not_validated_mcu_not_assigned"),
                         ("Photos with a conflict", "photos_with_conflicts"), ("Reconstructed (strip)", "reconstructed_strip"),
                         ("Reconstructed (exact)", "reconstructed_exact"), ("Graph-equivalent", "graph_equivalent"),
                         ("Fully correct", "fully_correct")):
            rows.append([label, f"{ca['circuit'][k]}/{ca['circuit']['photos']}", f"{cb['circuit'][k]}/{cb['circuit']['photos']}"])
        for label, k in (("Conflicts (total)", "conflicts_total"), ("Shared-hole conflicts", "conflicts_shared_hole"),
                         ("Cross-model conflicts", "conflicts_cross_model"), ("Conflicts involving the MCU", "conflicts_with_mcu")):
            rows.append([label + " (count, not photos)", ca["circuit"][k], cb["circuit"][k]])
        w(table(["Metric", f"{a}", f"{b}"], rows))
        gs = comparison["ground_strip_endpoints"]
        w("\nEndpoints on each ground contact's strip, over all 13 photos (strips from the ground-truth anchors, not the detector):\n")
        w(table(["Run", "Expected on GND1 strip", "Predicted on GND1 strip", "Expected on GND2 strip", "Predicted on GND2 strip"],
                [[n, gs[n].get("expected_GND1", 0), gs[n].get("predicted_GND1", 0), gs[n].get("expected_GND2", 0), gs[n].get("predicted_GND2", 0)]
                 for n in (a, b)]))
        w("\nThe ground truth has no part on the GND1 strip, so a prediction there is a localisation error (compare the wire rows in "
          "`per_component.csv`). It is why a run can stay `not_validated` after the correct contact is selected.\n")
        w("Per photo (validation status and why):\n")
        w(table(["Photo", "Config", "Components identical", f"{a} status", f"{b} status", f"{a} reason", f"{b} reason",
                 "Exported MCU pins (a/b)"],
                [[r["photo"][4:], r["config"], "yes" if r["components_identical"] else "**NO**", r["status_a"], r["status_b"],
                  r["reason_a"] or "-", r["reason_b"] or "-", f"{r['exported_pins_a']}/{r['exported_pins_b']}"] for r in comparison["rows"]]))
        w("")

    if stone:
        w(f"## {section}. Stone's CLI on the saved netlists (general rules only)\n")
        section += 1
        w("`python -m breadboard check <vision-json> --json` was run on every exported netlist, with **no `--lab`**. This is the general-rule "
          "check: exit status 0 means no findings, 1 means at least one. It does not compare the circuit with an intended lab, and "
          "the only lab in the repository (`examples/circuit_lab.json`, a different blink circuit) is not a reference for these circuits. "
          "So a clean result is **not** evidence that the circuit is correct, and no lab equivalence is claimed.\n")
        body = []
        for n in names:
            rows = stone.get(n, [])
            if rows:
                k = len(rows)
                body.append([n, k, f"{sum(r['readable'] for r in rows)}/{k}", f"{sum(r['exit_code'] == 0 for r in rows)}/{k}",
                             f"{sum(r['exit_code'] == 1 for r in rows)}/{k}", sum(r["findings"] or 0 for r in rows),
                             f"{sum(r['exit_code'] not in (0, 1) for r in rows)}/{k}"])
        w(table(["Experiment", "Netlists", "CLI output parsed", "Exit 0 (no findings)", "Exit 1 (findings)", "Findings (total)", "CLI errors"], body))
        w("\nThe pipeline's status also counts hole conflicts between detections and refuses to validate when a part reaches an omitted "
          "contact; the CLI knows neither, so the two need not agree. `problems_found` can pass the CLI when its only problems are conflicts, "
          "and `not_validated` can pass the CLI because the CLI never sees the blocking problem.\n")
        w(table(["Experiment", "Pipeline: pass", "CLI exit 0 on those", "Pipeline: problems", "CLI exit 1 on those",
                 "Pipeline: not validated", "CLI exit 0 on those", "CLI exit 1 on those"],
                [[n] + stone_vs_pipeline(stone[n]) for n in names if stone.get(n)]))
        w("")

    w(f"## {section}. Reconciliation of prediction totals\n")
    section += 1
    w(table(["Experiment", "Photos", "Netlist totals (R/L/W)", "Report totals (R/L/W)", "MCU in netlists / reports", "Annotated images",
             "Terminal log: printed total / reports total", "Agree"],
            [[r["experiment"], r["photos"], "/".join(str(r["netlist_totals"][t]) for t in TYPES),
              "/".join(str(r["report_totals"][t]) for t in TYPES), f"{r['mcu_in_netlists']}/{r['mcu_in_reports']}",
              r["annotated_images"],
              (f"{r['terminal_log']['printed_total']}/{r['terminal_log']['reports_total']} ({r['terminal_log']['lines']} lines)"
               if "terminal_log" in r else "no log saved"),
              "yes" if r["agree"] else "**NO**"] for r in reconciliation]))
    totals = ", ".join(f"{r['experiment']} = {sum(int(l.rsplit(': ', 1)[1].split()[0]) for l in r['terminal_lines'])}" for r in reconciliation)
    w("\nThe terminal prints one line per photo, `Circuit for <image>: N components`, N including the MCU. Reconstructed from the saved "
      f"reports, the per-experiment sums of N are: {totals}. Every line is in `summary.json` under `reconciliation`. Where a log was "
      "supplied, each photo's printed count was compared with its report.\n")

    w(f"## {section}. Representative annotated images for the appendix\n")
    section += 1
    w("Chosen by strip-level endpoint F1 over all components, with the confirmed `as_provided` grouping: the two best-scoring and two worst-scoring photos per experiment, plus every photo whose MCU was not assigned. 'Best' is relative: no photo is fully reconstructed, so none is a clean success. Paths are relative to the repository root. Inspect them by eye, which is also the only way to judge component-body detection.\n")
    for n in names:
        w(f"**{n}**\n")
        for s, f, path, rec in picks[n]["best"]:
            w(f"- Best-scoring: `{path}` (F1 {f}; fully reconstructed at strip level: {'yes' if rec else 'no'})")
        for s, f, path in picks[n]["worst"]:
            w(f"- Worst-scoring: `{path}` (F1 {f})")
        for s, st, path in picks[n]["mcu_not_assigned"]:
            w(f"- MCU {st}: `{path}`")
        w("")

    w(f"## {section}. Limitations\n")
    section += 1
    for line in [
        "13 photographs of 3 circuits, taken in one session with one camera. Nothing here is a general accuracy estimate.",
        "The photo associations and the ground contact come from Levi's direct confirmation; the ground-truth file itself still says "
        "`verified: false` and has no resistor values." if unverified else "The ground truth is marked verified.",
        "Endpoint matching is not component-body detection. Manual visual evaluation of the annotated images is still needed for that.",
        "Hole-level scores are sensitive to one-column errors (about 16 canonical pixels per hole); the strip criterion is the electrically meaningful one.",
        "Resistor values are not in the ground truth, so they are not evaluated. LED polarity is unknown by design and not evaluated.",
        "The derived MCU pins depend on the anchors and the CAD pin order, and cannot detect an error in either.",
        "The graph-equivalence check uses ground-truth MCU pins, so it isolates the detected components from the MCU.",
        "Confidence thresholds come from the task description; they are not recorded in the saved outputs.",
        "The experiments run the same models on the same photos, so they are not independent samples; `balanced` and `gnd2` have identical detections by construction.",
        "No independently verified reference lab exists, so nothing here shows equivalence to a lab; the CLI check is general rules only.",
    ]:
        w(f"- {line}")
    w(f"\n## {section}. Reproduce\n")
    w("```bash\n" + commands + "\n```")
    return "\n".join(L) + "\n"


def _clean(o):
    if isinstance(o, dict):
        return {(" / ".join(k) if isinstance(k, tuple) else str(k)): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def run(args) -> dict:
    root = Path(args.root).resolve()
    coords = Coordinates()
    if not (root / args.ground_truth).exists():
        raise SystemExit(f"ground truth not found: {root / args.ground_truth}")
    missing = [spec for spec in args.experiment if not (root / spec.split("=", 1)[1] / "batch.json").exists()]
    if missing:
        raise SystemExit("these experiments have no batch.json (their inference outputs are not in this checkout; supply them or "
                         "pass --experiment NAME=DIR only for the runs you have): " + ", ".join(missing))
    gt = load_ground_truth(root / args.ground_truth)
    experiments = {}
    for spec in args.experiment:
        name, directory = spec.split("=", 1)
        experiments[name] = load_experiment(name, root / directory, DEFAULT_EXPERIMENTS.get(name, (None, {}))[1], coords)
    out_dir = root / args.output
    for e in experiments.values():
        if out_dir.resolve() == e.directory.resolve() or e.directory.resolve() in out_dir.resolve().parents:
            raise SystemExit(f"refusing to write into an experiment directory: {out_dir}")
    if (out_dir / "evaluation_report.md").exists() and not getattr(args, "overwrite", False):
        raise SystemExit(f"{out_dir} already holds an evaluation; choose another --output or pass --overwrite")
    out_dir.mkdir(parents=True, exist_ok=True)

    groupings = GROUPINGS if getattr(args, "sensitivity_regrouping", False) else ("as_provided",)
    logs = {}
    for spec in getattr(args, "terminal_log", None) or []:
        name, file = spec.split("=", 1)
        logs[name] = Path(file) if Path(file).is_absolute() else root / file
    issues = gt_issues(gt, root / args.photos)
    result = evaluate_all(gt, list(experiments.values()), groupings)
    aggregates = {key: aggregate(rows) for key, rows in result["runs"].items()}
    reconciliation = reconcile(list(experiments.values()), logs)
    comparison = None
    pair = getattr(args, "compare", None) or (DEFAULT_COMPARISON if all(n in experiments for n in DEFAULT_COMPARISON) else None)
    if pair:
        a, b = (pair.split("=", 1) if isinstance(pair, str) else pair)
        comparison = compare_experiments(experiments[a], experiments[b], result)
        comparison["ground_strip_endpoints"] = ground_strip_endpoints([experiments[a], experiments[b]], gt, result)
    stone = None
    if getattr(args, "run_stone_cli", False):
        stone = stone_cli_check(list(experiments.values()), root)
        for name, rows in stone.items():
            status = {r["photo"]: r["circuit"]["report_status"] for r in result["runs"]["as_provided", name]}
            for row in rows:
                row["pipeline_status"] = status.get(row["photo"], "")
    check = verify_report_conventions(list(experiments.values()), coords)
    convention = {"text": (
        "The ground truth uses the breadboard's printed labels; the exported netlists use `physical_holes.py`, the same holes turned 180 "
        "degrees (row letter reversed, column `n` becomes `64 - n`, rails unchanged). Both are converted to the printed labels **by hole "
        "position** (`Coordinates` looks each exported hole's pixel position up in Breadboard-Classifier's template), never by comparing "
        f"strings, so `d4` in one convention and `d4` in the other are different holes. The conversion was checked against the MCU "
        f"reports, which carry both names for every contact: {check['pins_checked']} contacts checked, {check['disagreements']} "
        "disagreements. The detector's printed anchors (`d4`/`h4`, `d23`/`h23`, `d42`/`h42`) also have exactly the form the ground truth uses.")}
    picks = representative_images(result, experiments, "as_provided", root)
    commands = ("# inference for the gnd2 run (the only run whose terminal output was saved); needs the checkpoints in checkpoints/\n"
                'uv run --offline python inference.py --circuit examples/final_circuit_gnd2.json --input-space raw -o results_final_gnd2 "evaluation/levi/Arduino pics" '
                "2>&1 | tee results_final_gnd2/terminal_output.log   # exits 1 when any circuit has problems; that is expected\n"
                "# evaluation of all experiments (the exact options used are in summary.json)\n"
                "uv run --offline python scripts/evaluate_circuits.py --run-stone-cli --terminal-log gnd2=results_final_gnd2/terminal_output.log "
                "--output evaluation/final_metrics_corrected\n"
                "uv run --offline python -m unittest tests.test_evaluate_circuits -v")

    write_csv(out_dir / "per_image.csv", per_image_rows(result))
    write_csv(out_dir / "per_component.csv", per_component_rows(result, gt, experiments))
    write_csv(out_dir / "mcu_evaluation.csv", mcu_rows(result))
    write_csv(out_dir / "summary.csv", summary_rows(aggregates))
    if stone:
        write_csv(out_dir / "stone_cli_check.csv", [r for rows in stone.values() for r in rows])
    summary = {
        "experiments": {n: {"directory": str(e.directory), "thresholds": e.thresholds, "photos": len(e.photos)} for n, e in experiments.items()},
        "aggregates": {f"{g}/{n}": a for (g, n), a in aggregates.items()},
        "regrouping": result["regrouping"], "ground_truth_issues": issues, "coordinate_conversion": check,
        "reconciliation": reconciliation, "representative_images": picks, "comparison": comparison, "stone_cli": stone,
    }
    (out_dir / "summary.json").write_text(json.dumps(_clean(summary), indent=2))
    (out_dir / "evaluation_report.md").write_text(
        build_report(gt, issues, result["regrouping"], convention, aggregates, experiments, reconciliation, picks, commands,
                     comparison, stone, groupings))
    return {"result": result, "aggregates": aggregates, "reconciliation": reconciliation, "out_dir": out_dir, "issues": issues}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--root", default=str(REPO), help="repository root that the other paths are relative to")
    parser.add_argument("--ground-truth", default="evaluation/levi/three_circuit_configurations.json")
    parser.add_argument("--photos", default="evaluation/levi/Arduino pics")
    parser.add_argument("--experiment", action="append", metavar="NAME=DIR",
                        help="an experiment's results directory (the one holding batch.json); repeatable")
    parser.add_argument("--output", default="evaluation/final_metrics_corrected",
                        help="never written over an existing evaluation unless --overwrite is given")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--terminal-log", action="append", metavar="NAME=FILE",
                        help="a saved terminal log of a run; each photo's printed component count is checked against its report")
    parser.add_argument("--compare", metavar="A=B", help=f"two experiments that differ in one setting (default {'='.join(DEFAULT_COMPARISON)})")
    parser.add_argument("--run-stone-cli", action="store_true",
                        help="also run `python -m breadboard check --json` (no lab) on every exported netlist")
    parser.add_argument("--sensitivity-regrouping", action="store_true",
                        help="also evaluate a grouping inferred from the detected MCU anchors (for an unconfirmed ground truth)")
    args = parser.parse_args(argv)
    if not args.experiment:
        args.experiment = [f"{n}={d}" for n, (d, _) in DEFAULT_EXPERIMENTS.items()]
    done = run(args)
    print(f"wrote {done['out_dir']}")
    for r in done["reconciliation"]:
        print(f"{r['experiment']}: netlists R/L/W = {r['netlist_totals']}, reports = {r['report_totals']}, agree = {r['agree']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
