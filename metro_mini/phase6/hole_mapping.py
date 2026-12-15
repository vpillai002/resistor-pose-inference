"""Which breadboard hole is each Metro Mini pin in?

    from metro_mini.phase6.hole_mapping import HoleMapper
    r = HoleMapper().map_photo(photo_rgb)          # or map_photo(photo_rgb, photo_to_canonical) with a saved Phase 3 result
    r.status                                       # "assigned", or "rejected"; see r.reasons
    r.pins["D13"]                                  # {"hole": "h40", "strip": "f-j 40", ...}; empty unless assigned

Hole names are the ones printed on the breadboard (= breadboard.rectify.template_holes()). The repository's
physical_holes.py uses a different convention, so its name for the same hole is given separately and never mixed in.

Phase 5 runs unchanged and supplies the insertion points. Two assignments are made from them:
  nearest   each pin takes the closest of the 630 holes, on its own
  board     the 28 pins move together: the best of all placements a Metro Mini can physically have
A result is released only if every safeguard passes; a photo is never forced to an answer.
"""
from dataclasses import dataclass, field

import numpy as np

from ..phase5.geometry import PITCH, ROWS_Y, centred
from ..phase5.pin_projection import PIN_IDS, PIN_MM, PinLocator
from breadboard.rectify import rectify

COLUMNS = 63
LETTER = dict(zip(ROWS_Y, "abcdefghij"))
# grid steps (x, y): x = 0 is column 63, y = 0 is row a, y = 5 and 6 are the centre channel
HOLES = np.array([(x, y) for y in ROWS_Y for x in range(COLUMNS)])
STEPS = np.round(centred(PIN_MM) / PITCH * 2).astype(int)  # pin positions about the board centre, in half pitches

# Limits. The first two come from the development photos (worst seen: 0.41 mm, 0.15 mm, 0.4 degrees).
MAX_PIN_OFFSET_MM = PITCH / 4       # no pin may be more than halfway to the point where the next hole is as close
MAX_BREADBOARD_RMS_MM = 0.20        # the camera model must explain the breadboard's own holes
MAX_ANGLE_DEG = 1.5


def name(x: int, y: int) -> str:
    return f"{LETTER[y]}{COLUMNS - x}"


def repository_name(hole: str) -> str:
    """The name physical_holes.py gives to the same physical hole (rotated 180 degrees from the print)."""
    return f"{'jihgfedcba'['abcdefghij'.index(hole[0])]}{64 - int(hole[1:])}"


def strip(hole: str) -> str:
    """The five connected holes this hole belongs to."""
    return f"{'a-e' if hole[0] in 'abcde' else 'f-j'} {hole[1:]}"


def assign_nearest(points_mm) -> tuple[list[str], np.ndarray]:
    d = np.linalg.norm(np.asarray(points_mm)[:, None] - HOLES * PITCH, axis=2)
    i = d.argmin(axis=1)
    return [name(*HOLES[k]) for k in i], d[np.arange(len(i)), i]


def _placements():
    """Every way a Metro Mini fits: both directions along the board, rows 6 steps apart on opposite sides of the channel."""
    out = []
    for sign in (1, -1):
        rel = (sign * STEPS + [13, 6]) // 2  # 0..13 along, 0..6 across
        for y in (y for y in LETTER if y + 6 in LETTER):
            for x in range(COLUMNS - 13):
                out.append(rel + [x, y])
    return np.array(out)


PLACEMENTS = _placements()


def assign_board(points_mm) -> tuple[list[str], np.ndarray, float]:
    """Best whole-board placement, each pin's distance to its hole, and how much worse (mm) the runner-up is."""
    d = np.linalg.norm(PLACEMENTS * PITCH - np.asarray(points_mm), axis=2)
    cost = np.sqrt((d ** 2).mean(axis=1))
    best, second = np.argsort(cost)[:2]
    return [name(*p) for p in PLACEMENTS[best]], d[best], float(cost[second] - cost[best])


@dataclass
class HoleResult:
    status: str
    reasons: list = field(default_factory=list)
    pins: dict = field(default_factory=dict)
    candidate: dict = field(default_factory=dict)  # pin -> hole before the safeguards: diagnosis only, never an answer
    nearest: dict = field(default_factory=dict)
    checks: dict = field(default_factory=dict)
    located: object = None


class HoleMapper:
    def __init__(self, locator: PinLocator | None = None):
        self.locator = locator or PinLocator()

    def map_photo(self, photo: np.ndarray, photo_to_canonical: np.ndarray | None = None) -> HoleResult:
        if photo_to_canonical is None:
            board = rectify(photo)
            if board is None or not board.ok:
                return HoleResult("rejected", ["breadboard not found, or its numbering direction is uncertain"])
            photo_to_canonical = board.photo_to_canonical
        return self.map_located(self.locator.locate(photo, photo_to_canonical))

    def map_located(self, located) -> HoleResult:
        r = HoleResult("rejected", located=located)
        seen = {n: m.insertion_mm for n, m in located.methods.items() if m.insertion_mm is not None}
        if located.status != "confirmed":
            r.reasons.append(f"pins not confirmed ({located.status})")
        if not seen:
            return r
        points = np.array([located.insertion_mm[p] for p in PIN_IDS]) if located.status == "confirmed" else np.mean(list(seen.values()), axis=0)
        holes, offset, margin = assign_board(points)
        nearest, _ = assign_nearest(points)
        angle = max(abs((np.degrees(m.pose[2]) + 90) % 180 - 90) for m in located.methods.values() if m.pose is not None)
        rms = located.board_rms_px / located.px_per_mm
        r.candidate, r.nearest = dict(zip(PIN_IDS, holes)), dict(zip(PIN_IDS, nearest))
        r.checks = {"worst_pin_offset_mm": round(float(offset.max()), 3), "breadboard_rms_mm": round(rms, 3), "angle_deg": round(float(angle), 2),
                    "runner_up_margin_mm": round(margin, 2), "nearest_agrees": nearest == holes, "nearest_duplicates": len(nearest) - len(set(nearest)),
                    "methods_agree": len({tuple(assign_board(p)[0]) for p in seen.values()}) == 1}
        c = r.checks
        r.reasons += [text for bad, text in (
            (offset.max() > MAX_PIN_OFFSET_MM, f"pins up to {offset.max():.2f} mm from their holes (limit {MAX_PIN_OFFSET_MM:.2f})"),
            (rms > MAX_BREADBOARD_RMS_MM, f"camera model does not fit this photo: breadboard holes {rms:.2f} mm off (limit {MAX_BREADBOARD_RMS_MM:.2f})"),
            (angle > MAX_ANGLE_DEG, f"board turned {angle:.1f} degrees from the hole rows"),
            (c["nearest_duplicates"] > 0, "two pins fall on the same hole"),
            (not c["nearest_agrees"], "individual pins and the whole board point to different holes"),
            (not c["methods_agree"], "SIFT and ORB give different holes")) if bad]
        if not r.reasons:
            r.status = "assigned"
            r.pins = {p: {"hole": h, "strip": strip(h), "physical_holes_py_name": repository_name(h), "offset_mm": round(float(o), 3)} for p, h, o in zip(PIN_IDS, holes, offset)}
        return r
