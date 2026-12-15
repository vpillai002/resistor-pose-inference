"""Where is every Metro Mini header pin in this photo?

    from metro_mini.phase5.pin_projection import PinLocator
    result = PinLocator().locate(photo_rgb, photo_to_canonical)     # homography from Phase 3
    result.status                      # "confirmed", or why not
    result.visible_px["A0"]            # solder joint as seen in the photo
    result.insertion_px["A0"]          # where that pin meets the breadboard face, hidden under the board
    result.insertion_mm["A0"]          # the same point in breadboard mm

The frozen Phase 4 detectors run unchanged. Two projections are computed for each method:
  flat    the detector's own homography applied to the pin reference: visible positions only, no height
  seated  a level board at the calibrated height, fitted to the same RANSAC inliers: visible AND insertion positions
A result is confirmed only if both methods accept the photo and place every pin within MAX_DISAGREEMENT_MM.
No breadboard hole is assigned or named here (Phase 6).
"""
import json
from dataclasses import dataclass, field

import cv2
import numpy as np

from .geometry import WORKSPACE, Camera, centred, find_holes, fit_seated_board, place, transform
from ..phase4.mcu_detect import Detector, hires

REFERENCE = json.loads((WORKSPACE / "phase5" / "metro_mini_v2_pins.json").read_text())
PIN_IDS = [p["id"] for p in REFERENCE["pins"]]
PIN_MM = np.array([p["cad_mm"] for p in REFERENCE["pins"]])
PIN_MASTER = np.array([p["master_px"] for p in REFERENCE["pins"]])
MASTER_TO_CAD = np.linalg.inv(np.array(REFERENCE["master"]["cad_mm_to_master_px"]))
MAX_DISAGREEMENT_MM = 0.5  # a fifth of the pin pitch


@dataclass
class MethodResult:
    accepted: bool
    reasons: list
    flat_px: np.ndarray | None = None       # (28, 2) original-photo px
    visible_px: np.ndarray | None = None
    insertion_px: np.ndarray | None = None
    insertion_mm: np.ndarray | None = None
    pose: np.ndarray | None = None
    fit_error_mm: float | None = None


@dataclass
class PinResult:
    status: str
    methods: dict = field(default_factory=dict)
    disagreement_mm: float | None = None
    visible_px: dict = field(default_factory=dict)
    insertion_px: dict = field(default_factory=dict)
    insertion_mm: dict = field(default_factory=dict)
    px_per_mm: float | None = None
    board_rms_px: float | None = None
    photo_to_mm: np.ndarray | None = None   # flat map of the breadboard face


class PinLocator:
    def __init__(self, camera: Camera | None = None, height_mm: float | None = None):
        self.detectors = {"sift": Detector("sift", "x2"), "orb": Detector("orb", "original")}
        self.camera = camera or Camera.load()
        if height_mm is None:
            height_mm = json.loads((WORKSPACE / "phase5" / "calibration.json").read_text())["seated_height_mm"]
        self.height = height_mm

    def detect(self, photo, photo_to_canonical) -> dict:
        """Phase 4 detections with everything expressed in original-photo pixels: name -> (detection, H, inliers)."""
        out = {}
        for name, image, to_photo in (("sift", hires(photo, photo_to_canonical, 2), np.linalg.inv(np.diag([2, 2, 1.0]) @ photo_to_canonical)),
                                      ("orb", photo, np.eye(3))):
            out[name] = self.detectors[name].detect(image), to_photo
        return out

    def locate(self, photo: np.ndarray, photo_to_canonical: np.ndarray) -> PinResult:
        detections = self.detect(photo, photo_to_canonical)
        methods = {n: MethodResult(d.accepted, list(d.reasons)) for n, (d, _) in detections.items()}
        result = PinResult("", methods)
        accepted = [n for n in methods if methods[n].accepted]
        if not accepted:
            result.status = "rejected: neither method accepted the photo"
            return result

        d, to_photo = detections[accepted[-1]]
        holes = find_holes(photo, photo_to_canonical, transform(transform(d.corners, to_photo), photo_to_canonical))
        if holes is None:
            result.status = "rejected: breadboard holes could not be measured"
            return result
        mm, px = holes
        rvec, tvec, result.board_rms_px = self.camera.board_pose(mm, px)
        photo_to_mm = result.photo_to_mm = np.linalg.inv(cv2.findHomography(mm, px)[0])

        for n in accepted:
            (d, to_photo), m = detections[n], methods[n]
            m.flat_px = transform(PIN_MASTER, to_photo @ d.homography)
            cad = transform(d.reference_points[d.inlier_mask], MASTER_TO_CAD)
            seen = transform(d.photo_points[d.inlier_mask], to_photo)
            A, _ = cv2.estimateAffinePartial2D(np.float32(centred(cad)), np.float32(transform(seen, photo_to_mm)))
            m.pose, _, residual = fit_seated_board(self.camera, rvec, tvec, cad, seen, [*A[:, 2], np.arctan2(A[1, 0], A[0, 0])], self.height)
            m.fit_error_mm = float(np.median(np.linalg.norm(residual, axis=1)))
            self._project(m, rvec, tvec)
        row = methods[accepted[0]].visible_px[:14]
        result.px_per_mm = float(np.linalg.norm(row[-1] - row[0]) / (13 * 2.54))

        if len(accepted) < 2:
            other = next(n for n in methods if n not in accepted)
            result.status = f"unconfirmed: only {accepted[0]} accepted ({other}: {', '.join(methods[other].reasons)})"
            return result
        a, b = methods["sift"], methods["orb"]
        result.disagreement_mm = float(np.linalg.norm(a.insertion_mm - b.insertion_mm, axis=1).max())
        if result.disagreement_mm > MAX_DISAGREEMENT_MM:
            result.status = f"unconfirmed: the methods disagree by {result.disagreement_mm:.2f} mm"
            return result
        result.status = "confirmed"
        both = MethodResult(True, [], pose=np.array([*(a.pose[:2] + b.pose[:2]) / 2, a.pose[2] + ((b.pose[2] - a.pose[2] + np.pi) % (2 * np.pi) - np.pi) / 2]))
        self._project(both, rvec, tvec)
        for name in ("visible_px", "insertion_px", "insertion_mm"):
            setattr(result, name, dict(zip(PIN_IDS, getattr(both, name))))
        return result

    def _project(self, m: MethodResult, rvec, tvec) -> None:
        m.visible_px = self.camera.project(place(PIN_MM, m.pose, self.height), rvec, tvec)
        below = place(PIN_MM, m.pose, 0.0)
        m.insertion_px, m.insertion_mm = self.camera.project(below, rvec, tvec), below[:, :2]
