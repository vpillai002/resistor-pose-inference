"""Camera, breadboard and Metro Mini geometry. No detector code here: Phase 4's is imported unchanged.

Frames (mm)
  breadboard  X to canonical right, Y to canonical down, Z = 0 on the breadboard face, height ABOVE it is -Z.
              Built from the regular 2.54 mm hole grid. Hole names are deliberately not used anywhere in Phase 5.
  board CAD   see metro_mini_v2_pins.json; (x, y) on the Metro Mini's top surface
"""
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

WORKSPACE = Path(__file__).resolve().parents[1]
PITCH = 2.54
COLUMNS, ROWS_Y = 63, [0, 1, 2, 3, 4, 7, 8, 9, 10, 11]  # rows in pitches; the centre channel is 3 pitches wide
# where that grid sits in Phase 3's canonical picture (pixels): first and last column, first and last row
CANONICAL_X, CANONICAL_Y = (23.988, 999.226), (82.4, 257.6)


def grid_mm() -> np.ndarray:
    return np.array([[c * PITCH, r * PITCH] for r in ROWS_Y for c in range(COLUMNS)], float)


def grid_canonical() -> np.ndarray:
    g = grid_mm()
    x = CANONICAL_X[0] + g[:, 0] / g[:, 0].max() * (CANONICAL_X[1] - CANONICAL_X[0])
    y = CANONICAL_Y[0] + g[:, 1] / g[:, 1].max() * (CANONICAL_Y[1] - CANONICAL_Y[0])
    return np.column_stack([x, y])


def transform(points, H) -> np.ndarray:
    return cv2.perspectiveTransform(np.float64(points).reshape(-1, 1, 2), np.float64(H)).reshape(-1, 2)


def find_holes(photo: np.ndarray, photo_to_canonical: np.ndarray, avoid: np.ndarray | None):
    """Measured breadboard hole centres. Returns (grid mm, photo px) for the holes that agree with one plane.

    avoid: a canonical polygon (the Metro Mini) whose surroundings are skipped.
    """
    k = 4
    to_view = np.diag([k, k, 1.0]) @ photo_to_canonical
    view = cv2.cvtColor(cv2.warpPerspective(photo, to_view, (1024 * k, 340 * k)), cv2.COLOR_RGB2GRAY).astype(np.float32)
    view = cv2.GaussianBlur(view, (0, 0), 1.5)
    mm, canonical = grid_mm(), grid_canonical()
    half, keep, found = 26, [], []
    for i, (x, y) in enumerate(canonical):
        if avoid is not None and cv2.pointPolygonTest(np.float32(avoid), (float(x), float(y)), True) > -14:
            continue
        cx, cy = round(x * k), round(y * k)
        p = view[cy - half:cy + half + 1, cx - half:cx + half + 1]
        if p.shape != (2 * half + 1, 2 * half + 1):
            continue
        light, dark = np.percentile(p, 75), p.min()
        if light - dark < 25:
            continue
        w = np.clip((light + dark) / 2 - p, 0, None)
        n, labels, stats, _ = cv2.connectedComponentsWithStats((w > 0).astype(np.uint8))
        if n < 2:
            continue
        j = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        x0, y0, bw, bh, area = stats[j]
        if not 60 < area < 1200 or x0 == 0 or y0 == 0 or x0 + bw == p.shape[1] or y0 + bh == p.shape[0]:
            continue
        w = np.where(labels == j, w, 0)
        yy, xx = np.mgrid[:p.shape[0], :p.shape[1]]
        keep.append(i)
        found.append([(cx - half + (w * xx).sum() / w.sum()) / k, (cy - half + (w * yy).sum() / w.sum()) / k])
    if len(keep) < 60:
        return None
    keep, px = np.array(keep), transform(found, np.linalg.inv(photo_to_canonical))
    cv2.setRNGSeed(0)
    H, inliers = cv2.findHomography(mm[keep], px, cv2.RANSAC, 6.0, maxIters=5000)
    good = inliers.ravel().astype(bool)
    return mm[keep][good], px[good]


@dataclass(frozen=True)
class Camera:
    K: np.ndarray
    dist: np.ndarray

    @staticmethod
    def load() -> "Camera":
        c = json.loads((WORKSPACE / "phase5" / "calibration.json").read_text())
        return Camera(np.array(c["K"]), np.array(c["distortion"]))

    def project(self, xyz, rvec, tvec) -> np.ndarray:
        return cv2.projectPoints(np.float64(xyz).reshape(-1, 1, 3), rvec, tvec, self.K, self.dist)[0].reshape(-1, 2)

    def board_pose(self, mm: np.ndarray, px: np.ndarray):
        """Pose of the breadboard face, and the RMS reprojection error in photo px."""
        xyz = np.column_stack([mm, np.zeros(len(mm))])
        ok, rvec, tvec = cv2.solvePnP(xyz, px, self.K, self.dist, flags=cv2.SOLVEPNP_ITERATIVE)
        error = self.project(xyz, rvec, tvec) - px
        return rvec, tvec, float(np.sqrt((error ** 2).sum(axis=1).mean()))


def centred(cad_mm) -> np.ndarray:
    """CAD points about the board centre with y flipped: CAD y runs up, as seen from above, image and breadboard Y down."""
    p = np.float64(cad_mm).reshape(-1, 2)
    return np.column_stack([p[:, 0] - 21.59, 8.89 - p[:, 1]])


def place(cad_mm, pose, height: float) -> np.ndarray:
    """Metro Mini CAD points -> breadboard frame at `height` mm above its face. pose = (X, Y, angle) of the board centre."""
    X, Y, a = pose
    p = centred(cad_mm)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return np.column_stack([p @ R.T + (X, Y), np.full(len(p), -height)])


def fit_seated_board(camera: Camera, rvec, tvec, cad_mm, photo_px, start, height: float | None, scale_mm: float = 0.25):
    """Robustly fit a level board to matched points: position and rotation, plus height when `height` is None.

    Only 3 (or 4) numbers are free, where a homography has 8, so a cluster of matches cannot skew the far end.
    """
    px_per_mm = np.linalg.norm(np.diff(camera.project([[start[0], start[1], 0], [start[0] + 1, start[1], 0]], rvec, tvec), axis=0))

    def residual(v):
        h = v[3] if height is None else height
        return ((camera.project(place(cad_mm, v[:3], h), rvec, tvec) - photo_px) / px_per_mm).ravel()
    first = list(start) + ([4.0] if height is None else [])
    fit = least_squares(residual, first, loss="cauchy", f_scale=scale_mm, x_scale=[1, 1, 0.02] + ([1] if height is None else []))
    return fit.x[:3], (float(fit.x[3]) if height is None else height), residual(fit.x).reshape(-1, 2)
