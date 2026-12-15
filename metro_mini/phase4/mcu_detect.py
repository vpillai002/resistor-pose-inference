"""Find the Adafruit Metro Mini V2 in a photo with OpenCV feature matching. No trained model.

    from metro_mini.phase4.mcu_detect import Detector
    d = Detector("sift", "x2").detect(image_rgb)      # RGB image in the selected space
    if d.accepted: d.corners, d.usb_angle

Steps: SIFT or ORB features -> nearest-neighbour matches with Lowe's ratio test -> RANSAC homography from the master
reference to the photo -> checks. A result failing any check is rejected, with reasons; nothing is forced.
"""
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

WORKSPACE = Path(__file__).resolve().parents[1]
REFERENCE = WORKSPACE / "phase4" / "reference" / "metro_mini_front"
CANONICAL_SIZE = (1024, 340)
CANONICAL_PX_PER_MM = 15.73 / 2.54  # hole pitch in canonical pixels / 0.1 inch

# name -> approximate px per mm of the Metro Mini there. "x1" is the saved normalized image; "x2" and "x4" warp the
# original photo to a larger canonical view; "original" is the whole photo as taken, with no rectification at all.
SPACES = {"x1": CANONICAL_PX_PER_MM, "x2": 2 * CANONICAL_PX_PER_MM, "x4": 4 * CANONICAL_PX_PER_MM, "original": 23.0}


@dataclass(frozen=True)
class Params:
    """Frozen after tune.py, from the development photos only. Defaults are SIFT's; params_for("orb") has ORB's.

    Erased-board photos never passed 9 inliers or an appearance score of 0.06 with these settings, so the acceptance limits
    are mostly there to reject boards that were found but placed inaccurately.
    """
    ratio: float = 0.80            # Lowe ratio test
    ransac_mm: float = 0.5         # RANSAC reprojection threshold, as a distance on the Metro Mini
    max_features: int = 20000
    sift_contrast: float = 0.04
    orb_fast: int = 20
    # acceptance
    min_inliers: int = 15
    min_inlier_ratio: float = 0.15
    min_coverage: float = 0.15     # area spanned by the inliers / area of the visible part of the board
    min_ncc: float = 0.30          # appearance agreement after alignment
    min_visible: float = 0.50      # fraction of the board inside the image
    aspect_tolerance: float = 0.25
    scale_range: tuple = (0.6, 1.6)


def params_for(method: str) -> Params:
    return Params(min_inliers=25, min_coverage=0.20) if method == "orb" else Params()


@dataclass
class Detection:
    accepted: bool = False
    reasons: list = field(default_factory=list)
    photo_features: int = 0
    matches: int = 0
    inliers: int = 0
    inlier_ratio: float = 0.0
    coverage: float = 0.0
    ncc: float = 0.0
    visible: float = 0.0
    corners: np.ndarray | None = None      # USB-left, USB-right, STEMMA-right, STEMMA-left, in image px
    usb_angle: float | None = None         # direction the USB-C end points: 0 = image right, 90 = image up
    homography: np.ndarray | None = None   # master reference px -> image px
    reference_points: np.ndarray | None = None
    photo_points: np.ndarray | None = None
    inlier_mask: np.ndarray | None = None
    ms: float = 0.0


def load_master():
    rgba = np.array(Image.open(REFERENCE.with_suffix(".png")))
    return rgba[..., :3], rgba[..., 3], json.loads(REFERENCE.with_suffix(".json").read_text())


def hires(photo: np.ndarray, photo_to_canonical, k: int) -> np.ndarray:
    """The canonical view at k times the standard size, warped straight from the original photo."""
    return cv2.warpPerspective(photo, np.diag([k, k, 1.0]) @ np.asarray(photo_to_canonical),
                               (CANONICAL_SIZE[0] * k, CANONICAL_SIZE[1] * k), flags=cv2.INTER_LINEAR)


def polygon_area(p) -> float:
    return float(abs(cv2.contourArea(np.float32(p))))


class Detector:
    def __init__(self, method: str, space: str, params: Params | None = None):
        params = params or params_for(method)
        self.p, self.method, self.px_per_mm = params, method, SPACES[space]
        if method == "sift":
            self.extractor = cv2.SIFT_create(nfeatures=params.max_features, contrastThreshold=params.sift_contrast)
            self.matcher = cv2.BFMatcher(cv2.NORM_L2)
        elif method == "orb":
            self.extractor = cv2.ORB_create(nfeatures=params.max_features, fastThreshold=params.orb_fast)
            self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        else:
            raise ValueError(method)
        rgb, mask, meta = load_master()
        self.scale = self.px_per_mm / meta["px_per_mm"]
        self.board = np.float64(meta["board_corners_px"])
        self.master_size = (rgb.shape[1], rgb.shape[0])
        self.board_size = self.board[2] - self.board[0]  # width, length in master px
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        # the template is shrunk to about the size the board has in the photo
        size = tuple(round(v * self.scale) for v in self.master_size)
        self.template = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
        keypoints, self.descriptors = self.extractor.detectAndCompute(
            self.template, (cv2.resize(mask, size, interpolation=cv2.INTER_AREA) > 250).astype(np.uint8) * 255)
        self.points = np.float64([k.pt for k in keypoints]) / self.scale  # master px
        # small copy of the master for the appearance check, the same for every method and space
        self.check_scale = 4 / meta["px_per_mm"]
        check = tuple(round(v * self.check_scale) for v in self.master_size)
        self.check_image = cv2.resize(gray, check, interpolation=cv2.INTER_AREA).astype(np.float32)
        # the metal USB shell (top 10 mm) and white connector (bottom 4 mm) reflect differently in every photo
        mm = lambda v: round((self.board[0, 1] + v * meta["px_per_mm"]) * self.check_scale)
        self.check_mask = cv2.resize(mask, check, interpolation=cv2.INTER_AREA) > 250
        self.check_mask[:mm(10)] = self.check_mask[mm(40):] = False

    def detect(self, image_rgb: np.ndarray) -> Detection:
        start = time.perf_counter()
        d = self._detect(cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY))
        d.accepted = not d.reasons
        d.ms = (time.perf_counter() - start) * 1000
        return d

    def _detect(self, gray: np.ndarray) -> Detection:
        return self.match(gray, *self.extractor.detectAndCompute(gray, None))

    def match(self, gray: np.ndarray, keypoints, descriptors) -> Detection:
        p, d = self.p, Detection()
        d.photo_features = len(keypoints)
        if d.photo_features < 2:
            d.reasons.append("no features in the photo")
            return d
        # each template feature looks for its best photo feature, so one template feature gives at most one match
        pairs = [m for m in self.matcher.knnMatch(self.descriptors, descriptors, k=2) if len(m) == 2]
        good = {}
        for a, b in pairs:
            if a.distance < p.ratio * b.distance and (a.trainIdx not in good or a.distance < good[a.trainIdx].distance):
                good[a.trainIdx] = a
        good = list(good.values())
        d.matches = len(good)
        if len(good) < 4:
            d.reasons.append("fewer than 4 matches")
            return d
        src = self.points[[m.queryIdx for m in good]]
        dst = np.float64([keypoints[m.trainIdx].pt for m in good])
        d.reference_points, d.photo_points = src, dst
        cv2.setRNGSeed(0)
        H, inl = cv2.findHomography(src, dst, cv2.RANSAC, p.ransac_mm * self.px_per_mm, maxIters=5000, confidence=0.999)
        if H is None:
            d.reasons.append("RANSAC found no homography")
            return d
        inl = inl.ravel().astype(bool)
        d.homography, d.inlier_mask, d.inliers = H, inl, int(inl.sum())
        d.inlier_ratio = d.inliers / len(good)
        if d.inliers < p.min_inliers:
            d.reasons.append("too few inliers")
        if d.inlier_ratio < p.min_inlier_ratio:
            d.reasons.append("low inlier ratio")
        self._check_geometry(d, gray.shape)
        if d.corners is not None:
            d.ncc = self._ncc(gray, H)
            if d.ncc < p.min_ncc:
                d.reasons.append("appearance does not match")
        return d

    def _check_geometry(self, d: Detection, shape) -> None:
        p, H = self.p, d.homography
        if (H[2, 0] * self.board[:, 0] + H[2, 1] * self.board[:, 1] + H[2, 2] <= 0).any():
            d.reasons.append("impossible geometry")
            return
        c = cv2.perspectiveTransform(self.board.reshape(-1, 1, 2), H).reshape(-1, 2)
        signed = cv2.contourArea(np.float32(c), oriented=True)
        if not cv2.isContourConvex(np.float32(c)) or signed <= 0 or not np.isfinite(c).all():  # <= 0: mirrored
            d.reasons.append("impossible geometry")
            return
        usb, right, stemma, left = (np.linalg.norm(c[i] - c[(i + 1) % 4]) for i in range(4))
        width, length = (usb + stemma) / 2, (left + right) / 2
        aspect, scale = length / width / (self.board_size[1] / self.board_size[0]), length / self.board_size[1] / self.scale
        if abs(aspect - 1) > p.aspect_tolerance or max(usb / stemma, stemma / usb, left / right, right / left) > 1.3:
            d.reasons.append("wrong shape")
        if not p.scale_range[0] <= scale <= p.scale_range[1]:
            d.reasons.append("wrong size")
        h, w = shape
        frame = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        area, inside = cv2.intersectConvexConvex(np.float32(c), frame)
        d.visible = area / polygon_area(c)
        if d.visible < p.min_visible:
            d.reasons.append("mostly outside the image")
        hull = cv2.convexHull(np.float32(d.photo_points[d.inlier_mask]))
        d.coverage = polygon_area(hull) / max(area, 1.0)
        if d.coverage < p.min_coverage:
            d.reasons.append("inliers cover too little of the board")
        d.corners = c
        axis = (c[0] + c[1] - c[2] - c[3]) / 2
        d.usb_angle = float(np.degrees(np.arctan2(-axis[1], axis[0])) % 360)

    def unwarp(self, image: np.ndarray, H: np.ndarray, size, scale: float, border=0) -> np.ndarray:
        """The detected board laid back onto the master reference frame."""
        # sample from a photo already shrunk to about the output size, to avoid aliasing
        s = min(1.0, scale * 40 / self.px_per_mm)
        if s < 0.75:
            image = cv2.resize(image, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            H = np.diag([s, s, 1.0]) @ H
        return cv2.warpPerspective(image, H @ np.diag([1 / scale, 1 / scale, 1.0]), size,
                                   flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=border)

    def _ncc(self, gray: np.ndarray, H: np.ndarray) -> float:
        size = self.check_image.shape[::-1]
        patch = self.unwarp(gray, H, size, self.check_scale).astype(np.float32)
        seen = self.unwarp(np.full_like(gray, 255), H, size, self.check_scale) > 250
        use = self.check_mask & seen
        if use.sum() < 500:
            return 0.0
        # band-pass: compare printed marks and parts about 0.3-2 mm across, not shadows and glare
        band = lambda im: (cv2.GaussianBlur(im, (0, 0), 1.0) - cv2.GaussianBlur(im, (0, 0), 6.0))[use]
        a, b = band(patch), band(self.check_image)
        a, b = a - a.mean(), b - b.mean()
        return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-6))
