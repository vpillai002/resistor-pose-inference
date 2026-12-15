"""Find which breadboard hole each Metro Mini V2 pin is in.

Command line:  python -m metro_mini.map_holes photo.jpg            prints JSON; exit code 0 = assigned, 1 = rejected
From Python:   from metro_mini.map_holes import map_holes
               result = map_holes("photo.jpg")          or an upright RGB numpy array
"""
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

from .phase6.hole_mapping import HoleMapper
from breadboard.rectify import load_photo


@lru_cache(maxsize=1)
def _mapper() -> HoleMapper:
    return HoleMapper()


def map_holes(photo: str | Path | np.ndarray) -> dict:
    """status is "assigned" or "rejected". pins is empty when rejected; reasons says why."""
    image = photo if isinstance(photo, np.ndarray) else load_photo(photo)
    r = _mapper().map_photo(image)
    return {"status": r.status, "reasons": r.reasons, "pins": r.pins}


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python -m metro_mini.map_holes photo.jpg")
    result = map_holes(sys.argv[1])
    print(json.dumps(result, indent=1))
    sys.exit(result["status"] != "assigned")
