"""Run with python -m metro_mini.tests.test_mapper from repository root."""
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
from ..map_holes import map_holes
from ..phase6 import hole_mapping as hm
from breadboard.rectify import template_holes


def test_sample_photo():
    """The whole pipeline. These holes were also worked out by hand from several photos of this placement."""
    r = map_holes(HERE / "sample.jpg")
    assert r["status"] == "assigned", r["reasons"]
    power = ["USB", "RST", "3V", "5V", "GND1", "GND2", "VIN", "AREF", "A0", "A1", "A2", "A3", "A4", "A5"]
    want = {p: f"i{33 - i}" for i, p in enumerate(power)} | {f"D{13 - i}": f"e{33 - i}" for i in range(14)}
    assert {p: v["hole"] for p, v in r["pins"].items()} == want


def test_photo_without_a_board_is_rejected():
    r = map_holes(np.full((600, 800, 3), 200, np.uint8))
    assert r["status"] == "rejected" and r["pins"] == {} and r["reasons"]


def test_hole_names():
    """Names are the breadboard's printed ones; the other convention is the same hole turned 180 degrees."""
    assert {hm.name(*h) for h in hm.HOLES} == {n for n in template_holes() if n[0] in "abcdefghij" and n[1:].isdigit()}
    assert (hm.repository_name("e12"), hm.repository_name("a1")) == ("f52", "j63")


def test_every_placement_and_the_offset_limit():
    for p in hm.PLACEMENTS:
        want = [hm.name(*q) for q in p]
        assert len(set(want)) == 28
        assert hm.assign_board(p * hm.PITCH + 0.3)[0] == want == hm.assign_nearest(p * hm.PITCH + 0.3)[0]


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("PASS", name)
