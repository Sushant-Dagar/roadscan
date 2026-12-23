import numpy as np

from roadscan.pipeline import classify, crop, run
from roadscan.simulate import GROUND, make_scene


def block(length, width, height):
    g = np.meshgrid(np.linspace(0, length, 20), np.linspace(0, width, 10), np.linspace(0, height, 10))
    return np.stack([a.ravel() for a in g], 1)


def test_classify_by_size():
    assert classify(block(0.25, 0.25, 4.0)) == "pole"
    assert classify(block(4.2, 1.8, 1.4)) == "vehicle"
    assert classify(block(20.0, 0.3, 2.5)) == "wall_or_vegetation"


def test_ground_found_on_unseen_scene():
    pts, cls, _ = make_scene(500)
    keep = (np.hypot(pts[:, 0], pts[:, 1]) > 2.5) & (np.hypot(pts[:, 0], pts[:, 1]) < 40) & (pts[:, 2] < 3)
    ground, _ = run(crop(pts))
    truth = cls[keep] == GROUND
    iou = (ground & truth).sum() / (ground | truth).sum()
    assert iou > 0.93
