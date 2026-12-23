"""Score ground segmentation and object detection on simulated scenes."""
import json
import numpy as np

from roadscan.pipeline import crop, run
from roadscan.simulate import GROUND, POLE, VEHICLE, WALL, make_scene

NAMES = {POLE: "pole", VEHICLE: "vehicle", WALL: "wall_or_vegetation"}


def evaluate(seeds, method):
    tp = fp = fn = 0
    found, total = dict.fromkeys(NAMES.values(), 0), dict.fromkeys(NAMES.values(), 0)
    predicted, correct = dict.fromkeys(NAMES.values(), 0), dict.fromkeys(NAMES.values(), 0)
    for seed in seeds:
        pts, cls, inst = make_scene(seed)
        r = np.hypot(pts[:, 0], pts[:, 1])
        mask = (r > 2.5) & (r < 40.0) & (pts[:, 2] < 3.0)  # same as crop()
        assert np.array_equal(pts[mask], crop(pts))
        pts, cls, inst = pts[mask], cls[mask], inst[mask]
        ground, objects = run(pts, method)
        truth = cls == GROUND
        tp += (ground & truth).sum()
        fp += (ground & ~truth).sum()
        fn += (~ground & truth).sum()
        matched = set()
        for idx, name in objects:
            if name not in predicted:
                continue
            predicted[name] += 1
            ids, n = np.unique(inst[idx], return_counts=True)
            best = ids[n.argmax()]
            if best >= 0 and best not in matched and NAMES[cls[inst == best][0]] == name:
                # at least half of the object's points and half of the cluster
                if n.max() >= 0.5 * (inst == best).sum() and n.max() >= 0.5 * len(idx):
                    matched.add(best)
                    correct[name] += 1
                    found[name] += 1
        for i in np.unique(inst[inst >= 0]):
            if (inst == i).sum() >= 20:  # visible enough to be detectable
                total[NAMES[cls[inst == i][0]]] += 1
            elif i in matched:
                found[NAMES[cls[inst == i][0]]] -= 1
    out = {"ground_precision": tp / (tp + fp), "ground_recall": tp / (tp + fn), "ground_iou": tp / (tp + fp + fn)}
    for k in found:
        out[k] = {"recall": f"{found[k]}/{total[k]}", "precision": f"{correct[k]}/{predicted[k]}"}
    return out


if __name__ == "__main__":
    import sys
    seeds = range(100, 150) if "--dev" not in sys.argv else range(0, 10)
    res = {m: evaluate(seeds, m) for m in ("single_plane", "zoned")}
    print(json.dumps(res, indent=1, default=float))
    if "--dev" not in sys.argv:
        json.dump(res, open("results/metrics.json", "w"), indent=1, default=float)
