"""Bird's-eye-view images for real KITTI scans, plus a coloured point cloud (.ply)."""
import glob
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d

from roadscan.pipeline import crop, load_bin, run

COLOURS = {"ground": "#bbbbbb", "pole": "#d62728", "vehicle": "#1f77b4",
           "wall_or_vegetation": "#2ca02c", "other": "#ff7f0e"}

if __name__ == "__main__":
    Path("results").mkdir(exist_ok=True)
    times = []
    for path in sorted(glob.glob("data/kitti_sample/*.bin")):
        pts = crop(load_bin(path))
        start = time.perf_counter()
        ground, objects = run(pts)
        times.append(time.perf_counter() - start)
        colour = np.full(len(pts), "other", dtype=object)
        colour[ground] = "ground"
        for idx, name in objects:
            colour[idx] = name
        fig, ax = plt.subplots(figsize=(8, 8), dpi=110)
        for name, c in COLOURS.items():
            m = colour == name
            ax.scatter(pts[m, 0], pts[m, 1], s=0.15, c=c, label=name)
        ax.set(aspect="equal", xlim=(-40, 40), ylim=(-40, 40), xlabel="forward (m)", ylabel="left (m)",
               title=Path(path).name)
        ax.legend(markerscale=8, loc="upper right")
        fig.savefig(f"results/bev_{Path(path).stem}.png", bbox_inches="tight")
        plt.close(fig)
        cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts))
        rgb = np.array([matplotlib.colors.to_rgb(COLOURS[n]) for n in colour])
        cloud.colors = o3d.utility.Vector3dVector(rgb)
        o3d.io.write_point_cloud(f"results/{Path(path).stem}.ply", cloud)
    print(f"{len(times)} scans, median {np.median(times) * 1000:.0f} ms per scan")
