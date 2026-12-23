"""Ground segmentation, roadside object clustering and rule-based labelling of a LiDAR scan."""
import numpy as np
import open3d as o3d

SENSOR_HEIGHT = 1.73  # metres above the road (KITTI mounting height)


def load_bin(path):
    """KITTI velodyne file: float32 x, y, z, intensity."""
    return np.fromfile(path, dtype=np.float32).reshape(-1, 4)[:, :3].astype(np.float64)


def crop(points, max_range=40.0):
    r = np.hypot(points[:, 0], points[:, 1])
    return points[(r > 2.5) & (r < max_range) & (points[:, 2] < 3.0)]


def _fit_plane(points, dist):
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    model, _ = cloud.segment_plane(dist, 3, 200)
    model = np.asarray(model)
    return -model if model[2] < 0 else model


def ground_single_plane(points, dist=0.15):
    """Baseline: one RANSAC plane for the whole scan."""
    m = _fit_plane(points, dist)
    return np.abs(points @ m[:3] + m[3]) < dist


def ground_zoned(points, dist=0.12, edges=(0, 8, 14, 22, 30, 40), sectors=8):
    """One plane per range ring and sector, so slopes and road crown are followed.

    A patch is accepted only if it is near-flat and close to the height of the patch
    inside it; otherwise the inner patch's plane is reused (e.g. a car roof or a
    wall filling the whole patch).
    """
    ground = np.zeros(len(points), bool)
    r = np.hypot(points[:, 0], points[:, 1])
    sec = ((np.arctan2(points[:, 1], points[:, 0]) + np.pi) / (2 * np.pi) * sectors).astype(int) % sectors
    for s in range(sectors):
        previous = np.array([0.0, 0.0, 1.0, SENSOR_HEIGHT])
        for lo, hi in zip(edges[:-1], edges[1:]):
            idx = np.flatnonzero((sec == s) & (r >= lo) & (r < hi))
            if len(idx) == 0:
                continue
            p = points[idx]
            expected = -(p[:, :2] @ previous[:2] + previous[3]) / previous[2]
            low = p[np.abs(p[:, 2] - expected) < 0.35]
            if len(low) >= 30:
                m = _fit_plane(low, dist)
                centre = low[:, :2].mean(axis=0)
                z_new = -(centre @ m[:2] + m[3]) / m[2]
                z_old = -(centre @ previous[:2] + previous[3]) / previous[2]
                if m[2] > 0.95 and abs(z_new - z_old) < 0.3:
                    previous = m
            height = points[idx] @ previous[:3] + previous[3]
            ground[idx] = height < dist * 1.5
    return ground


def cluster(points, eps=0.6, min_points=10, voxel=0.1):
    """DBSCAN on a voxel-downsampled cloud. Returns a list of index arrays."""
    if len(points) == 0:
        return []
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    down, _, members = cloud.voxel_down_sample_and_trace(
        voxel, cloud.get_min_bound(), cloud.get_max_bound())
    labels = np.asarray(down.cluster_dbscan(eps, min_points=4))
    out = []
    for k in range(labels.max() + 1 if len(labels) else 0):
        idx = np.concatenate([np.asarray(members[i]) for i in np.flatnonzero(labels == k)])
        if len(idx) >= min_points:
            out.append(idx)
    return out


def describe(p):
    """Height and footprint (length, width) of a cluster.

    The footprint is the smallest-area rectangle over 1-degree rotations. PCA axes
    were tried first, but a car seen on two sides is L-shaped and PCA tilts the box.
    """
    xy = p[:, :2] - p[:, :2].mean(axis=0)
    angles = np.radians(np.arange(0, 90))
    c, s = np.cos(angles), np.sin(angles)
    du = np.ptp(np.outer(xy[:, 0], c) + np.outer(xy[:, 1], s), axis=0)
    dv = np.ptp(np.outer(xy[:, 1], c) - np.outer(xy[:, 0], s), axis=0)
    best = np.argmin(du * dv)
    size = sorted([du[best], dv[best]], reverse=True)
    return float(np.ptp(p[:, 2])), float(size[0]), float(size[1])


def classify(p):
    height, length, width = describe(p)
    if length < 0.9 and height > 1.2:
        return "pole"
    if 1.8 < length < 6.0 and width < 2.6 and 0.5 < height < 2.3:
        return "vehicle"
    if length >= 6.0 and height > 1.0:
        return "wall_or_vegetation"
    return "other"


def run(points, method="zoned"):
    """Returns ground mask and a list of (indices into points, class)."""
    o3d.utility.random.seed(0)  # repeatable RANSAC
    ground = (ground_zoned if method == "zoned" else ground_single_plane)(points)
    rest = np.flatnonzero(~ground)
    objects = [(rest[c], classify(points[rest[c]])) for c in cluster(points[rest])]
    return ground, objects
