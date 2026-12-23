"""Ray-cast a 64-beam spinning LiDAR over a random road scene, with exact labels."""
import numpy as np
import open3d as o3d

from .pipeline import SENSOR_HEIGHT

GROUND, POLE, VEHICLE, WALL = 0, 1, 2, 3


def road_height(x, y, slope, crown):
    """Flat near the vehicle, then a ramp (up or down) starting 10 m ahead or behind."""
    z = slope * np.maximum(np.abs(x) - 10.0, 0) * np.sign(x) - crown * np.minimum(np.abs(y), 5.0) / 5.0
    return z + np.where(np.abs(y) > 5.0, 0.12, 0.0)  # kerb and pavement


def _ground_mesh(slope, crown):
    xs = np.arange(-45, 45.1, 1.0)
    ys = np.unique(np.concatenate([np.arange(-20, 20.1, 1.0), [-5.01, 5.01]]))
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    V = np.stack([X, Y, road_height(X, Y, slope, crown) - SENSOR_HEIGHT], -1).reshape(-1, 3)
    i = np.arange(len(V)).reshape(len(xs), len(ys))
    a, b, c, d = (i[:-1, :-1].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel(), i[:-1, 1:].ravel())
    return V, np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])


def make_scene(seed):
    """Returns points (N,3), class per point, instance per point (-1 for ground)."""
    rng = np.random.default_rng(seed)
    slope, crown = rng.uniform(-0.08, 0.08), rng.uniform(0.0, 0.15)
    scene = o3d.t.geometry.RaycastingScene()
    classes, instances = [], []

    def add(V, F, cls, inst):
        scene.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32)))
        classes.append(cls)
        instances.append(inst)

    def box(cx, cy, size, lift, cls, yaw=0.0):
        mesh = o3d.geometry.TriangleMesh.create_box(*size)
        V = np.asarray(mesh.vertices) - np.array(size) / 2 * [1, 1, 0]
        c, s = np.cos(yaw), np.sin(yaw)
        V = V @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
        base = road_height(cx, cy, slope, crown) - SENSOR_HEIGHT + lift
        add(V + [cx, cy, base], np.asarray(mesh.triangles), cls, len(classes))

    add(*_ground_mesh(slope, crown), GROUND, -1)
    for x in np.arange(-30, 31, 10) + rng.uniform(-2, 2, 7):  # street poles
        box(x, rng.choice([-1, 1]) * rng.uniform(5.6, 6.5), (0.25, 0.25, rng.uniform(3, 6)), 0, POLE)
    for x in rng.choice(np.arange(-28, 29, 7), 4, replace=False):  # vehicles
        if abs(x) < 6:
            x = 9.0
        box(x, rng.choice([-3.0, 3.0]) + rng.uniform(-.4, .4),
            (rng.uniform(3.6, 4.8), rng.uniform(1.6, 2.0), rng.uniform(1.1, 1.5)), 0.3, VEHICLE,
            rng.uniform(-0.15, 0.15))
    for side in (-1, 1):  # boundary walls
        box(rng.uniform(-10, 10), side * rng.uniform(9, 13), (rng.uniform(15, 35), 0.3, rng.uniform(1.8, 3.0)), 0, WALL)

    el = np.radians(np.linspace(-24.8, 2.0, 64))
    az = np.linspace(-np.pi, np.pi, 1800, endpoint=False)
    E, A = np.meshgrid(el, az, indexing="ij")
    d = np.stack([np.cos(E) * np.cos(A), np.cos(E) * np.sin(A), np.sin(E)], -1).reshape(-1, 3)
    rays = np.concatenate([np.zeros_like(d), d], 1).astype(np.float32)
    hit = scene.cast_rays(o3d.core.Tensor(rays))
    t, g = hit["t_hit"].numpy(), hit["geometry_ids"].numpy()
    ok = np.isfinite(t) & (rng.random(len(t)) > 0.05)  # 5 % dropped returns
    pts = d[ok] * (t[ok] + rng.normal(0, 0.02, ok.sum()))[:, None]  # 2 cm range noise
    return pts, np.array(classes)[g[ok]], np.array(instances)[g[ok]]
