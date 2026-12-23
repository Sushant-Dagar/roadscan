# roadscan: road surface and roadside objects from LiDAR

Takes one LiDAR scan and splits it into road/ground, poles, vehicles, walls or vegetation, and other.
Built with Open3D and NumPy. No training data and no GPU.

![KITTI scan seen from above](results/bev_000000.png)

## How it works
1. **Crop** to 2.5-40 m around the sensor.
2. **Ground**: the area is split into range rings and 8 sectors, with one RANSAC plane each, so ramps
   and road crown are followed. A patch that is too steep or jumps in height reuses the inner plane.
3. **Cluster** the remaining points with DBSCAN on a 10 cm voxel grid.
4. **Label** each cluster from its height and smallest-area footprint.

## Results
Measured on 50 simulated scenes (seeds 100-149) that were not used for tuning (seeds 0-9 were).

| | One RANSAC plane (baseline) | Zoned planes |
|---|---|---|
| Ground IoU | 0.930 | **0.975** |
| Ground recall | 0.940 | **1.000** |
| Vehicles found | 106 / 198 | **150 / 198** |
| Poles found | 212 / 313 | **254 / 313** |
| Walls found | 91 / 100 | **95 / 100** |

RANSAC is random, so the baseline object counts move by a few between runs.

On 6 real KITTI scans it runs in about 0.17 s per scan on a CPU. Those scans have no labels here, so
they are only a visual check.

## Limits
- The accuracy figures are from simulation. Real roads have clutter, rain and occlusion it does not model.
- Labels come from size rules, so bushes can be called vehicles. A learned model would be the next step.
- "Ground" includes pavement; the kerb is not separated from the road.
- Single scans only: no tracking, mapping or camera fusion.

## Run
    pip install -r requirements.txt
    python evaluate.py        # simulated scenes, writes results/metrics.json
    python visualize.py       # KITTI samples, writes images and coloured .ply files
    python -m pytest -q

The `.ply` files open in CloudCompare.
