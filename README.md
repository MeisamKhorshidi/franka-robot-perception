# Franka FR3 robot perception

RGB-D reconstruction, point-cloud sampling, object localization and wrist-camera geometry for a simulated 7-DOF Franka FR3 with a parallel-jaw gripper. The central question is how to estimate a cube's center from visible surfaces rather than assuming that the visible points are centered on the object.

![Three fixed-camera RGB-D observations and reconstructed world-frame clouds](results/reconstruction.png)

## Localization: visible surfaces are not the object center

The experiment uses a 50 mm orange cube on a 350 mm-high table. After RGB-D backprojection, crop the cloud to the workspace, segment candidate cube points by color and height, and compare four estimators using **the full segmented cloud**. Ground truth is used only to measure error, not to estimate the center.

- **Visible centroid:** Mean of all segmented XYZ coordinates.
- **Robust box:** Midpoint of the 1st and 99th percentiles in X and Y; the 98th-percentile height minus half the cube size for Z.
- **Top mean:** Select points no more than 2 mm below the 98th-percentile height (including points above it); use their mean X and Y and median height minus half the cube size.
- **Top median:** Identical top-band selection and Z estimate, using median X and Y instead.

![Segmentation and XY center estimates on the shifted cube](results/segmentation.png)

The shifted observation includes misclassified points away from the cube. The robust bounding-box estimate is sensitive to these points, whereas the highest-surface selection suppresses their effect in this case.

| Fixed-camera observation | Visible centroid (mm) | Robust box (mm) | Top mean (mm) | Top median (mm) |
| --- | ---: | ---: | ---: | ---: |
| Before | 17.98 | **3.02** | 3.50 | 3.61 |
| After | 16.79 | **1.82** | 3.59 | 3.51 |
| Shifted | 17.37 | 17.95 | **3.15** | 3.23 |

The metric is Euclidean 3D center error. Top mean reduces shifted-case error by **82.4%** relative to the robust box, and stays below 3.6 mm across these three recorded observations. The box estimator is better in the first two cases; these results do not establish general superiority of either method.

![Center error across four estimators](results/localization.png)

## Point-cloud sampling

Sampling reduces the number of points for downstream geometry processing. Starting from approximately 73,000 cropped XYZRGB points per observation:

- Random sampling: 1,024 points without replacement, seed 42.
- Voxel centroid downsampling: Average XYZ and RGB within occupied 15 mm voxels; fixed world-grid origin at the workspace minimum.
- Farthest-point sampling (FPS): Greedy spatial coverage using the farthest point from the current selected set; 1,024 points, seed 42.

Coverage is the nearest-neighbor distance from every point in the original cropped cloud to the sampled cloud, computed with a KD-tree. Lower is better.

| Observation | Random P95 (mm) | Voxel P95 (mm) | FPS P95 (mm) | Voxel points |
| --- | ---: | ---: | ---: | ---: |
| Before | 24.57 | 8.66 | 14.91 | 2,843 |
| After | 23.28 | 8.65 | 15.17 | 2,927 |
| Shifted | 24.69 | 8.66 | 15.02 | 2,838 |

At equal 1,024-point budgets, FPS reduces the 95th-percentile coverage distance by 35–39% relative to random sampling, while costing substantially more computation. Voxel sampling retains more points and is not an equal-budget comparison. Coverage measures geometric representation of the recorded cloud, not accuracy against ground-truth surfaces. Timings are machine-dependent; the CSV includes sampling time and additional coverage metrics.

![Sampling comparison](results/sampling.png)

![Point distribution in the shifted scene](results/sampling_clouds.png)

## RGB-D geometry

The recorded external camera has 640 × 480 pixels and a 50° vertical field of view. Using square pixels, focal length is 514.6817 px and principal point is (319.5, 239.5). Background and invalid depth are removed. For pixel (u, v) and axial depth z, compute the camera-frame point:

```text
p_C = z K^-1 [u, v, 1]^T
p_W = R_WM diag(1, -1, -1) p_C + t_WM
```

The diagonal matrix converts computer-vision right/down/forward axes to MuJoCo camera right/up/back axes. R_WM and t_WM come from the simulated camera pose. The reconstructed points are cropped to X ∈ [-0.20, 1.00] m, Y ∈ [-0.50, 0.50] m and Z ∈ [0.05, 1.00] m.

| Observation | Valid depth pixels | Cropped points | Segmented points | Top-band points |
| --- | ---: | ---: | ---: | ---: |
| Before | 305,126 | 73,164 | 977 | 340 |
| After | 305,126 | 72,651 | 864 | 260 |
| Shifted | 305,126 | 73,164 | 991 | 356 |

Maximum fixed-camera round-trip reprojection error is below 0.00003 px for these saved observations. This checks coordinate conventions and numerical consistency; it is not an independent physical calibration metric.

## Wrist camera

![External and wrist RGB observations](results/wrist_views.png)

A rigid camera mount is expressed relative to the grasp tool center point (TCP). Compose the local-to-parent poses as T_WC = T_WT × T_TC, with all transforms mapping coordinates from their named local frames into the parent frames. Reconstruct each wrist depth image into the world frame using the composed camera pose.

The fixed mount offset is 116.619 mm. At four recorded stages (initial, pre-grasp, transport, final), recomposed translations match the recorded positions, and rotation matrices agree to within 8 × 10^-16 per element in this benchmark. The wrist cloud reprojection residual is below 0.0005 px. These are internal consistency checks on the simulator's known rigid transform, not measurements of hand-eye calibration accuracy on hardware.

![TCP and camera pose projections](results/wrist_transforms.png)

## Reproduce the experiments

Python 3.12 recommended. Create and activate a virtual or Conda environment, then run:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python benchmark.py --out runs/full
```

The benchmark uses the included recorded observations and does not need a renderer or robot hardware. It writes four CSVs and seven PNGs into the output folder. The checked-in results are reference outputs from the recorded fixtures. Sampling timing may vary across computers.

To optionally recreate the static camera observations using the MuJoCo scene and stored joint/object configurations:

```bash
python capture.py --out runs/captured
python benchmark.py --data runs/captured --out runs/captured_analysis
```

On a headless Linux host, an available EGL driver can be selected with `MUJOCO_GL=egl`. The capture imports the FR3 and Panda hand assets from MuJoCo Menagerie, which may require a model download on first use. On other systems an appropriate OpenGL context is required. Capture re-renders saved configurations; it does not re-run the manipulation controller. Differences in renderer and model versions can affect pixels, depth and derived measurements.

## Recorded data

The two small NPZ files contain observations and state snapshots from the RGB-D, object localization, and wrist-camera experiments:

- `data/fixed_rgbd.npz`: Before and after observations from the original fixed-camera recording, plus the shifted-cube observation from a separate perception check. Contains RGB, depth, reconstructed valid masks, intrinsics, external camera position and orientation, ground-truth cube centers, and scene states for optional capture. The standalone shifted image did not contain a full state; its optional recapture uses the initial state from the wrist-camera recording at the same cube center.
- `data/wrist_rgbd.npz`: Four stages from a separate manipulation recording, including fixed and wrist RGB-D images, saved states, times, TCP and camera poses, and the rigid TCP-to-camera transform.

The RGB and depth arrays in the supplied fixtures are from the recorded experiments. The reference results here are recomputed from them, not copied from screenshots. The raw observations were generated in simulation.

## Repository layout

| Path | Purpose |
| --- | --- |
| `geometry.py` | Intrinsics, frame conversion, rigid transforms and reconstruction |
| `localization.py` | Color/height segmentation and four center estimators |
| `sampling.py` | Random, voxel and FPS sampling; KD-tree coverage |
| `benchmark.py` | Repeatable evaluation of fixed and wrist observations |
| `capture.py` | Optional MuJoCo re-rendering of saved scene states |
| `report.py` | Visualization and comparison plots |
| `tests/` | Unit and recorded-data regression tests |
| `data/` and `results/` | Recorded observations and reference metrics/figures |

## Scope and next experiment

The cube color, approximate table height and cube dimensions are known beforehand. The method assumes an approximately horizontal upper surface, accurate simulator camera parameters and sufficient visible pixels. Real depth noise, lighting shifts, object rotation, occlusion and camera calibration error require further testing. Sampling comparisons use three observations and one random seed, not a dataset-wide statistical study. The wrist observations validate geometric transforms, not closed-loop visual grasping.

Related projects: [Franka motion planning](https://github.com/MeisamKhorshidi/franka-motion-planning) and [Franka trajectory control](https://github.com/MeisamKhorshidi/franka-trajectory-control).

The optional capture uses the Franka FR3 and Panda hand models from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie). The upstream models retain their original licenses.
