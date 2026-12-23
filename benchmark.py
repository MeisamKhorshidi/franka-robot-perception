"""Reconstruct recorded RGB-D, benchmark sampling, localize and verify wrist poses."""
import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np

from geometry import (WORKSPACE_MIN, depth_to_cloud, world_to_camera, project,
                      wrist_pose, transform)
from localization import segment_cube, estimate_centers
from sampling import random_sampling, voxel_downsampling, farthest_point_sampling, coverage_mm

HERE = Path(__file__).resolve().parent


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(folder, out):
    out.mkdir(parents=True, exist_ok=True)
    fixed_rows, sampling_rows, localization_rows, wrist_rows = [], [], [], []
    fixed_results, wrist_results = [], []
    with np.load(folder/"fixed_rgbd.npz", allow_pickle=False) as data:
        for i, name in enumerate(data["names"]):
            name = str(name)
            rgb, depth, valid = [data[key][i] for key in ("rgb", "depth", "valid")]
            K, pos, rot = (data[key] for key in ("K", "position", "rotation"))
            transform(pos, rot)
            cloud, pixels = depth_to_cloud(rgb, depth, valid, K, pos, rot)
            if len(cloud) < 1024:
                raise ValueError(f"{name}: workspace cloud too small")
            reprojection = project(world_to_camera(cloud[:, :3], pos, rot), K)
            max_pixel = float(np.max(np.linalg.norm(reprojection-pixels, axis=1)))
            cube, mask = segment_cube(cloud)
            centers, top = estimate_centers(cube)
            truth = data["truth"][i]
            fixed_rows.append(dict(observation=name, valid_pixels=int(valid.sum()),
                                   workspace_points=len(cloud), segmented_points=len(cube),
                                   top_points=len(top), max_reprojection_error_px=max_pixel))
            for method, center in centers.items():
                error = 1000*(center-truth)
                localization_rows.append(dict(observation=name, estimator=method,
                    estimated_x_m=center[0], estimated_y_m=center[1], estimated_z_m=center[2],
                    truth_x_m=truth[0], truth_y_m=truth[1], truth_z_m=truth[2],
                    error_x_mm=error[0], error_y_mm=error[1], error_z_mm=error[2],
                    error_mm=float(np.linalg.norm(error))))
            samples = {}
            for method, sample in (
                ("random", lambda: random_sampling(cloud, 1024)),
                ("voxel", lambda: voxel_downsampling(cloud, .015, WORKSPACE_MIN)),
                ("fps", lambda: farthest_point_sampling(cloud, 1024)),
            ):
                t0 = perf_counter()
                sampled = sample()
                elapsed = perf_counter()-t0
                distances = coverage_mm(cloud, sampled)
                sampling_rows.append(dict(observation=name, method=method, original_points=len(cloud),
                    sampled_points=len(sampled), reduction_pct=100*(1-len(sampled)/len(cloud)),
                    sampling_time_s=elapsed, coverage_mean_mm=float(distances.mean()),
                    coverage_p95_mm=float(np.percentile(distances, 95)),
                    coverage_max_mm=float(distances.max())))
                samples[method] = sampled
            image_mask = np.zeros(depth.shape, dtype=bool)
            selected = pixels[mask]
            image_mask[selected[:,1],selected[:,0]] = True
            fixed_results.append(dict(name=name,rgb=rgb,depth=depth,valid=valid, cloud=cloud,
                                      pixels=pixels, image_mask=image_mask, cube=cube, top=top,
                                      centers=centers, truth=truth, samples=samples))
            print(f"{name}: {len(cloud)} points, cube {len(cube)}, reprojection {max_pixel:.6g} px", flush=True)
        K = data["K"].copy()
        # Far-render background measured from saved fixed view.
        far = float(data["far_background_m"])
    with np.load(folder/"wrist_rgbd.npz", allow_pickle=False) as data:
        T_tc = data["T_tc"]
        transform(T_tc[:3,3], T_tc[:3,:3])
        if not np.allclose(T_tc[3], [0,0,0,1]):
            raise ValueError("Invalid homogeneous mount")
        for i, name in enumerate(data["stage_names"]):
            expected = wrist_pose(data["tcp_positions"][i], data["tcp_rotations"][i], T_tc)
            stored = transform(data["wrist_positions"][i], data["wrist_rotations"][i])
            delta = expected[:3,:3].T @ stored[:3,:3]
            angle_error = float(np.rad2deg(np.arccos(np.clip((np.trace(delta)-1)/2,-1,1))))
            translation_error = float(1000*np.linalg.norm(expected[:3,3]-stored[:3,3]))
            # Reconstruct wrist geometry with composed pose, not truth about the cube.
            depth = data["wrist_depth"][i]
            valid = np.isfinite(depth)&(depth>0)&(depth<.999*far)
            cloud, pixels = depth_to_cloud(data["wrist_rgb"][i], depth, valid, K,
                                          expected[:3,3], expected[:3,:3])
            projected = project(world_to_camera(cloud[:, :3], expected[:3,3], expected[:3,:3]),K)
            reprojection_error = float(np.max(np.linalg.norm(projected-pixels,axis=1))) if len(cloud) else None
            wrist_rows.append(dict(stage=str(name), time_s=float(data["times"][i]),
                mount_distance_mm=float(1000*np.linalg.norm(expected[:3,3]-data["tcp_positions"][i])),
                position_error_mm=translation_error, rotation_error_deg=angle_error,
                rotation_matrix_max_error=float(np.max(np.abs(expected[:3,:3]-stored[:3,:3]))),
                workspace_points=len(cloud), max_reprojection_error_px=reprojection_error))
            wrist_results.append(dict(name=str(name),rgb=data["wrist_rgb"][i],
                external_rgb=data["external_rgb"][i],depth=depth,cloud=cloud,
                tcp= data["tcp_positions"][i], camera=expected[:3,3], rotation=expected[:3,:3]))
            print(f"wrist {name}: pose error {translation_error:.6g} mm, {len(cloud)} points")
    for name, rows in (("reconstruction",fixed_rows),("sampling",sampling_rows),
                       ("localization",localization_rows),("wrist_transforms",wrist_rows)):
        write_csv(out/(name+".csv"), rows)
    from report import plot_results
    plot_results(out, fixed_results, wrist_results, sampling_rows, localization_rows)
    return fixed_rows, sampling_rows, localization_rows, wrist_rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=HERE/"data", help="Folder of recorded RGB-D observations")
    p.add_argument("--out", type=Path, default=Path("runs/full"))
    args = p.parse_args()
    run(args.data, args.out)


if __name__ == "__main__":
    main()
