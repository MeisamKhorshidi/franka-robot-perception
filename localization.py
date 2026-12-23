"""Color/height segmentation and known-size cube center estimation."""
import numpy as np

CUBE_SIZE = 0.05
TABLE_HEIGHT = 0.35
MIN_POINTS = 30
TOP_BAND = 0.002


def segment_cube(cloud):
    if cloud.ndim != 2 or cloud.shape[1] != 6 or not np.all(np.isfinite(cloud)):
        raise ValueError("Expected a finite XYZRGB cloud")
    r, g, b = cloud[:, 3:].T
    z = cloud[:, 2]
    mask = ((r > .25) & (r-g > .10) & (g-b > .05) &
            (r > 1.4*g) & (g > 1.25*b) &
            (z >= TABLE_HEIGHT-.003) & (z <= TABLE_HEIGHT+CUBE_SIZE+.008))
    if mask.sum() < MIN_POINTS:
        raise ValueError(f"Insufficient segmented points: {mask.sum()}")
    return cloud[mask], mask


def estimate_centers(cube_cloud):
    xyz = cube_cloud[:, :3].astype(float)
    if len(xyz) < MIN_POINTS or not np.all(np.isfinite(xyz)):
        raise ValueError("Insufficient finite cube points")
    lower, upper = np.percentile(xyz, [1,99], axis=0)
    top_z = np.percentile(xyz[:, 2], 98)
    top = xyz[xyz[:, 2] >= top_z-TOP_BAND]
    if len(top) < MIN_POINTS:
        raise ValueError("Insufficient top-surface points")
    top_center_z = np.median(top[:, 2])-CUBE_SIZE/2
    centers = {
        "centroid": xyz.mean(axis=0),
        "bbox": np.r_[(lower[:2]+upper[:2])/2, top_z-CUBE_SIZE/2],
        "top_mean": np.r_[top[:, :2].mean(axis=0), top_center_z],
        "top_median": np.r_[np.median(top[:, :2], axis=0), top_center_z],
    }
    return centers, top
