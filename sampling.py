"""Random, voxel-centroid and farthest-point sampling of XYZRGB clouds."""
import numpy as np
from scipy.spatial import cKDTree


def _validate(cloud):
    if cloud.ndim != 2 or cloud.shape[1] != 6 or len(cloud) == 0 or not np.all(np.isfinite(cloud)):
        raise ValueError("Expected a nonempty finite XYZRGB cloud")


def random_sampling(cloud, n, seed=42):
    _validate(cloud)
    if not 1 <= n <= len(cloud):
        raise ValueError("Invalid sample count")
    return cloud[np.random.default_rng(seed).choice(len(cloud), n, replace=False)].copy()


def voxel_downsampling(cloud, voxel_size, origin):
    _validate(cloud)
    if not np.isfinite(voxel_size) or voxel_size <= 0:
        raise ValueError("Voxel size must be positive and finite")
    ids = np.floor((cloud[:, :3]-origin)/voxel_size).astype(np.int64)
    _, inverse, counts = np.unique(ids, axis=0, return_inverse=True, return_counts=True)
    sums = np.zeros((len(counts), 6), dtype=float)
    np.add.at(sums, inverse.reshape(-1), cloud)
    return (sums/counts[:, None]).astype(np.float32)


def farthest_point_sampling(cloud, n, seed=42):
    _validate(cloud)
    if not 1 <= n <= len(cloud):
        raise ValueError("Invalid sample count")
    points = cloud[:, :3].astype(float)
    selected = np.empty(n, dtype=int)
    min_d2 = np.full(len(points), np.inf)
    index = int(np.random.default_rng(seed).integers(len(points)))
    for i in range(n):
        selected[i] = index
        diff = points-points[index]
        min_d2 = np.minimum(min_d2, np.sum(diff*diff, axis=1))
        min_d2[index] = -np.inf
        index = int(np.argmax(min_d2))
    return cloud[selected].copy()


def coverage_mm(original, sampled):
    """Nearest XYZ distance from each original point to the sampled cloud."""
    _validate(original)
    _validate(sampled)
    distances, _ = cKDTree(sampled[:, :3]).query(original[:, :3], k=1)
    return 1000*distances
