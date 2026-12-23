"""Pinhole projection, RGB-D backprojection and rigid camera transforms.

MuJoCo cameras use right/up/back axes; CV cameras use right/down/forward.
Rotations map MuJoCo local coordinates to world coordinates.
"""
import numpy as np

WORKSPACE_MIN = np.array([-0.20, -0.50, 0.05])
WORKSPACE_MAX = np.array([1.00, 0.50, 1.00])
CV_SIGN = np.array([1., -1., -1.])


def intrinsics(width, height, fovy):
    if width < 1 or height < 1 or not 0 < fovy < 180:
        raise ValueError("Invalid image dimensions or vertical field of view")
    f = height / (2*np.tan(np.deg2rad(fovy)/2))
    return np.array([[f, 0, (width-1)/2], [0, f, (height-1)/2], [0, 0, 1.]])


def transform(position, rotation):
    position, rotation = np.asarray(position), np.asarray(rotation)
    if (position.shape != (3,) or rotation.shape != (3, 3)
            or not np.all(np.isfinite(position)) or not np.all(np.isfinite(rotation))
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-8)
            or not np.isclose(np.linalg.det(rotation), 1, atol=1e-8)):
        raise ValueError("Invalid rigid transform")
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = rotation, position
    return T


def camera_to_world(points_cv, position, rotation):
    return (np.asarray(points_cv)*CV_SIGN) @ rotation.T + position


def world_to_camera(points, position, rotation):
    return ((np.asarray(points)-position) @ rotation)*CV_SIGN


def project(points_cv, K):
    points = np.asarray(points_cv, dtype=float)
    if points.shape[-1] != 3 or not np.all(np.isfinite(points)) or np.any(points[..., 2] <= 0):
        raise ValueError("Expected finite points in front of camera")
    h = points @ K.T
    return h[..., :2] / h[..., 2:3]


def backproject(pixels, depth, K):
    pixels, depth = np.asarray(pixels, dtype=float), np.asarray(depth, dtype=float)
    if pixels.shape[-1] != 2 or pixels.shape[:-1] != depth.shape:
        raise ValueError("Pixel and depth shapes differ")
    if not np.all(np.isfinite(depth)) or np.any(depth <= 0):
        raise ValueError("Depth must be finite and positive")
    h = np.concatenate([pixels, np.ones(pixels.shape[:-1]+(1,))], axis=-1)
    return (h @ np.linalg.inv(K).T)*depth[..., None]


def depth_to_cloud(rgb, depth, valid, K, position, rotation, crop=True):
    """Return XYZRGB float32 cloud and corresponding source pixels (u, v)."""
    if depth.ndim != 2 or rgb.shape != depth.shape+(3,) or valid.shape != depth.shape:
        raise ValueError("RGB, depth and mask dimensions differ")
    valid = valid & np.isfinite(depth) & (depth > 0)
    v, u = np.nonzero(valid)
    pixels = np.column_stack((u, v))
    points = camera_to_world(backproject(pixels, depth[v, u], K), position, rotation)
    colors = rgb[v, u].astype(np.float32)/255.0
    if crop:
        mask = np.all((points >= WORKSPACE_MIN) & (points <= WORKSPACE_MAX), axis=1)
        points, colors, pixels = points[mask], colors[mask], pixels[mask]
    return np.column_stack((points, colors)).astype(np.float32), pixels


def wrist_pose(tcp_position, tcp_rotation, T_tc):
    """Compose the fixed TCP-to-camera mount with the world TCP pose."""
    return transform(tcp_position, tcp_rotation) @ T_tc
