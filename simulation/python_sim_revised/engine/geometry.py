"""
Small vector and rotation helpers shared by placement, building and sensing.

KJH
"""

import numpy as np
import math


def _fibonacci_dirs(n=2000):
    """n near-uniform unit directions (candidate limb mounts)."""
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    theta = math.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], axis=1)


def _rotation_between(a, b):
    """rotation matrix taking unit vector a onto unit vector b."""
    a = np.asarray(a, float) / np.linalg.norm(a); b = np.asarray(b, float) / np.linalg.norm(b)
    v = np.cross(a, b); c = float(np.dot(a, b))
    if c < -1.0 + 1e-9:
        # antiparallel: rotate pi about any axis perpendicular to a
        perp = np.cross(a, [1.0, 0.0, 0.0])
        if np.linalg.norm(perp) < 1e-6: perp = np.cross(a, [0.0, 1.0, 0.0])
        perp /= np.linalg.norm(perp)
        return 2.0 * np.outer(perp, perp) - np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx / (1.0 + c)


def _unit(v):
    '''find the unit vector of an input vector by dividing by the norm'''
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    return (v / n).tolist() if n > 0 else [0.0, 0.0, 1.0]
