"""Small, dependency-free rotation / transform helpers (numpy only).

Conventions used everywhere in ArmSim:
  * Internal units are SI: metres and radians.
  * Roll-pitch-yaw (RPY) is the fixed-axis X-Y-Z convention:
        R = Rz(yaw) @ Ry(pitch) @ Rx(roll)
  * Homogeneous transforms are 4x4 numpy arrays.
"""
from __future__ import annotations

import numpy as np


def rot_x(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_y(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_z(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def rpy_to_R(roll: float, pitch: float, yaw: float) -> np.ndarray:
    return rot_z(yaw) @ rot_y(pitch) @ rot_x(roll)


def R_to_rpy(R: np.ndarray) -> np.ndarray:
    """Inverse of rpy_to_R. Returns [roll, pitch, yaw] in radians."""
    sy = -R[2, 0]
    sy = np.clip(sy, -1.0, 1.0)
    pitch = np.arcsin(sy)
    if abs(np.cos(pitch)) > 1e-8:
        roll = np.arctan2(R[2, 1], R[2, 2])
        yaw = np.arctan2(R[1, 0], R[0, 0])
    else:  # gimbal lock: put everything into yaw
        roll = 0.0
        yaw = np.arctan2(-R[0, 1], R[1, 1])
    return np.array([roll, pitch, yaw])


def make_T(R: np.ndarray | None = None, p=None) -> np.ndarray:
    T = np.eye(4)
    if R is not None:
        T[:3, :3] = R
    if p is not None:
        T[:3, 3] = p
    return T


def pose_to_T(xyz, rpy) -> np.ndarray:
    return make_T(rpy_to_R(*rpy), np.asarray(xyz, dtype=float))


def T_to_pose(T: np.ndarray):
    return T[:3, 3].copy(), R_to_rpy(T[:3, :3])


def inv_T(T: np.ndarray) -> np.ndarray:
    R, p = T[:3, :3], T[:3, 3]
    Ti = np.eye(4)
    Ti[:3, :3] = R.T
    Ti[:3, 3] = -R.T @ p
    return Ti


def skew(v) -> np.ndarray:
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def rotvec_from_R(R: np.ndarray) -> np.ndarray:
    """Matrix log: rotation matrix -> axis*angle vector (robust near 0 and pi)."""
    cos_a = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    angle = np.arccos(cos_a)
    if angle < 1e-9:
        return np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) * 0.5
    if np.pi - angle < 1e-6:
        # near 180 deg: axis from the diagonal
        M = (R + np.eye(3)) / 2.0
        axis = np.sqrt(np.clip(np.diag(M), 0, None))
        i = int(np.argmax(axis))
        axis[i] = np.sqrt(M[i, i])
        for j in range(3):
            if j != i:
                axis[j] = M[i, j] / axis[i]
        axis /= np.linalg.norm(axis)
        return axis * angle
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return w * (angle / (2.0 * np.sin(angle)))


def R_from_rotvec(w) -> np.ndarray:
    w = np.asarray(w, dtype=float)
    angle = np.linalg.norm(w)
    if angle < 1e-12:
        return np.eye(3) + skew(w)
    k = skew(w / angle)
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * (k @ k)


def pose_error(T_current: np.ndarray, T_target: np.ndarray) -> np.ndarray:
    """6-vector error [dx, dy, dz, wx, wy, wz] in the base frame.

    Position part is target - current (metres). Rotation part is the rotation
    vector that takes the current orientation to the target (radians).
    """
    e = np.empty(6)
    e[:3] = T_target[:3, 3] - T_current[:3, 3]
    e[3:] = rotvec_from_R(T_target[:3, :3] @ T_current[:3, :3].T)
    return e


def interpolate_T(T0: np.ndarray, T1: np.ndarray, s: float) -> np.ndarray:
    """Straight-line position + slerp orientation, s in [0, 1]."""
    p = (1 - s) * T0[:3, 3] + s * T1[:3, 3]
    dR = rotvec_from_R(T1[:3, :3] @ T0[:3, :3].T)
    R = R_from_rotvec(dR * s) @ T0[:3, :3]
    return make_T(R, p)


def wrap_angle(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi
