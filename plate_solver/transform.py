"""
transform.py – Coordinate transforms for the plate solver.

Provides:
  gnomonic_project   – RA/Dec → tangent-plane (x, y) in arcsec
  gnomonic_deproject – tangent-plane → RA/Dec
  estimate_similarity – fit a similarity transform (scale+rot+translate)
                        from matched point pairs (numpy only, no astropy)
  apply_similarity    – apply a 3×3 homogeneous similarity matrix to points
"""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Gnomonic (tangent-plane) projection
# ---------------------------------------------------------------------------

_DEG = math.pi / 180.0
_RAD = 180.0 / math.pi


def gnomonic_project(
    ra_deg: float,
    dec_deg: float,
    ra0_deg: float,
    dec0_deg: float,
) -> Tuple[float, float]:
    """
    Project (ra, dec) onto the tangent plane centred at (ra0, dec0).

    Returns
    -------
    (xi, eta) in **arcseconds** (tangent-plane / standard coordinates).
    """
    ra  = ra_deg  * _DEG
    dec = dec_deg * _DEG
    ra0  = ra0_deg  * _DEG
    dec0 = dec0_deg * _DEG

    cos_c = (math.sin(dec0) * math.sin(dec)
             + math.cos(dec0) * math.cos(dec) * math.cos(ra - ra0))
    if abs(cos_c) < 1e-15:
        raise ValueError("Point is on or behind the tangential plane.")

    xi  = (math.cos(dec) * math.sin(ra - ra0)) / cos_c
    eta = (math.cos(dec0) * math.sin(dec)
           - math.sin(dec0) * math.cos(dec) * math.cos(ra - ra0)) / cos_c

    return xi * _RAD * 3600.0, eta * _RAD * 3600.0   # → arcsec


def gnomonic_deproject(
    xi_arcsec: float,
    eta_arcsec: float,
    ra0_deg: float,
    dec0_deg: float,
) -> Tuple[float, float]:
    """
    Inverse gnomonic: tangent-plane (xi, eta) in arcsec → (RA, Dec) in degrees.
    """
    xi  = xi_arcsec  / 3600.0 * _DEG   # → radians
    eta = eta_arcsec / 3600.0 * _DEG

    ra0  = ra0_deg  * _DEG
    dec0 = dec0_deg * _DEG

    denom = math.cos(dec0) - eta * math.sin(dec0)
    ra  = ra0 + math.atan2(xi, denom)
    dec = math.atan2(
        math.sin(dec0) + eta * math.cos(dec0),
        math.sqrt(xi ** 2 + denom ** 2),
    )

    return ra * _RAD, dec * _RAD


def gnomonic_project_array(
    ra_arr: np.ndarray,
    dec_arr: np.ndarray,
    ra0_deg: float,
    dec0_deg: float,
) -> np.ndarray:
    """
    Vectorised gnomonic projection for arrays.

    Returns
    -------
    shape (N, 2) array of (xi, eta) in arcsec
    """
    ra   = ra_arr  * _DEG
    dec  = dec_arr * _DEG
    ra0  = ra0_deg  * _DEG
    dec0 = dec0_deg * _DEG

    dra = ra - ra0
    cos_c = (np.sin(dec0) * np.sin(dec)
             + np.cos(dec0) * np.cos(dec) * np.cos(dra))
    cos_c = np.where(np.abs(cos_c) < 1e-15, 1e-15, cos_c)

    xi  = np.cos(dec) * np.sin(dra) / cos_c
    eta = (np.cos(dec0) * np.sin(dec)
           - np.sin(dec0) * np.cos(dec) * np.cos(dra)) / cos_c

    return np.column_stack([xi * _RAD * 3600.0, eta * _RAD * 3600.0])


def gnomonic_deproject_array(
    xeta: np.ndarray,   # shape (N, 2) in arcsec
    ra0_deg: float,
    dec0_deg: float,
) -> np.ndarray:
    """
    Vectorised inverse gnomonic.  Returns shape (N, 2) of (ra, dec) in degrees.
    """
    xi  = xeta[:, 0] / 3600.0 * _DEG
    eta = xeta[:, 1] / 3600.0 * _DEG
    ra0  = ra0_deg  * _DEG
    dec0 = dec0_deg * _DEG

    denom = np.cos(dec0) - eta * np.sin(dec0)
    ra  = ra0 + np.arctan2(xi, denom)
    dec = np.arctan((np.sin(dec0) + eta * np.cos(dec0))
                    / np.sqrt(denom**2 + xi**2))

    return np.column_stack([ra * _RAD, dec * _RAD])


# ---------------------------------------------------------------------------
# Similarity transform (scale + rotation + translation)
# ---------------------------------------------------------------------------

def estimate_similarity(
    src_pts: np.ndarray,   # shape (N, 2) – image pixel coords
    dst_pts: np.ndarray,   # shape (N, 2) – sky tangent-plane coords (arcsec)
) -> Tuple[float, float, np.ndarray]:
    """
    Fit the best-fit similarity transform  dst ≈ s·R·src + t  using
    the closed-form solution (Horn 1987 / Umeyama 1991).

    Works correctly for N ≥ 2.

    Returns
    -------
    scale        : float   – pixels per arcsec  (or its inverse if you prefer)
    angle_deg    : float   – rotation from image North to sky North (degrees)
    matrix       : (3, 3) homogeneous transform   dst_h = M @ src_h
                   where src_h = [x, y, 1]ᵀ
    """
    src = np.array(src_pts, dtype=np.float64)
    dst = np.array(dst_pts, dtype=np.float64)
    N = len(src)
    if N < 2:
        raise ValueError("Need at least 2 point pairs.")

    mu_src = src.mean(axis=0)
    mu_dst = dst.mean(axis=0)
    src_c = src - mu_src
    dst_c = dst - mu_dst

    # Cross-covariance
    H = (src_c.T @ dst_c) / N

    # SVD
    U, S, Vt = np.linalg.svd(H)

    # Reflection check
    d = np.linalg.det(Vt.T @ U.T)
    D = np.diag([1.0, np.sign(d)])

    R = Vt.T @ D @ U.T                          # rotation matrix 2×2

    var_src = float(np.sum(src_c ** 2)) / N
    scale = float(np.sum(S * np.diag(D))) / var_src   # Umeyama scale

    t = mu_dst - scale * (R @ mu_src)

    angle_deg = math.atan2(R[1, 0], R[0, 0]) * _RAD

    # Build 3×3 homogeneous matrix
    M = np.eye(3, dtype=np.float64)
    M[:2, :2] = scale * R
    M[:2,  2] = t

    return scale, angle_deg, M


def apply_similarity(pts: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """
    Apply a 3×3 similarity (homogeneous) matrix to a set of 2D points.

    Parameters
    ----------
    pts    : shape (N, 2)
    matrix : shape (3, 3)

    Returns
    -------
    shape (N, 2) transformed points
    """
    pts = np.array(pts, dtype=np.float64)
    ones = np.ones((len(pts), 1), dtype=np.float64)
    h = np.hstack([pts, ones])          # (N, 3)
    out = (matrix @ h.T).T              # (N, 3)
    return out[:, :2]


def invert_similarity(matrix: np.ndarray) -> np.ndarray:
    """Return the inverse of a 3×3 similarity (homogeneous) transform."""
    return np.linalg.inv(matrix)
