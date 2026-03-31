"""
solver.py – Main plate-solving logic.

Usage:
    from plate_solver.solver import solve_field, SolveResult

    result = solve_field(
        centroids            = [(x1,y1), (x2,y2), ...],
        img_shape            = (height, width),
        hint_scale_arcsec_px = 3.5,      # optional but speeds things up
        hint_ra_deg          = 83.82,    # approximate RA (optional)
        hint_dec_deg         = -5.39,    # approximate Dec (optional)
    )
    if result.success:
        print(result.ra_center, result.dec_center, result.scale_arcsec_px)
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# SolveResult
# ---------------------------------------------------------------------------

@dataclass
class SolveResult:
    """Container for a successful (or failed) plate-solve result."""

    success: bool
    """True if the solver found a valid WCS solution."""

    ra_center: float = 0.0
    """Right Ascension of the image centre (degrees)."""

    dec_center: float = 0.0
    """Declination of the image centre (degrees)."""

    scale_arcsec_px: float = 0.0
    """Pixel scale in arcsec / pixel."""

    rotation_deg: float = 0.0
    """
    Rotation of the image.  0° = North up, East left (standard orientation).
    Positive = clockwise.
    """

    pixel_to_radec: Optional[Callable] = field(default=None, repr=False)
    """Callable (x, y) → (ra_deg, dec_deg) using the solved WCS."""

    radec_to_pixel: Optional[Callable] = field(default=None, repr=False)
    """Callable (ra_deg, dec_deg) → (x_px, y_px) using the solved WCS."""

    inliers: List[dict] = field(default_factory=list)
    """
    List of matched stars.  Each dict has:
        img_x, img_y  – pixel position in the image
        ra, dec       – matched catalog RA/Dec (degrees)
        name          – catalog identifier (e.g. "HIP 12345")
    """

    n_inliers: int = 0
    """Number of inlier matches."""

    message: str = ""
    """Human-readable status / error message."""


# ---------------------------------------------------------------------------
# Helper: compute field-of-view radius for catalog query
# ---------------------------------------------------------------------------

def _fov_radius(img_shape: Tuple[int, int], scale_arcsec_px: float) -> float:
    """Return the half-diagonal FOV in degrees."""
    h, w = img_shape
    diag_px = math.hypot(h, w) / 2.0
    return diag_px * scale_arcsec_px / 3600.0


# ---------------------------------------------------------------------------
# Verify a transform hypothesis
# ---------------------------------------------------------------------------

def _verify_hypothesis(
    img_pts: np.ndarray,          # (N, 2) image pixels
    cat_ra: np.ndarray,           # (M,) catalog RA
    cat_dec: np.ndarray,          # (M,) catalog Dec
    ra0_deg: float,
    dec0_deg: float,
    scale_arcsec_px: float,
    inv_matrix: np.ndarray,       # 3×3 similarity that maps pixel → sky arcsec
    inlier_radius_arcsec: float,
    cat_names: Optional[List[str]] = None,
) -> Tuple[int, List[dict]]:
    """
    Project image centroids to sky coords using the given transform,
    then count how many fall within `inlier_radius_arcsec` of any catalog star.

    Returns (n_inliers, inliers_list).
    """
    from .transform import apply_similarity, gnomonic_deproject_array, gnomonic_project_array
    from scipy.spatial import KDTree  # type: ignore

    # Convert image pixels → tangent-plane arcsec
    sky_pts = apply_similarity(img_pts, inv_matrix)   # (N, 2) arcsec

    # Build a KDTree on catalog tangent-plane positions for fast lookup
    cat_sky = gnomonic_project_array(cat_ra, cat_dec, ra0_deg, dec0_deg)  # (M,2)
    tree = KDTree(cat_sky)

    inliers = []
    radius = inlier_radius_arcsec

    dists, idxs = tree.query(sky_pts, k=1, workers=1)
    for i, (dist, j) in enumerate(zip(dists, idxs)):
        if dist <= radius:
            # Deproject the sky position back to RA/Dec
            xi, eta = float(sky_pts[i, 0]), float(sky_pts[i, 1])
            from .transform import gnomonic_deproject
            ra_i, dec_i = gnomonic_deproject(xi, eta, ra0_deg, dec0_deg)
            name = cat_names[j] if cat_names else f"cat#{j}"
            inliers.append({
                "img_x": float(img_pts[i, 0]),
                "img_y": float(img_pts[i, 1]),
                "ra":    ra_i,
                "dec":   dec_i,
                "sky_xi":  xi,
                "sky_eta": eta,
                "name":  name,
            })

    return len(inliers), inliers


# ---------------------------------------------------------------------------
# Main solver
# ---------------------------------------------------------------------------

def solve_field(
    centroids: Sequence,
    img_shape: Tuple[int, int],
    hint_scale_arcsec_px: Optional[float] = None,
    hint_ra_deg: Optional[float] = None,
    hint_dec_deg: Optional[float] = None,
    catalog: str = "hipparcos",
    mag_limit: float = 12.0,
    hash_tol: float = 0.02,
    min_inliers: int = 6,
    inlier_radius_arcsec: float = 15.0,
    max_image_quads: int = 1500,
    max_catalog_quads: int = 3000,
    verbose: bool = True,
) -> SolveResult:
    """
    Solve the astrometric plate — find the WCS mapping from image pixels to
    sky coordinates (RA/Dec) using a quad-based geometric hash algorithm.

    Parameters
    ----------
    centroids            : detected star (x, y) pixel positions
    img_shape            : (height, width) of the image
    hint_scale_arcsec_px : approximate pixel scale; strongly recommended
    hint_ra_deg          : approximate RA of image centre (degrees)
    hint_dec_deg         : approximate Dec of image centre (degrees)
    catalog              : which catalog to use ('hipparcos')
    mag_limit            : magnitude cut-off for catalog stars
    hash_tol             : 4D KDTree query radius for hash matching
    min_inliers          : minimum inliers to accept a solution
    inlier_radius_arcsec : match radius for inlier counting (arcsec)
    max_image_quads      : max image quads to generate
    max_catalog_quads    : max catalog quads per region
    verbose              : print progress messages

    Returns
    -------
    SolveResult (check .success)
    """
    from .quad_builder import build_quads
    from .transform import (apply_similarity, estimate_similarity,
                             gnomonic_deproject_array,
                             gnomonic_project_array, invert_similarity)
    from .catalog_manager import (build_catalog_quad_index, fetch_region,
                                   load_catalog)
    from scipy.spatial import KDTree  # type: ignore

    img_pts = np.array(list(centroids), dtype=np.float64)
    if len(img_pts) < 4:
        return SolveResult(success=False,
                           message=f"Too few centroids ({len(img_pts)} < 4).")

    # ── 1. Build image quad hashes ──────────────────────────────────────────
    if verbose:
        print(f"[PlateSolver] Building image quads from {len(img_pts)} centroids…")
    img_quads = build_quads(img_pts, max_quads=max_image_quads)
    if not img_quads:
        return SolveResult(success=False, message="Could not build image quads.")
    img_vecs = np.array([q.vec for q in img_quads], dtype=np.float64)
    if verbose:
        print(f"[PlateSolver] {len(img_quads)} image quads built.")

    # ── 2. Load catalog ─────────────────────────────────────────────────────
    if verbose:
        print("[PlateSolver] Loading catalog…")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cat_df = load_catalog(catalog=catalog, mag_limit=mag_limit)
    if verbose:
        print(f"[PlateSolver] Catalog loaded: {len(cat_df)} stars.")

    # ── 3. Determine scale candidates ───────────────────────────────────────
    if hint_scale_arcsec_px is not None:
        # ±40 % around the hint
        s = hint_scale_arcsec_px
        scale_candidates = [s * f for f in (0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4)]
    else:
        # Blind: coarse scale grid 0.5 – 30 arcsec/px
        scale_candidates = [
            0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0,
            6.0, 7.0, 8.0, 10.0, 12.0, 15.0, 20.0, 25.0, 30.0,
        ]
        if verbose:
            print("[PlateSolver] No scale hint — blind search (slow).")

    # ── 4. Determine RA/Dec candidates ──────────────────────────────────────
    # Image centre in pixel coords
    h, w = img_shape
    cx_px, cy_px = w / 2.0, h / 2.0

    if hint_ra_deg is not None and hint_dec_deg is not None:
        center_candidates = [(hint_ra_deg, hint_dec_deg)]
    else:
        # Blind RA/Dec: use a coarse grid of 5-deg spacing
        center_candidates = [
            (ra, dec)
            for dec in range(-80, 85, 10)
            for ra  in range(0, 360, 10)
        ]
        if verbose:
            print("[PlateSolver] No RA/Dec hint — blind search (very slow).")

    # ── 5. Main search loop ──────────────────────────────────────────────────
    best_result = SolveResult(success=False, n_inliers=0,
                              message="No matching hypothesis found.")

    for ra0, dec0 in center_candidates:
        for scale in scale_candidates:

            fov_radius = _fov_radius(img_shape, scale) * 1.5 + 2.0   # deg + margin
            region = fetch_region(cat_df, ra0, dec0, fov_radius)
            if len(region) < 4:
                continue

            # Build catalog quad index for this (center, scale)
            cat_tree, cat_meta = build_catalog_quad_index(
                region, ra0, dec0, scale, img_shape, max_quads=max_catalog_quads
            )
            if not cat_meta:
                continue

            # Query each image quad hash against the catalog KDTree
            indices_list = cat_tree.query_ball_point(img_vecs, r=hash_tol)

            hypotheses_tried: set = set()

            for img_q_idx, cat_matches in enumerate(indices_list):
                if not cat_matches:
                    continue

                img_q = img_quads[img_q_idx]

                for cat_idx in cat_matches:
                    meta = cat_meta[cat_idx]

                    # Recover similarity transform from the matched quad pair:
                    # Image points (pixel) → sky tangent-plane (arcsec)
                    # We use just the two pole stars (A, B) from each quad
                    # for a robust 2-point estimate, then refine with C & D.
                    A_cat_ra,  A_cat_dec  = meta["A_radec"]
                    B_cat_ra,  B_cat_dec  = meta["B_radec"]
                    C_cat_ra,  C_cat_dec  = meta["C_radec"]
                    D_cat_ra,  D_cat_dec  = meta["D_radec"]

                    try:
                        A_sky = gnomonic_project_array(
                            np.array([A_cat_ra, B_cat_ra, C_cat_ra, D_cat_ra]),
                            np.array([A_cat_dec, B_cat_dec, C_cat_dec, D_cat_dec]),
                            ra0, dec0,
                        )  # (4, 2) arcsec

                        src = np.array([img_q.A, img_q.B, img_q.C, img_q.D])  # pixel
                        dst = A_sky                                              # arcsec

                        _, angle_deg, M = estimate_similarity(src, dst)

                        # Deduplication: round to avoid rechecking near-identical hypotheses
                        tx = round(M[0, 2] / 100) * 100
                        ty = round(M[1, 2] / 100) * 100
                        ang = round(angle_deg, 0)
                        sc  = round(abs(M[0, 0]), 2)
                        key = (tx, ty, ang, sc)
                        if key in hypotheses_tried:
                            continue
                        hypotheses_tried.add(key)

                        # Find scale from the matrix
                        solved_scale = 1.0 / math.sqrt(M[0, 0]**2 + M[0, 1]**2) if (M[0, 0]**2 + M[0, 1]**2) > 0 else scale

                        # ── Verify ──────────────────────────────────────────
                        n_inliers, inliers = _verify_hypothesis(
                            img_pts    = img_pts,
                            cat_ra     = np.asarray(region["ra"],  dtype=np.float64),
                            cat_dec    = np.asarray(region["dec"], dtype=np.float64),
                            ra0_deg    = ra0,
                            dec0_deg   = dec0,
                            scale_arcsec_px = solved_scale,
                            inv_matrix = M,
                            inlier_radius_arcsec = inlier_radius_arcsec,
                            cat_names  = list(region["name"]),
                        )

                        if n_inliers >= min_inliers and n_inliers > best_result.n_inliers:
                            # Compute the RA/Dec of the image centre
                            cx_sky = apply_similarity(
                                np.array([[cx_px, cy_px]]), M
                            )[0]
                            from .transform import gnomonic_deproject
                            ra_ctr, dec_ctr = gnomonic_deproject(
                                float(cx_sky[0]), float(cx_sky[1]), ra0, dec0
                            )

                            # Build closures for pixel↔sky conversion
                            _M  = M.copy()
                            _iM = invert_similarity(M)
                            _r0, _d0 = ra0, dec0

                            def _p2r(x, y, __M=_M, __r0=_r0, __d0=_d0):
                                from .transform import (apply_similarity,
                                                        gnomonic_deproject)
                                s = apply_similarity(np.array([[x, y]]), __M)[0]
                                return gnomonic_deproject(s[0], s[1], __r0, __d0)

                            def _r2p(ra, dec, __iM=_iM, __r0=_r0, __d0=_d0):
                                from .transform import (apply_similarity,
                                                        gnomonic_project)
                                xi, eta = gnomonic_project(ra, dec, __r0, __d0)
                                return apply_similarity(np.array([[xi, eta]]), __iM)[0]

                            best_result = SolveResult(
                                success         = True,
                                ra_center       = ra_ctr,
                                dec_center      = dec_ctr,
                                scale_arcsec_px = solved_scale,
                                rotation_deg    = angle_deg,
                                pixel_to_radec  = _p2r,
                                radec_to_pixel  = _r2p,
                                inliers         = inliers,
                                n_inliers       = n_inliers,
                                message         = (
                                    f"Solved: RA={ra_ctr:.4f}° Dec={dec_ctr:.4f}° "
                                    f"scale={solved_scale:.3f}\"/px "
                                    f"rot={angle_deg:.1f}° "
                                    f"inliers={n_inliers}"
                                ),
                            )

                            if verbose:
                                print(f"[PlateSolver] ✓ {best_result.message}")

                            # Early-exit if we have a very strong solution
                            if n_inliers >= 2 * min_inliers:
                                return best_result

                    except Exception:
                        continue   # skip bad hypotheses silently

    return best_result
