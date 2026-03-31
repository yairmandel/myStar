"""
quad_builder.py – Build scale/rotation-invariant quad hashes from a star centroid list.

Algorithm (based on Lang et al. 2010 "Astrometry.net"):
    1. Select every combination of 4 stars {A, B, C, D}.
       A and B are the two stars with the largest pairwise separation (the "poles").
    2. Build a local coordinate frame: A → origin, B → (1, 0).
    3. Express C and D in that frame  → (cx, cy) and (dx, dy)  ∈ [0,1]².
    4. Canonical ordering: ensure cx ≤ dx  (breaks C/D symmetry).
    5. Hash vector: (cx, cy, dx, dy) — invariant to scale, rotation, translation.
"""

from __future__ import annotations

import itertools
import random
from collections import namedtuple
from typing import List, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

QuadHash = namedtuple("QuadHash", ["vec", "A", "B", "C", "D"])
"""
vec  – np.ndarray shape (4,)  : the 4D hash (cx, cy, dx, dy)
A, B – np.ndarray shape (2,)  : pixel coords of the two "pole" stars
C, D – np.ndarray shape (2,)  : pixel coords of the two inner stars
"""


# ---------------------------------------------------------------------------
# Core helpers
# ---------------------------------------------------------------------------

def _quad_hash_from_points(A: np.ndarray, B: np.ndarray,
                            C: np.ndarray, D: np.ndarray) -> np.ndarray | None:
    """
    Compute the 4D geometric hash for quad (A, B, C, D) where A and B are
    the pole pair (longest baseline).

    Returns the hash vector (cx, cy, dx, dy) or None if the quad is degenerate.
    """
    AB = B - A
    ab_len_sq = float(np.dot(AB, AB))
    if ab_len_sq < 1e-12:
        return None                    # degenerate: A == B

    # Rotation matrix that maps B-A direction → (1,0)
    # R = [[cos θ,  sin θ],
    #      [-sin θ, cos θ]] where cos θ = ABx/|AB|, sin θ = ABy/|AB|
    cos_t = AB[0] / np.sqrt(ab_len_sq)
    sin_t = AB[1] / np.sqrt(ab_len_sq)
    R = np.array([[cos_t, sin_t],
                  [-sin_t, cos_t]])

    # Project C and D into the (A, B) frame; scale so that |AB| = 1
    scale = ab_len_sq  # = |AB|²  – we normalise by |AB|, so divide coords by |AB|²
    def _project(P: np.ndarray) -> np.ndarray:
        v = R @ (P - A)
        return v / np.sqrt(ab_len_sq)   # lengths in [0,1] units where |AB|=1

    ch = _project(C)
    dh = _project(D)

    # Quick sanity: both C and D should end up inside a reasonable box around
    # the pole pair.  Reject quads where C or D are far outside [−0.5, 1.5].
    for p in (ch, dh):
        if np.any(np.abs(p) > 1.5):
            return None

    # Canonical ordering: swap so cx ≤ dx
    if ch[0] > dh[0]:
        ch, dh = dh, ch

    return np.array([ch[0], ch[1], dh[0], dh[1]], dtype=np.float64)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def build_quads(
    centroids: Sequence[tuple | list | np.ndarray],
    max_quads: int = 2000,
    random_seed: int = 42,
) -> List[QuadHash]:
    """
    Build scale/rotation-invariant quad hashes from a list of star centroids.

    Parameters
    ----------
    centroids   : list of (x, y) pixel coordinates
    max_quads   : maximum number of quads to return (random sample if more exist)
    random_seed : reproducibility seed for sampling

    Returns
    -------
    List of QuadHash namedtuples
    """
    pts = np.array(centroids, dtype=np.float64)   # (N, 2)
    N = len(pts)
    if N < 4:
        return []

    # Enumerate all C(N,4) combinations — cap with random sampling
    all_combos = list(itertools.combinations(range(N), 4))
    if len(all_combos) > max_quads:
        rng = random.Random(random_seed)
        all_combos = rng.sample(all_combos, max_quads)

    quads: List[QuadHash] = []
    for idx in all_combos:
        four = pts[list(idx)]  # shape (4, 2)

        # Find the pair with the largest separation (the poles)
        best_dist_sq = -1.0
        pole_i, pole_j = 0, 1
        for i, j in itertools.combinations(range(4), 2):
            d2 = float(np.sum((four[i] - four[j]) ** 2))
            if d2 > best_dist_sq:
                best_dist_sq = d2
                pole_i, pole_j = i, j

        inner = [k for k in range(4) if k not in (pole_i, pole_j)]
        A = four[pole_i]
        B = four[pole_j]
        C = four[inner[0]]
        D = four[inner[1]]

        vec = _quad_hash_from_points(A, B, C, D)
        if vec is not None:
            quads.append(QuadHash(vec=vec, A=A, B=B, C=C, D=D))

    return quads
