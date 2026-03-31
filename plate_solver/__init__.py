"""
plate_solver – Quad-based astrometric plate solver.

Public API:
    solve_field(centroids, img_shape, ...) -> SolveResult
    label_stars(image, solve_result)       -> np.ndarray
"""

from .solver import solve_field, SolveResult
from .labeler import label_stars

__all__ = ["solve_field", "SolveResult", "label_stars"]
