"""
labeler.py – Draw catalog star labels onto an image.

Usage:
    from plate_solver.labeler import label_stars

    labeled = label_stars(image_bgr, solve_result)
    cv2.imwrite("result.jpg", labeled)
"""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np

from .solver import SolveResult


def label_stars(
    image: np.ndarray,
    solve_result: SolveResult,
    draw_circles: bool = True,
    circle_color: Tuple[int, int, int] = (0, 200, 255),   # amber/orange
    text_color: Tuple[int, int, int] = (255, 255, 255),   # white
    circle_radius: int = 12,
    circle_thickness: int = 1,
    font_scale: float = 0.40,
    font_thickness: int = 1,
    label_offset: Tuple[int, int] = (14, 4),
    draw_center_marker: bool = True,
    draw_info_box: bool = True,
) -> np.ndarray:
    """
    Annotate an image with catalog star labels from a plate-solve result.

    Parameters
    ----------
    image             : BGR image (numpy array)
    solve_result      : a successful SolveResult from solve_field()
    draw_circles      : draw a circle around each matched inlier
    circle_color      : BGR colour for circles
    text_color        : BGR colour for labels
    circle_radius     : radius of annotation circles (pixels)
    circle_thickness  : line thickness for circles
    font_scale        : OpenCV font scale for labels
    font_thickness    : font stroke thickness
    label_offset      : (dx, dy) pixel offset of label from circle centre
    draw_center_marker: draw a "+" at the solved field centre
    draw_info_box     : draw a translucent info overlay in the top-left corner

    Returns
    -------
    Annotated copy of `image` (the original is NOT modified).
    """
    out = image.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX

    if not solve_result.success:
        _draw_text(out, "PLATE SOLVE FAILED", (10, 30), font,
                   0.6, (0, 0, 255), 2)
        return out

    # ── Draw each inlier star ────────────────────────────────────────────────
    for star in solve_result.inliers:
        x = int(round(star["img_x"]))
        y = int(round(star["img_y"]))
        name: str = star.get("name", "")

        if draw_circles:
            cv2.circle(out, (x, y), circle_radius, circle_color, circle_thickness,
                       lineType=cv2.LINE_AA)

        # Label: shift to avoid overlap with circle
        tx = x + label_offset[0]
        ty = y + label_offset[1]
        # Drop the "HIP " prefix if showing many labels to save space
        short_name = name.replace("HIP ", "H") if name.startswith("HIP") else name
        _draw_text_outlined(out, short_name, (tx, ty), font,
                            font_scale, text_color, font_thickness)

    # ── Field-centre crosshair ────────────────────────────────────────────────
    if draw_center_marker:
        h, w = out.shape[:2]
        cx, cy = w // 2, h // 2
        arm = 20
        col = (0, 255, 200)
        cv2.line(out, (cx - arm, cy), (cx + arm, cy), col, 1, cv2.LINE_AA)
        cv2.line(out, (cx, cy - arm), (cx, cy + arm), col, 1, cv2.LINE_AA)

    # ── Info overlay ─────────────────────────────────────────────────────────
    if draw_info_box:
        lines = [
            f"RA:    {solve_result.ra_center:>9.4f} deg",
            f"Dec:   {solve_result.dec_center:>9.4f} deg",
            f"Scale: {solve_result.scale_arcsec_px:>7.3f} \"/px",
            f"Rot:   {solve_result.rotation_deg:>7.1f} deg",
            f"Stars: {solve_result.n_inliers}",
        ]
        _draw_info_box(out, lines, origin=(10, 10), font=font,
                       font_scale=0.45, text_color=(240, 240, 240),
                       bg_color=(0, 0, 0), alpha=0.55)

    return out


# ---------------------------------------------------------------------------
# Internal drawing helpers
# ---------------------------------------------------------------------------

def _draw_text(img, text, org, font, scale, color, thickness):
    cv2.putText(img, text, org, font, scale, color, thickness, cv2.LINE_AA)


def _draw_text_outlined(img, text, org, font, scale, fg_color, thickness):
    """Draw text with a dark outline for readability on any background."""
    shadow = (0, 0, 0)
    for dx, dy in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
        cv2.putText(img, text, (org[0] + dx, org[1] + dy),
                    font, scale, shadow, thickness + 1, cv2.LINE_AA)
    cv2.putText(img, text, org, font, scale, fg_color, thickness, cv2.LINE_AA)


def _draw_info_box(img, lines, origin, font, font_scale, text_color, bg_color, alpha):
    """Draw a semi-transparent box with text lines."""
    (ox, oy) = origin
    line_h = int(font_scale * 35)
    pad = 8
    max_w = 0
    for line in lines:
        (tw, _), _ = cv2.getTextSize(line, font, font_scale, 1)
        max_w = max(max_w, tw)

    bx1, by1 = ox, oy
    bx2 = ox + max_w + 2 * pad
    by2 = oy + len(lines) * line_h + 2 * pad

    # Clip to image bounds
    h, w = img.shape[:2]
    bx2 = min(bx2, w - 1)
    by2 = min(by2, h - 1)

    # Draw translucent rectangle
    roi = img[by1:by2, bx1:bx2]
    if roi.size > 0:
        bg_patch = np.full_like(roi, bg_color)
        blended  = cv2.addWeighted(bg_patch, alpha, roi, 1 - alpha, 0.0)
        img[by1:by2, bx1:bx2] = blended

    # Draw text
    for i, line in enumerate(lines):
        ty = oy + pad + (i + 1) * line_h
        _draw_text_outlined(img, line, (ox + pad, ty), font, font_scale,
                             text_color, 1)
