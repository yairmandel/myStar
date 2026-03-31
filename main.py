import cv2
from pathlib import Path
from starnet_recognizer import find_stars_starnet

# Import is wrapped in try/except so the pipeline can still run if the plate
# solver dependencies (astropy / astroquery / scipy) are not yet installed.
try:
    from plate_solver import solve_field, label_stars
    _PLATE_SOLVER_AVAILABLE = True
except ImportError as _e:
    print(f"[Main] Plate solver not available ({_e}). "
          "Run: pip install astropy astroquery scipy")
    _PLATE_SOLVER_AVAILABLE = False

# Fill in your camera/telescope specs for a fast solve, or leave as None for
# a slower blind search.
HINT_SCALE_ARCSEC_PX = None
HINT_RA_DEG = None
HINT_DEC_DEG = None


def main():
    input_folder = Path("inputs")
    output_folder_starnet = Path("outputs_starnet")
    output_folder_labeled = Path("outputs_labeled")

    output_folder_starnet.mkdir(exist_ok=True)
    output_folder_labeled.mkdir(exist_ok=True)

    for path in input_folder.iterdir():
        try:
            print(f"\n{'='*60}")
            print(f"Processing: {path.name}")
            print('='*60)

            print("Running StarNet Recognition...")
            try:
                result_image_starnet, coords_starnet = find_stars_starnet(path.as_posix())
                cv2.imwrite(str(output_folder_starnet / path.name), result_image_starnet)
            except Exception as e:
                print(f"StarNet failed (weights missing?): {e}")
                coords_starnet = []

            if _PLATE_SOLVER_AVAILABLE:
                if len(coords_starnet) >= 4:
                    img_bgr = cv2.imread(path.as_posix())
                    h, w = img_bgr.shape[:2]

                    print(f"\n[PlateSolver] Solving field with {len(coords_starnet)} stars...")
                    solve_result = solve_field(
                        centroids=coords_starnet,
                        img_shape=(h, w),
                        hint_scale_arcsec_px=HINT_SCALE_ARCSEC_PX,
                        hint_ra_deg=HINT_RA_DEG,
                        hint_dec_deg=HINT_DEC_DEG,
                        catalog="hipparcos",
                        mag_limit=12.0,
                        min_inliers=6,
                        inlier_radius_arcsec=15.0,
                        verbose=True,
                    )

                    if solve_result.success:
                        print(f"[PlateSolver] SUCCESS: {solve_result.message}")
                        labeled_img = label_stars(img_bgr, solve_result)
                        out_path = str(output_folder_labeled / path.name)
                        cv2.imwrite(out_path, labeled_img)
                        print(f"[PlateSolver] Labeled image saved to {out_path}")
                    else:
                        print(f"[PlateSolver] Could not solve: {solve_result.message}")
                else:
                    print("[PlateSolver] Skipped: too few stars for plate solving.")

        except Exception:
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    main()
