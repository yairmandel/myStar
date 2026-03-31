# Project Summary

## Purpose
This project detects stars in night-sky images using StarNet and can optionally plate-solve the field to label stars with catalog identities.

## Main Pipeline
1. Read images from `inputs/`.
2. Run the StarNet-based detector (`starnet_recognizer.py`).
3. Save detection outputs to `outputs_starnet/`.
4. If plate-solver dependencies are available, solve astrometry and write labeled results to `outputs_labeled/`.

## Core Files
- `main.py`: end-to-end orchestration across input images.
- `starnet_recognizer.py`: StarNet inference and centroid extraction from residual star mask.
- `starnet_model.py`: StarNet architecture/training utilities.
- `plate_solver/solver.py`: quad-hash based astrometric solving.
- `plate_solver/catalog_manager.py`: Hipparcos catalog loading/caching/querying.
- `plate_solver/labeler.py`: draws star labels and solve metadata overlays.

## Dependencies
From `requirements.txt`:
- Core: `opencv-python`, `numpy<2`, `tensorflow`
- Plate solver: `astropy`, `astroquery`, `scipy`

## Notes
- The repository already contains model/weight artifacts and example outputs.
- StarNet setup can be sensitive to weight filenames/paths; ensure expected `.h5` files exist before running.
