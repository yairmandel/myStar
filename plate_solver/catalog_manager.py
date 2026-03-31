"""
catalog_manager.py – Download, cache, and index a star catalog for plate solving.

Default catalog: Hipparcos (VizieR I/239/hip_main), ~118 000 stars, mag ≤ 12.4.
The catalog is downloaded once and cached as a numpy .npy file so subsequent
runs are instant.

Public API:
    load_catalog(catalog='hipparcos', mag_limit=12.0) -> pd.DataFrame
    fetch_region(df, ra0, dec0, radius_deg)           -> pd.DataFrame (subset)
    build_catalog_quad_index(region_df, ...)          -> (KDTree, list[dict])
"""

from __future__ import annotations

import os
import warnings
from pathlib import Path
from typing import List, Tuple

import numpy as np

# Optional: pandas (used only for the catalog DataFrame interface)
try:
    import pandas as pd
    _HAS_PANDAS = True
except ImportError:
    _HAS_PANDAS = False

# Default cache directory next to this file's package root
_CACHE_DIR = Path(__file__).parent.parent / "catalog_cache"

# ---------------------------------------------------------------------------
# Catalog download / load
# ---------------------------------------------------------------------------

def _hipparcos_cache_path() -> Path:
    return _CACHE_DIR / "hipparcos.npy"


def _download_hipparcos(mag_limit: float) -> np.ndarray:
    """
    Download Hipparcos catalog via astroquery.vizier.
    Returns structured numpy array with fields: ra, dec, mag, hip_id.
    """
    from astroquery.vizier import Vizier   # type: ignore
    print("[CatalogManager] Downloading Hipparcos catalog via astroquery "
          "(this happens only once)…")

    viz = Vizier(columns=["HIP", "RArad", "DErad", "Vmag"],
                 row_limit=-1,
                 timeout=120)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tables = viz.get_catalogs("I/239/hip_main")

    tbl = tables[0]
    # Filter by magnitude
    mask = tbl["Vmag"].filled(99.0) <= mag_limit
    tbl  = tbl[mask]

    dtype = np.dtype([
        ("hip_id", np.int32),
        ("ra",     np.float64),
        ("dec",    np.float64),
        ("mag",    np.float32),
    ])
    arr = np.zeros(len(tbl), dtype=dtype)
    arr["hip_id"] = np.array(tbl["HIP"].filled(0),       dtype=np.int32)
    arr["ra"]     = np.array(tbl["RArad"].filled(0.0),   dtype=np.float64) * (180.0 / np.pi)
    arr["dec"]    = np.array(tbl["DErad"].filled(0.0),   dtype=np.float64) * (180.0 / np.pi)
    arr["mag"]    = np.array(tbl["Vmag"].filled(99.0),   dtype=np.float32)
    return arr


def load_catalog(
    catalog: str = "hipparcos",
    mag_limit: float = 12.0,
) -> "pd.DataFrame":
    """
    Load (and cache) the star catalog.

    Returns a DataFrame with columns: ra (deg), dec (deg), mag, name (str).
    """
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = _hipparcos_cache_path()

    if cache_path.exists():
        arr = np.load(str(cache_path), allow_pickle=False)
    else:
        arr = _download_hipparcos(mag_limit)
        np.save(str(cache_path), arr)
        print(f"[CatalogManager] Saved {len(arr)} stars to {cache_path}")

    if _HAS_PANDAS:
        import pandas as pd
        df = pd.DataFrame({
            "ra":    arr["ra"],
            "dec":   arr["dec"],
            "mag":   arr["mag"],
            "name":  [f"HIP {h}" for h in arr["hip_id"]],
        })
        # Apply magnitude filter (cache may have been built with a different limit)
        df = df[df["mag"] <= mag_limit].reset_index(drop=True)
        return df
    else:
        # Return a simple dict-based namespace if pandas not available
        mask = arr["mag"] <= mag_limit
        arr  = arr[mask]
        class _SimpleDF:   # minimal duck-typed DataFrame
            def __init__(self, a):
                self.ra   = a["ra"]
                self.dec  = a["dec"]
                self.mag  = a["mag"]
                self.name = [f"HIP {h}" for h in a["hip_id"]]
                self._len = len(a)
            def __len__(self): return self._len
            def iterrows(self):
                for i in range(self._len):
                    yield i, type("R", (), {
                        "ra": self.ra[i], "dec": self.dec[i],
                        "mag": self.mag[i], "name": self.name[i]})()
        return _SimpleDF(arr)


# ---------------------------------------------------------------------------
# Region query (spherical cap filter)
# ---------------------------------------------------------------------------

def fetch_region(
    catalog_df,
    ra0_deg: float,
    dec0_deg: float,
    radius_deg: float,
) -> "pd.DataFrame":
    """
    Return catalog rows within a spherical cap of `radius_deg` centred on
    (ra0_deg, dec0_deg).  Uses dot-product filtering (fast, numpy-only).
    """
    ra  = np.radians(np.asarray(catalog_df["ra"],  dtype=np.float64))
    dec = np.radians(np.asarray(catalog_df["dec"], dtype=np.float64))
    ra0  = np.radians(ra0_deg)
    dec0 = np.radians(dec0_deg)

    # Great-circle dot product
    cos_sep = (np.sin(dec0) * np.sin(dec)
               + np.cos(dec0) * np.cos(dec) * np.cos(ra - ra0))
    cos_sep = np.clip(cos_sep, -1.0, 1.0)
    within  = cos_sep >= np.cos(np.radians(radius_deg))

    if _HAS_PANDAS:
        return catalog_df[within].reset_index(drop=True)
    else:
        # Simple namespace subset
        import types
        ns = types.SimpleNamespace()
        ns.ra   = catalog_df.ra[within]
        ns.dec  = catalog_df.dec[within]
        ns.mag  = catalog_df.mag[within]
        ns.name = [catalog_df.name[i] for i in np.where(within)[0]]
        ns._len = int(within.sum())
        ns.__len__ = lambda self=ns: self._len
        def _iterrows(self=ns):
            for i in range(self._len):
                yield i, types.SimpleNamespace(
                    ra=self.ra[i], dec=self.dec[i],
                    mag=self.mag[i], name=self.name[i])
        ns.iterrows = _iterrows
        return ns


# ---------------------------------------------------------------------------
# Catalog Quad Index
# ---------------------------------------------------------------------------

def build_catalog_quad_index(
    region_df,
    ra0_deg: float,
    dec0_deg: float,
    scale_arcsec_px: float,
    img_shape: Tuple[int, int],
    max_quads: int = 3000,
) -> Tuple:
    """
    Project the catalog region to a tangent plane, build quads, and return
    a KDTree on the 4D hash vectors together with quad metadata.

    Parameters
    ----------
    region_df        : subset from load_catalog / fetch_region
    ra0_deg          : tangent-point RA
    dec0_deg         : tangent-point Dec
    scale_arcsec_px  : pixel scale (arcsec per pixel)
    img_shape        : (height, width) of the target image
    max_quads        : max number of catalog quads to build

    Returns
    -------
    (kdtree, quad_meta)
    kdtree     : scipy.spatial.KDTree  keyed on 4D hash vectors
    quad_meta  : list of dicts with keys: A_radec, B_radec, C_radec, D_radec
                 (each is a (ra, dec) tuple for the four catalog stars in the quad)
    """
    from scipy.spatial import KDTree  # type: ignore
    from .transform import gnomonic_project_array
    from .quad_builder import build_quads

    ra  = np.asarray(region_df["ra"],  dtype=np.float64)
    dec = np.asarray(region_df["dec"], dtype=np.float64)

    # Project to tangent plane (arcsec), then to pixel-equivalent coords
    sky_xy = gnomonic_project_array(ra, dec, ra0_deg, dec0_deg)  # (N,2) arcsec
    px_xy  = sky_xy / scale_arcsec_px                             # (N,2) pixels

    centroids_px = list(map(tuple, px_xy))
    quads = build_quads(centroids_px, max_quads=max_quads)

    if not quads:
        return KDTree([[0, 0, 0, 0]]), []   # empty — caller handles this

    # Build the KDTree
    vecs = np.array([q.vec for q in quads], dtype=np.float64)   # (M, 4)
    tree = KDTree(vecs)

    # Metadata: map pixel coords back to catalog RA/Dec via index
    # We need to know which catalog star index each quad point came from.
    # Re-map: find the nearest catalog star to each quad corner.
    px_arr = px_xy  # (N,2)

    def _nearest_cat_idx(pt: np.ndarray) -> int:
        diffs = px_arr - pt
        dists = np.sum(diffs ** 2, axis=1)
        return int(np.argmin(dists))

    quad_meta: List[dict] = []
    for q in quads:
        iA = _nearest_cat_idx(q.A)
        iB = _nearest_cat_idx(q.B)
        iC = _nearest_cat_idx(q.C)
        iD = _nearest_cat_idx(q.D)

        names = list(region_df["name"]) if hasattr(region_df, "__len__") else []
        def _name(i):
            try:
                return names[i] if names else f"#{i}"
            except (IndexError, TypeError):
                return f"#{i}"

        quad_meta.append({
            "A_radec": (ra[iA], dec[iA]), "A_name": _name(iA),
            "B_radec": (ra[iB], dec[iB]), "B_name": _name(iB),
            "C_radec": (ra[iC], dec[iC]), "C_name": _name(iC),
            "D_radec": (ra[iD], dec[iD]), "D_name": _name(iD),
        })

    return tree, quad_meta
