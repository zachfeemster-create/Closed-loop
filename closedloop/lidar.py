"""LiDAR -> spatial profiles for Closed Loop.

Source observations remain spatial observations. No interpolation, clock inference,
CRS transformation or certified terrain reconstruction is performed here.
LAS/LAZ is parsed using optional laspy, and large clouds are sampled by fixed
seeded, stratified file-order positions so a run is reproducible.
"""
from __future__ import annotations

import io
import math
import os
from typing import Any

import numpy as np
import pandas as pd

MAX_SAMPLE = 200_000


def _selection(n: int, limit: int, seed: int) -> np.ndarray:
    """Deterministic, unique, stratified point indices, ordered as supplied."""
    if n <= 0:
        raise ValueError("No points in source.")
    k = min(n, int(limit))
    if k < 1:
        raise ValueError("The point limit must be positive.")
    if k == n:
        return np.arange(n, dtype=np.int64)
    rng = np.random.default_rng(seed)
    # Exactly one random point in each non-overlapping interval.
    a = np.floor(np.arange(k, dtype=float) * n / k).astype(np.int64)
    b = np.floor((np.arange(1, k + 1, dtype=float)) * n / k).astype(np.int64)
    return a + (rng.random(k) * np.maximum(1, b - a)).astype(np.int64)


def _column(df: pd.DataFrame, *aliases: str, optional: bool = False):
    norm = {str(c).strip().lower(): c for c in df.columns}
    for key in aliases:
        if key.lower() in norm:
            return pd.to_numeric(df[norm[key.lower()]], errors="coerce").to_numpy(float)
    if optional:
        return None
    raise ValueError("Missing required coordinate column (expected X, Y, Z).")


def _from_csv(raw: bytes, limit: int, seed: int) -> dict[str, Any]:
    try:
        data = pd.read_csv(io.BytesIO(raw), sep=None, engine="python", on_bad_lines="error")
    except Exception as e:
        raise ValueError("Could not read CSV point cloud: " + str(e)) from e
    x = _column(data, "X")
    y = _column(data, "Y")
    z = _column(data, "Z", "Elevation")
    intensity = _column(data, "Intensity", optional=True)
    classification = _column(data, "Classification", optional=True)
    n = len(data)
    selected = _selection(n, limit, seed)
    return dict(x=x[selected], y=y[selected], z=z[selected],
                intensity=None if intensity is None else intensity[selected],
                classification=None if classification is None else classification[selected],
                total_points=n, crs=None, format="CSV XYZ")


def _from_las(raw: bytes, limit: int, seed: int) -> dict[str, Any]:
    try:
        import laspy
    except ImportError as e:
        raise ValueError("LAS/LAZ requires laspy. Install the app's requirements first.") from e
    try:
        with laspy.open(io.BytesIO(raw)) as reader:
            n = int(reader.header.point_count)
            selected = _selection(n, limit, seed)
            try:
                coord_ref = reader.header.parse_crs()
                crs = coord_ref.to_string() if coord_ref else None
            except Exception:
                crs = None
            out = {k: [] for k in ("x", "y", "z", "intensity", "classification")}
            pos = 0
            for chunk in reader.chunk_iterator(100_000):
                end = pos + len(chunk)
                lo, hi = np.searchsorted(selected, [pos, end], side="left")
                if hi > lo:
                    take = selected[lo:hi] - pos
                    for key in out:
                        out[key].append(np.asarray(getattr(chunk, key))[take])
                pos = end
            if not out["x"]:
                raise ValueError("No readable points found in LAS/LAZ.")
            return dict(**{key: np.concatenate(vals).astype(float) for key, vals in out.items()},
                        total_points=n, crs=crs, format="LAS/LAZ")
    except ValueError:
        raise
    except Exception as e:
        raise ValueError("Could not read LAS/LAZ: " + str(e)) from e


def read_cloud(raw: bytes, filename: str, max_points: int = MAX_SAMPLE, seed: int = 20261202) -> dict[str, Any]:
    """Parse uploaded LAS/LAZ/CSV bytes without opening network connections or writing files."""
    if not raw:
        raise ValueError("The uploaded file is empty.")
    if max_points < 24 or max_points > MAX_SAMPLE:
        raise ValueError(f"max_points must be between 24 and {MAX_SAMPLE}.")
    ext = os.path.splitext(filename.lower())[1]
    if ext in (".las", ".laz"):
        cloud = _from_las(raw, max_points, seed)
    elif ext in (".csv", ".txt", ".xyz"):
        cloud = _from_csv(raw, max_points, seed)
    else:
        raise ValueError("Supported: .las, .laz, .csv, .txt, .xyz (XYZ table).")
    good = np.isfinite(cloud["x"]) & np.isfinite(cloud["y"]) & np.isfinite(cloud["z"])
    before = len(good)
    for col in ("x", "y", "z", "intensity", "classification"):
        if cloud[col] is not None:
            cloud[col] = cloud[col][good]
    cloud["removed_invalid_xyz"] = before - int(good.sum())
    cloud["sampled_points"] = int(good.sum())
    cloud["sample_seed"] = seed
    cloud["sample_method"] = "one seeded index per file-order stratum"
    if not good.any():
        raise ValueError("The source has no finite XYZ observations.")
    return cloud


def profiles(cloud: dict[str, Any], bins: int = 64, min_per_bin: int = 5) -> dict[str, Any]:
    """Build X/Y equal-width spatial profiles; never fill missing bins.

    Only axes with >= min_per_bin points in *every* bin qualify for the
    existing 1-D rotation tests. This is spatial indexing, not time.
    """
    if not 24 <= bins <= 128:
        raise ValueError("Bin count must be in [24, 128].")
    if min_per_bin < 1:
        raise ValueError("min_per_bin must be positive.")
    z = np.asarray(cloud["z"], dtype=float)
    if len(z) < max(24, bins * min_per_bin):
        raise ValueError(f"Need at least {max(24, bins * min_per_bin)} sampled points for {bins} spatial bins; got {len(z)}. No extrapolation is permitted.")
    out: dict[str, Any] = {"series": {}, "axes": {}, "bins": bins, "min_per_bin": min_per_bin}
    for key in ("x", "y"):
        v = np.asarray(cloud[key], float)
        low, high = float(v.min()), float(v.max())
        if not math.isfinite(high - low) or high <= low:
            out["axes"][key] = {"valid": False, "reason": "constant coordinate"}
            continue
        idx = np.minimum(bins - 1, np.floor((v - low) * bins / (high - low)).astype(int))
        n = np.bincount(idx, minlength=bins)
        filled = n >= min_per_bin
        desc = {"valid": bool(filled.all()), "min": low, "max": high,
                "count": n.tolist(), "underpopulated_bins": int((~filled).sum()),
                "bin_width_native_units": (high - low) / bins}
        out["axes"][key] = desc
        if not filled.all():
            continue
        zs = np.bincount(idx, weights=z, minlength=bins)
        zs2 = np.bincount(idx, weights=z * z, minlength=bins)
        mean = zs / n
        rough = np.sqrt(np.maximum(0.0, zs2 / n - mean ** 2))
        out["series"][f"{key.upper()} mean Z"] = mean
        out["series"][f"{key.upper()} Z spread"] = rough
        out["series"][f"{key.upper()} point count"] = n.astype(float)
        inten = cloud.get("intensity")
        if inten is not None and np.isfinite(inten).all():
            out["series"][f"{key.upper()} mean intensity"] = np.bincount(
                idx, weights=inten, minlength=bins) / n
    return out


def demo_cloud(n: int = 24_000, seed: int = 31) -> dict[str, Any]:
    """Synthetic, labeled-only point cloud for testing the ingestion path."""
    rng = np.random.default_rng(seed)
    x, y = rng.uniform(0, 100, n), rng.uniform(0, 100, n)
    z = 5 + 0.02 * x + 0.005 * y + 1.1 * np.sin(x / 8) + rng.normal(0, 0.13, n)
    return dict(x=x, y=y, z=z, intensity=50 + 20 * np.sin(y / 15) + rng.normal(0, 1, n),
                classification=np.ones(n), total_points=n, sampled_points=n,
                removed_invalid_xyz=0, crs=None, format="SYNTHETIC DEMO", sample_seed=seed,
                sample_method="synthetic RNG")
