# LiDAR intake — exploratory spatial integration

This adds **LiDAR → spatial profile → Closed Loop rotation / matched fakes → Live globe** without changing the main engine. Source files are read by `closedloop/lidar.py`, and UI lives in `pages/8_LiDAR.py`.

## Input and truth boundaries

- `.las` / `.laz`: LAS 1.x via `laspy` (LAZ via `lazrs`). CSV/TXT/XYZ must have numeric `X,Y,Z` and may include `Intensity`, `Classification`. Coordinates are kept in native file units. A source CRS is displayed when present; no reprojection is done.
- Scan contents are reduced to X-axis and Y-axis equal-width bins. For bins with sufficient observations, the profiles include mean Z, Z within-bin standard deviation, number of points, and mean intensity when available. Both axes are evaluated separately: **viewpoint influences measured statistics**.
- A profile is blocked if any spatial bin is empty or has too few samples. The system **does not silently interpolate missing measurements** to make the existing time-series engine accept the cloud.
- A fixed-seed, file-order-stratified subsample bounds processing. This is a tractability aid, not a statistically representative survey-sampling guarantee; acquisition-order artifacts and spatial density bias must be assessed separately.
- The current `R.rotate()` and `G.band_check()` null generators are based on 1D autoregressive processes; **they are not calibrated as spatial point-process nulls**. Recorded passes are exploratory **not terrain, datum, temporal, spatial-change, lidar accuracy, physical dimension, or independent detection certification**.
- The interface's audio-style EQ frequencies describe relative spectral coordinates for the existing engine, **not Hz of actual LiDAR sensor pulses**. The 1D bin order is *spatial*, not an observed time series or a 4D/6D physical realm.

## Privacy and provenance

- Streamlit's uploader processes bytes on the **hosted app server** when deployed there, not exclusively on the user's device. For sensitive surveys, run a **local/private** deployment. No `.las`, `.laz`, or raw XYZ is committed to GitHub by this feature.
- Default run results remain in Streamlit session state. Export requires a user click. "Add run to Live globe" is opt-in and session-only. The log stores sampled summary statistics and comparisons, not raw point coordinates. Site-derived statistical profiles may themselves be sensitive; don't export them without authorization.
- File content SHA-256 is used only to invalidate a stale session result when users switch uploads; it is not sent to the log automatically.
- Large `autzen.las` (~362 MB in a separate QA/QC addendum) is **not bundled**. Hosted upload limits can prevent uploading that scan; use LAZ/tiles or a suitable local environment, and verify memory/resource limits. A publicly documented 6-row LAS-to-CSV excerpt is enough to check import fields, **not** to compute statistically interpretable 24+ bin profiles.

## Basic verification

`python -m unittest tests.test_lidar -v`

This exercises the six-row CSV intake, seeded stratified sampling, sparse-bin rejection, synthetic spatial patterns, and rotation handoff. It adds a generated LAS parsing test when `laspy` is installed. No external network source is fetched by the LiDAR parser.

## Separate survey validation still needed

Coordinate-frame selection and units; classification and ground/non-ground separation; vertical datum; local scan geometry; control points; scan-to-scan registration; acquisition-time, repeat-epoch analysis; hold-out spatial blocks; professional survey accuracy tests. These are not implied by a plotted globe or a "survivor" badge.
