# livoxscanproc

`livoxscanproc` is a lightweight, modular wrapper for preprocessing Livox Avia CSV point clouds into clean, spatially coherent, and analysis-ready 3D datasets. It orchestrates a small library of focused processing modules using a single, human-editable TOML configuration file.

The design philosophy emphasizes clarity, reproducibility, and minimal dependencies over abstraction or automation. The tool does exactly what is specified in the configuration file, in a fixed and documented order, and nothing more.

## Scope and current capabilities (v0.1)

`livoxscanproc` currently supports per-scan preprocessing stages only. Dataset-level registration and fusion are explicitly planned but not yet implemented.

Implemented stages:

* Import of raw Livox CSV point clouds with type coercion and validation

* Import-time prefiltering (drop zero returns; range limits)

* Geometric filtering:

  * Statistical Outlier Removal (SOR)

  * Radius Outlier Removal (ROR)

* Station pose application using `stations.csv`

* Optional north-orientation correction (magnetic → true → grid)

* Export of canonical CSV (always available)

* Optional export of LAS if `laspy` is installed

* Writing of intermediate outputs for manual resume

* Parallel per-scan processing (naive multiprocessing)

Explicit placeholders (fail fast if enabled):

* DBSCAN filtering

* Intensity / reflectance calibration

* Fine registration (ICP)

* Merging / fusion

## Processing order (fixed)

The pipeline order is fixed internally and does **not** depend on the order of blocks in the TOML file:

1. Import and prefilter

2. Geometric filtering (if enabled, always in this order):

   1. Statistical Outlier Removal

   2. Radius Outlier Removal

   3. DBSCAN (placeholder)

3. Station pose application

4. Orientation correction

5. Intensity calibration (placeholder)

6. Registration (placeholder)

7. Merging / fusion (placeholder)

8. Export and manifest writing

This order is intentional and documented to support reproducibility and ease of explanation.

## Usage

Run the tool with exactly one argument: the path to the TOML configuration file.

```
python livoxscanproc.py livoxscanproc_config.toml
```

There are no other command-line flags. All behavior is controlled via the TOML file.

## Configuration

The default and recommended configuration filename is:

```
livoxscanproc_config.toml
```

The configuration file is intended to be user-facing and self-documenting, with inline comments explaining each option. Each processing block has two key controls:

* `enabled = true|false` — whether the stage runs

* `write_output = true|false` — whether to write an intermediate output after that stage

Intermediate outputs are written as **canonical CSV** only, to avoid additional dependencies and to allow easy re-import.

## Resume workflow (Pattern 1)

`livoxscanproc` does not implement automatic resume logic. Instead, it uses an explicit, manual resume pattern that prioritizes transparency.

If you enable `write_output = true` for a stage, the tool writes per-scan intermediate CSV files to:

```
<export.out_dir>/intermediate/<stage_name>/
```

To resume processing from that point:

1. Edit `livoxscanproc_config.toml`

2. Set `input.dir` to the appropriate intermediate directory

3. Update `input.file_suffix` if needed (e.g., `.csv`)

4. Disable upstream stages

5. Enable downstream stages you want to run

This approach is deliberate: it avoids hidden state, avoids metadata coupling, and makes experimentation explicit and reproducible.

## stations.csv

For pose application, `stations.csv` must contain one row per scan and must match scan filenames exactly.

Required columns:

* `filename`

* `x`, `y`, `z` (scanner position)

* `roll_deg`, `pitch_deg`, `yaw_deg` (scanner orientation)

The TOML key `pose.stations_csv_path` must point explicitly to this file when pose is enabled.

## Output structure

All outputs are written under `export.out_dir`.

```
out/
├── intermediate/
│   ├── statistical_outlier_removal/
│   ├── radius_outlier_removal/
│   ├── pose/
│   └── ...
└── final/
    ├── <scan_name>.processed.csv
    ├── <scan_name>.processed.las   (optional)
    ├── manifest.toml
    └── config.resolved.toml
```

* Intermediate outputs are written only when `write_output = true`

* Final outputs are always written for enabled formats

* LAS files are written only if `laspy` is installed

## Parallel processing

Per-scan preprocessing runs in parallel using a simple multiprocessing strategy:

* The tool uses `max(cpu_count − 1, 1)` worker processes

* Parallelism is scan-level only

* Registration and fusion (when implemented) will run after per-scan processing completes

This strategy is intentionally simple and assumes the system has sufficient RAM for the dataset size.

## Dependencies

Required:

* Python 3.11+

* numpy

* pandas

* open3d

Optional:

* laspy (only required if exporting LAS)

No YAML, JSON schema, or other configuration dependencies are used. TOML parsing relies on the Python standard library (`tomllib`).

## Project structure

Recommended layout:

```
project_name/
├── raw/
│   ├── scan01.csv
│   ├── scan02.csv
│   └── stations.csv
├── livoxscanproc_config.toml
├── livoxscanproc.py
├── lib/
│   ├── cloud_datatypes.py
│   ├── livox_import.py
│   ├── geom_filters.py
│   ├── transforms.py
│   └── export_cloud.py
└── out/
```

Keeping raw data, configuration, stations, and outputs together supports reproducibility and simplifies resume workflows.

## Status

This is an initial, working preprocessing wrapper. The current focus is validating correctness, performance, and usability on single-station and multi-station datasets. DBSCAN filtering, intensity calibration, registration, and fusion will be added incrementally once the preprocessing workflow is stable.
