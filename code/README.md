# Reproducing the JPCL results

The [index](INDEX.md) links each figure and table to its inputs and implementation. The reference PDFs are the archived publication exports. Rebuilding writes separate files under `figures/`. The plotters do not read the reference PDFs.

## Run from a clean checkout

Use Python 3.12 and install the Arial regular, bold, italic and bold italic fonts. The numerical checks can run without Arial. From the repository root, run

```sh
python -m unittest discover -s tests
python scripts/reproduce.py --inputs task/data --output outputs/1666
python scripts/reproduce_1200.py --inputs task/data/1200 --output outputs/1200
cd code
python -X utf8 verify.py
python -m pip install -r requirements.txt
python -X utf8 check_tables.py
python -X utf8 rebuild.py
```

The requirements record the versions used for the figure build. The build expands compressed CSV files beside their sources and overwrites generated copies on subsequent runs. The input files, reference exports and SI tables remain unchanged. Allow several minutes for the 600 dpi raster and vector exports. Different font files and graphics libraries can change line breaks, margins and raster dimensions. The checksums cover the distributed files. Fresh figure exports may have different metadata and pixels.

## Where the calculations start

- The two standard-library analyses start with atom-identified events. They distinguish tied times, right censoring and the median local loss of eight neighboring units. The five-temperature branch calculation uses 8,640 site records, three seeds per material and 192 sites per seed. It shares the exact operation definitions in [reproduce.py](../scripts/reproduce.py).
- Figures 3, 4, S1–S3, S11–S13, S15–S20 and S22 use numerical inputs. S12 uses the fixed interaction display ledger. S13 uses the MD plotting function directly. S7 uses the original row order and up to 50,000 evenly spaced points per material and quantity. Its annotations use full-population RMSE and reference sample standard deviation recorded before sampling.
- Figures 1, 2, S4–S6, S8–S10, S14 and S21 use fixed molecular or structural renderings. The code places panels, draws labels and exports the figures. Figure 2 uses the original source bitmap and crop configuration. S21 includes the corresponding EXTXYZ structures. The TOC is a schematic.
- [ORCA panel records](runtime/init_decomp/panels.json) identify the 19 selected geometries for S4–S6. Each input deck contains the coordinates echoed in its calculation output. Each selected XYZ matches the SHA-256 in the original figure manifest. The records preserve the corrected short-arc structure and the recovered N–H geometry. No geometry generator chooses a fallback. The public build verifies XYZ hashes and uses the corresponding annotated panels.
- Tables S1–S4, S6 and S13 preserve the SI records. The remaining tables are checked against event operations, counts, rate data or summary tables as specified in the index. In particular, checks on S7, S9 and S10 start from tabulated estimates. The apparent first-exit slopes describe the simulated high-temperature window. Local support timing does not measure bulk collapse.

## Table S12

All 27 refitted slopes agree with the source CSV at its recorded precision. Direct rounding to one decimal differs from four SI entries. The check prints these differences and rejects any change to this list. The SI transcription and input rates are preserved.

| Material | Channel | Window (K) | Refit (kJ/mol) | Direct rounding | SI |
|---|---|---|---:|---:|---:|
| PAP-2 | C–H | 1818–2500 | 92.045622 | 92.0 | 92.1 |
| PAP-2 | C–N | 1818–2500 | 144.349458 | 144.3 | 144.4 |
| PAP-H2 | N–H | 1666–2222 | 85.347516 | 85.3 | 85.4 |
| PAP-H2 | C–H | 1818–2500 | 108.745427 | 108.7 | 108.8 |

## Upstream source

[ReacNet processing](scripts/run_reacnet.py) and [heating analysis](scripts/analyze_heating.py) generate upstream observations. The [onset ledger](scripts/events/build_e2_onset_ledger.py) and [geometry ledger](scripts/events/build_geometry_ledger.py) produce the three source tables selected by [prepare_inputs.py](../scripts/prepare_inputs.py). The [movie code](scripts/products/render_reaction_animations.py) uses atom-resolved sidecars. These upstream paths require external trajectories, structure manifests, simulation software and corresponding model files. The release does not include the trajectory archive, model weights, electronic wavefunctions or full movie frames. Software references are in [Table S6](tables/S6.md). The commands above use the fixed analysis inputs and do not submit calculations.
