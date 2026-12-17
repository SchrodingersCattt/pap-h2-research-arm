# PAP-H2 source distribution

Snapshot of project revision e9819c75206b442197216e9341030506168c0c75. This directory preserves the original project-relative paths. All tracked Python, shell, PowerShell and batch sources are included, alongside the Makefile, configuration files, training inputs and quantum chemistry decks. Host, account, SSH port, storage and queue settings have been replaced with examples. Supply your own compute environment before using submission scripts.

## Reproduce the event-table results

Run from the repository root with Python 3.12 and its standard library.

```sh
python scripts/reproduce.py --inputs task/data --output outputs/1666
python scripts/reproduce_1200.py --inputs task/data/1200 --output outputs/1200
python -m unittest discover -s tests
```

See the [1666 K](../task/INPUTS.md) and [1200 K](../task/1200-INPUTS.md) data dictionaries. The event tables support the analyses described there. Local support loss measures the neighboring units only.

## Work from upstream inputs

Use this directory as the working directory for the following sources. Inspect each entry point with --help. Provide explicit input manifests, structures, trajectories, model weights and external programs as required. Those resources are outside this source release. The broader development history includes exploratory analyses beyond the reported results.

| Stage | Sources |
| --- | --- |
| Training and simulation | [Fine-tuning](dpgen_workspace), [configuration](configs), scripts/run_* and scripts/render_* |
| Trajectory processing | [ReacNet](scripts/run_reacnet.py), [heating analysis](scripts/analyze_heating.py), [validation](scripts/validate_heating.py) |
| Reaction lineage | [traj2report](scripts/traj2report.py) reads cached frame DAGs. [Method trials](data/traj2report) preserve exploratory code. |
| Quantum chemistry | [Initial decomposition](runtime/init_decomp), [CP2K inputs](data/heating) |
| Figures | [Figure-specific scripts](RAW_DATA_JPCL) for Figures 1–4, S1–S22, TOC and movies. [Plotting](scripts/plot_heating.py) reads prepared CSV files. |
| Shared implementation | [Libraries](scripts/_lib), [products](scripts/products), [tests](tests), scripts/requirements-*.txt |
| Document production | [Manuscript tools](manuscripts), [QA](scripts/qa) and Makefile |
| Legacy workflows | [Historical scripts](workflow) are for inspection only. Do not run archived jobs. |

External dependencies are maintained separately. Source revisions used by the project include [MolCrysKit](https://github.com/SchrodingersCattt/MolCrysKit) 7304bee2a3441ec0bdcd89b32896a46b248f7bd9, [MatterVis](https://github.com/SchrodingersCattt/MatterVis) 81613eac93e356d4fd9f2d85f1cbab5e1eb4f683 and docforge 89ea069dab48b18407fb0e1ee5c2eddc99bb6b42. Access to external repositories may vary.

Run `sha256sum -c SHA256SUMS` here to verify the distributed files.
