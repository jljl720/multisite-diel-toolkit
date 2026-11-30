# Multisite Diel Analysis Toolkit

Analyse diel patterns in positive-export bird acoustic records from multiple monitoring sites. The toolkit fits a joint negative-binomial working mean model with a shared daily cycle and site-specific deviations. It exports overall and site-level reference curves, predicts for supplied site–date–hour targets, and compares the joint model with empirical baselines in two application pathways.

## Start on Windows

Install Python 3.12, open PowerShell in this folder, and run:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe toolkit_release/app_gui.py
```

If Python 3.12 is already active, use `python` for the first command. Choose an **Analysis mode**, select an **Analysis file (CSV)** and **Output folder**, then select **Check Input** and **Run Analysis**.

| Mode | Use | Example input |
| --- | --- | --- |
| **Fit and predict targets** | Export conditional curves and, optionally, predict at specified targets. Supply held-out responses to score the predictions. | `data/public/gothenburg/acoustic_hour_demo_train.csv` |
| **Paper Gothenburg: two application pathways** | Run the fixed Gothenburg protocol for thinning an existing network and calibrating a new site. | `data/public/gothenburg/acoustic_hour_subset.csv` |
| **Validate application pathways (own CSV)** | Apply the toolkit's fixed-test protocol to a compatible monitoring table. | Your observed site-hour CSV |

Start with the [English handbook](HANDBOOK.md) for exact file choices, output definitions, and instructions for comparing methods. For an installation check, run `python toolkit_release/app_gui.py --self-test` in the Python environment above. For the source tests, run `python pipelines/paper_network/code/test_toolkit.py`.

## Build the Windows executable

The original single-file build is approximately 334 MiB. GitHub limits individual files in ordinary repositories to 100 MiB. This repository provides the complete source and a pinned Windows x64 build recipe. The resulting application supports conditional curves and target predictions, the Gothenburg example, and both pathways on compatible user data. [GitHub file limits](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github)

Download or clone this repository, open PowerShell in its root, and use 64-bit Python 3.12. The following commands create a build environment and use a new output folder for each run.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: -r requirements-build.txt
$output = Join-Path $env:TEMP ("DielToolkit-" + [guid]::NewGuid())
.\.venv\Scripts\python.exe toolkit_release/build_windows.py --output $output
```

If Python 3.12 x64 is already active, use `python` for the first command. After the bundled self-test passes, open `release\MultisiteDielToolkit` inside the output folder and double-click `MultisiteDielToolkit.exe`. Keep this folder together when moving it. To place the runtime inside a single EXE, append `--onefile` to the last command and use `release\MultisiteDielToolkit.exe`. Keep its adjacent `data` folder for the Gothenburg example. The self-test report is saved beside the `release` folder.

The build uses the public source and Gothenburg example files. Supply Shanghai inputs separately from the journal's anonymised review archive when authorised. Compiler, dependency and packaging metadata can affect executable checksums across builds. For binary redistribution, consult the [dependency licence notes](LICENSE_STATUS.md).

## Input and data access

Use a comma-separated UTF-8 file with `site_id_std`, `date` (local calendar date), `hour` (0–23), and `candidate_label_richness` (positive integer). Each row describes one site-hour with an exported positive detection. Recording-effort records provide the basis for interpreting coverage outside those rows.

- **Public example**. The eight-site Gothenburg hourly subset and the paired teaching files are included under `data/public/gothenburg/`. Their source, preparation and CC BY 4.0 attribution accompany the files. [Gothenburg data documentation](data/public/gothenburg/SOURCE_AND_LICENSE.md)
- **Shanghai peer review**. Use `data/shanghai/community_hour.csv` from the journal's review archive as the analysis file. Use **Fit and predict targets** for reference curves, or **Validate application pathways (own CSV)** for the toolkit protocol. The review archive's own commands provide the paper-specific Shanghai splits, calendar handling and masking experiments.

## Source

`toolkit_release/app_gui.py` runs the desktop interface. `pipelines/paper_network/code/toolkit.py` handles fitting, curves and target prediction. `gothenburg_validation.py` runs the two-pathway evaluation. See the handbook for command-line equivalents and output locations.

Project-authored source is distributed under the [MIT licence](LICENSE.txt). See [licence and distribution details](LICENSE_STATUS.md) for dependencies and datasets.
