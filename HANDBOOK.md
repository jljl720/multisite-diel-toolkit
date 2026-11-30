# Multisite Diel Analysis Toolkit handbook

## 1. Choose an analysis

- **Fit and predict targets** fits the joint model to the supplied analysis rows and exports reference curves. Supply a target table to request conditional predictions and a separate held-out observation table to evaluate those predictions.
- **Paper Gothenburg: two application pathways** runs the fixed Gothenburg evaluation using the included 3,136-row hourly table. The application creates the training and test partitions.
- **Validate application pathways (own CSV)** evaluates the same two pathways on a compatible monitoring table. Start with at least two sites and three recorded dates per site. The number of scored tasks depends on local calibration and clock-hour coverage. Target and truth fields are disabled in both pathway modes.

## 2. Prepare the CSV files

| Field | Analysis | Targets | Held-out truth |
| --- | --- | --- | --- |
| `site_id_std` | Stable site identifier | Same identifier as in the analysis data | Same as targets |
| `date` | Local calendar date in `YYYY-MM-DD` format | Target date | Same as targets |
| `hour` | Integer from 0 to 23 | Target hour | Same as targets |
| `candidate_label_richness` | Positive integer count of exported candidate labels | Omit | Observed positive integer count |

Use one row per site, local date and hour. Harmonise the label definition, local clock and export rule across inputs. Optional metadata fields include `site_name_raw`, `longitude`, `latitude`, and `effort_verified`. Use consistent site coordinates if supplied. Export CSV UTF-8 from spreadsheet software.

To score a custom set of targets, set aside observed rows with the desired time-window or sampling pattern. Remove these rows from the analysis file, put their keys in the target file and put exactly the same keys and observed responses in the truth file. For a prediction-only run, leave the truth field blank. For reference curves only, leave both fields blank.

## 3. Run a paired example

1. Launch the application as described in the [README](README.md). Choose **Fit and predict targets** in **Analysis mode**.
2. Select `data/public/gothenburg/acoustic_hour_demo_train.csv` as the analysis file, `acoustic_hour_demo_targets.csv` as the target file and `acoustic_hour_demo_truth.csv` as the held-out truth file. All three files are in the same folder.
3. Choose a fresh **Output folder**. Set **Bootstrap replicates** to `0` for the first run. Positive values request a calendar-block bootstrap interval for the overall curve.
4. Select **Check Input** and inspect the row count, required fields and site coverage. Then select **Run Analysis**. The example uses 3,104 training rows and 32 held-out observations.
5. Open `curves.png` to view the conditional curves and `target_validation.csv` to compare paired prediction errors.

To run the example from a source checkout, use the virtual environment created in the [README](README.md).

```powershell
.\.venv\Scripts\python.exe pipelines/paper_network/code/toolkit.py data/public/gothenburg/acoustic_hour_demo_train.csv --targets data/public/gothenburg/acoustic_hour_demo_targets.csv --target-truth data/public/gothenburg/acoustic_hour_demo_truth.csv --output runs/demo --bootstrap 0 --validation none
```

## 4. Evaluate the two application pathways

For the Gothenburg worked example, select **Paper Gothenburg: two application pathways** and use `data/public/gothenburg/acoustic_hour_subset.csv`. Retain the file as supplied for the example's checksum check. For other data, select **Validate application pathways (own CSV)**.

1. **Existing-network thinning**. The toolkit holds out each site's third recorded date in each group of five. Training-row removal levels are 0%, 50%, 90% and 95%, with three fixed replicates and a common test set. Within a replicate the thinner training sets are nested.
2. **New-site calibration**. The toolkit selects up to seven reference sites in site identifier order and fits their data together with local calibration rows from each target site. Calibration budgets are 1, 3, 7, 14 and all available training dates. The first condition uses all available local calibration hours. The second excludes 04:00–07:59 from local calibration. For user data, the toolkit records a task as unavailable when the requested number of local training dates exceeds the available dates. The protocol keeps target-site test responses for scoring and permits contemporaneous records from the reference sites.

The summary averages RMSE, MAE and bias across paired site tasks for each condition. Compare the joint model with periodic linear interpolation, the site mean and the site median. Use the coverage table to see the number of scored tasks at each condition and the split audit to see the calibration rows and their clock-hour support.

```powershell
.\.venv\Scripts\python.exe pipelines/paper_network/code/gothenburg_validation.py data/public/gothenburg/acoustic_hour_subset.csv --protocol gothenburg --output runs/gothenburg
.\.venv\Scripts\python.exe pipelines/paper_network/code/gothenburg_validation.py path/to/observed.csv --protocol own --output runs/own
```

## 5. Use your own monitoring records

Prepare the site-hour CSV as described in Section 2 and select it in **Analysis file (CSV)**. Choose **Fit and predict targets** for reference curves or predictions at specified site-hours. Choose **Validate application pathways (own CSV)** to apply the validation protocol in Section 4.

### Shanghai study input

See the study’s data and code availability statement for access to the Shanghai reproducibility package. In **Analysis file (CSV)**, select `data/shanghai/community_hour.csv` from that package. To reproduce the reported Shanghai results, use the analysis scripts and settings supplied with the package.

## 6. Read the outputs

| File | Content |
| --- | --- |
| `quality.json` | Input checks and site coverage |
| `overall_conditional_curve.csv` | Overall predicted response on 96 quarter-hour grid points |
| `conditional_curves.csv` and `curves.png` | Site reference curve values and a plot with site and overall curves |
| `reference_bootstrap.csv` and `bootstrap_status.json` | Overall curve interval when requested and bootstrap fit counts |
| `completion.csv` | Requested target keys, conditional predictions and support status |
| `target_validation.csv` and `target_validation_predictions.csv` | Paired method-level scores and per-target predictions with observed responses |
| `results/acoustic_summary.csv` and `results/coverage.csv` | Pathway scores and paired-task coverage by condition |
| `results/acoustic_metrics.csv` and `results/acoustic_predictions.csv.gz` | Pathway scores and predictions by task |
| `audit/protocol.json`, `audit/acoustic_splits.csv.gz`, `audit/acoustic_fits.csv` and `data/row_keys.csv` | Run configuration, split record IDs, fit status and matching site-hour keys |

The pathway files are under `paper_gothenburg/` or `application_pathways/` within the chosen output folder. In the fitting mode, the overall reference is equally weighted by site, with equal season weights within site over seasons represented in the dataset. Interpret the scale as expected candidate-label count among positive-export hours. Read RMSE and MAE in labels per site-hour. Negative bias indicates underprediction.

Use the support status and validation error together. Select a simple baseline if it meets the planned accuracy and the joint model offers little improvement. Select the joint model when the reference and local records support the target and matching validation shows a meaningful advantage. Defer prediction where input comparability, coverage or accuracy warrants further observations.

## 7. Resolve input problems

If the input check stops, review the file format, duplicate keys, date format, hours and positive counts. For an existing observation selected as a target, use its measured response. For a target with insufficient local support, check the station dates, season and clock-hour coverage before expanding the prediction set. For repeat runs, use separate output folders so results remain easy to identify.

## Data citation and licensing

The [Gothenburg documentation](data/public/gothenburg/SOURCE_AND_LICENSE.md) gives the data citation, preparation and licence. See [LICENSE_STATUS.md](LICENSE_STATUS.md) for source and runtime terms.
