# Gothenburg example data

**Source citation.** Eldesoky, A. H., Gil, J., Kindvall, O., Stavroulaki, I., Jonasson, L., Bennet, D., Yang, W., Martínez, A., Lichter, R., Petrou, F., & Berghauser Pont, M. (2025). *A bird species occurrence dataset from passive audio recordings across dense urban areas in Gothenburg, Sweden* (v2.0.0) [Data set]. Zenodo. [Source dataset and download](https://doi.org/10.5281/zenodo.15490818)

The source dataset and the adapted example tables are available under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/). Credit the source authors, give the dataset and licence links, and indicate changes when redistributing these tables. [Companion data paper](https://doi.org/10.1038/s41597-025-05481-z)

| File | Preparation and use |
| --- | --- |
| `acoustic_hour_subset.csv` | Eight sites selected in site-name order. Retain occurrence records with `occurrenceProbability >= 0.75`, then count distinct scientific names per site, local date and clock hour. The resulting 3,136 positive-export hours are the full application example. |
| `acoustic_hour_demo_train.csv` | The full hourly example with 32 observed rows held out, leaving 3,104 rows. |
| `acoustic_hour_demo_targets.csv` | Site–date–hour keys of the 32 held-out rows, four dates per site and one hour per date. |
| `acoustic_hour_demo_truth.csv` | The same 32 keys with their observed counts for the paired scoring example. |

The full source archive is `dwca-gothenburg-v2.0.0.zip` at the Zenodo record. Its published MD5 is `b6bdd0b8f7ee95d976e3f4e4cabfac31`. The hourly tables inherit the source's spring observation period and their counts follow the archive's taxonomic labels.
