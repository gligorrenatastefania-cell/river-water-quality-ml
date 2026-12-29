# River nitrate: can cheap measurements tell which samples need a lab test?

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25745454.svg)](https://doi.org/10.5281/zenodo.25745454)

Nitrate in rivers comes mostly from farm fertiliser and sewage, and measuring it needs a laboratory analysis.
Temperature, pH and dissolved oxygen, on the other hand, can be read on the spot with a cheap field probe.
This project asks whether those cheap readings, together with where and when a sample was taken, how the land
around and upstream of the river is used, and how much it rained just before, can pick out
the river samples that are likely to be **high in nitrate**, so that fewer samples need to go to the lab.

It uses **537,969 real samples from 23,928 monitoring stations** (1990-2023) in the Global River Water Quality
Archive, and tests every model on stations, regions or years it has never seen.

This is the follow-up to [water_quality-ml](https://github.com/gligorrenatastefania-cell/water_quality-ml),
where nine measurements on the Kaggle "water potability" dataset reached a ceiling of ROC-AUC 0.67. The aim here
was to see what happens with real monitoring data and a question that can actually be checked.

## Main findings

| Test | Field probe only | Probe + season + location | + land cover nearby | **+ upstream land + rain** | Nearest stations, no measurements |
|---|---|---|---|---|---|
| A. New stations | 0.66 | 0.88 | 0.89 | **0.92** | 0.85 |
| B. New regions (~200 km away) | 0.61 | 0.78 | 0.83 | **0.88** | 0.78 |

*ROC-AUC, mean of 5 folds: 0.5 is a coin flip, 1 is perfect.*

| Share of samples sent to the lab to catch ~90% of high ones | Probe + season + location | + land cover nearby | **+ upstream land + rain** |
|---|---|---|---|
| A. New stations | 42% | 39% | **29%** |
| B. New regions | 75% | 51% | **38%** |

*The cut-off is fixed on training data before the test; the full model caught 90% of high samples on average in
both tests.*

1. **The probe alone is a weak signal, even on real data.** Its score on new stations (0.66) is almost exactly
   what the Kaggle model reached. The one clear pattern is seasonal: high-nitrate samples come from colder,
   better-oxygenated water, because river nitrate peaks in winter.
2. **Location does most of the work.** High nitrate is concentrated in farming regions (the US Corn Belt,
   north-west Europe, parts of India). Knowing only the coordinates gives 0.85; adding the probe and the month
   raises it to 0.88.
3. **Land use is what lets the model travel.** Coordinates only help near places the model was trained on. The
   share of cropland, towns and forest within 3 and 15 km of the station (from the ESA WorldCover map) says
   *why* a place has high nitrate, so it also works in regions with no training stations: there the score
   rises from 0.78 to 0.83, now clearly ahead of the "nearest stations" baseline, and the lab load needed to
   catch 90% of high samples falls from 75% to 51%.
4. **Following the river upstream and adding recent rain helps again.** The share of farmland, towns and forest
   over the whole area that drains to the station (traced on a 1 km river network), the size of that area, and
   the rain of the previous 1-30 days raise the score to 0.92 at new stations and 0.88 in new regions.
5. **Useful as a lab screen.** At a new station, the full model sends fewer than a third of the samples (29%) to
   the lab and still catches 90% of the high-nitrate ones; in an unmonitored region it needs 38%.
6. **A station's own history is the best predictor, but it goes stale.** For 1,481 stations monitored before
   2013, a model using their past nitrate scored 0.92 on 2013-2023. With a cut-off set on 2011-2012 it caught
   84-91% of high samples up to 2020 while sending about 13-14% to the lab, but only 48% in 2021-2023.
7. **Tried and dropped: the nitrate of nearby stations as an extra input.** It raised ROC-AUC by about 0.01
   but lowered PR-AUC, so it is not in the final model.

![ROC-AUC by test and feature set](results/accuracy.png)

![Lab tests needed to catch 90% of high-nitrate samples](results/screening.png)

![Share of high-nitrate samples per station](results/station_map.png)

## Comparisons for the write-up

`src/rwq/comparisons.py` (`make compare`, ~15 min) scores the full model in three more ways. Results are in
[results/comparisons.json](results/comparisons.json).

**A random split flatters the model.** The same full model scores ROC-AUC 0.96 when samples are split at random
(so the same stations sit in training and test), 0.92 on new stations and 0.88 in new regions. The lab share needed
to catch 90% of high samples goes from 15% to 28% to 37%. Most published nitrate models report random or station
splits, so their numbers are not comparable with the region test here.

| Model, same features and folds | New stations | New regions |
|---|---|---|
| Gradient-boosted trees (this project) | **0.92** | **0.88** |
| Random forest (as in the US-wide model of Shen et al. 2020) | 0.91 | 0.85 |
| Logistic regression | 0.80 | 0.78 |

**What the model relies on in unseen regions.** Shuffling one block of inputs at a time on the test folds shows how
much ROC-AUC each block carries:

![Importance by block](results/importance.png)

The land upstream of the station matters most, then the land around it. The cheap field probe and the recent rain add
a little each.

**Where it works.** From the region-grouped out-of-fold predictions:

| Region | Stations | Share high | ROC-AUC | Lab share for 90% |
|---|---|---|---|---|
| USA and Canada | 11,638 | 5.3% | 0.91 | 30% |
| Europe | 9,723 | 9.1% | 0.85 | 44% |
| Latin America | 2,121 | 1.4% | 0.79 | 53% |
| South Asia | 439 | 6.8% | 0.76 | 78% |

It works best where there is most training data. In South Asia, with few stations and very different farming, the
screen saves little.

## What "high nitrate" means here

Above **25 mg/L nitrate**, the "watch" level of the EU Nitrates Directive (the drinking-water limit is 50 mg/L).
GRQA reports nitrate as nitrogen, so the line is 25 x 14.007 / 62.004 = **5.65 mg/L nitrate-N**. 6.4% of the
samples are above it. Only 0.8% are above the drinking-water limit, too few to model reliably.

## How the models are tested

Samples from the same station look very alike, so a random train/test split would mostly test whether the model
recognises stations it has already seen. Every test here keeps whole groups apart:

- **A. New stations**: 5-fold cross-validation where every sample from a station (~1 km grid cell) sits in the
  same fold.
- **B. New regions**: the same, with whole 2 x 2 degree blocks (~200 km) held out together.
- **C. Future years**: stations with at least 5 samples before 2013. Train on samples before 2013, test on 2013
  onwards. Each sample's "station history" uses only earlier years, never its own year or later ones.

Model: gradient-boosted trees (`HistGradientBoostingClassifier`), which handle missing oxygen-saturation values
directly. Two settings are compared, the library default and a slower, more regularised one (bigger leaves);
inside every training set, 20% of the training stations (or regions) are held out to choose the setting with the
better PR-AUC. The regularised one won in every fold for the models with land cover. The screening cut-off (catch at least 90% of high samples) is always chosen on training data: on
held-out training stations for A and B, and on the latest training years (2011-2012) for C, because nitrate
levels drift over time.

## Data and cleaning

Source: **GRQA v1.4** (Virro et al., *Earth System Science Data* 13, 5483-5507, 2021;
[Zenodo record 15335450](https://zenodo.org/records/15335450), CC BY 4.0). GRQA merges five national and
international databases: the US Water Quality Portal, the EEA Waterbase, UNEP GEMStat, GLORICH and Canada's CESI.

`src/rwq/build_dataset.py` does the following:

1. Takes the median per site and day for nitrate, temperature, pH, dissolved oxygen and oxygen saturation.
2. Keeps nitrate samples with temperature, pH and oxygen measured at the same site on the same day
   (oxygen saturation may be missing).
3. Removes the same sample reported by two source databases (same place within ~100 m, same date).
4. Drops physically impossible values (for example water temperature above 40 °C or pH outside 3-11).

The result is `data/processed/samples.parquet` (5.7 MB), committed so the analysis runs without the
1.2 GB download.

**Land cover**: ESA WorldCover 2021 (Zanaga et al. 2022, [esa-worldcover.org](https://esa-worldcover.org),
CC BY 4.0), read from its public AWS bucket at 1/32 of full resolution (~300 m pixels) to keep the download
to about 200 MB. `src/rwq/landcover.py` computes, for each station, the share of tree cover, grassland,
cropland, built-up land, open water and wetland within 3 km and 15 km. The result is committed as
`data/processed/landcover.parquet` (1.8 MB).

**Upstream land**: the river network comes from MERIT Hydro IHU at 30 arc-seconds (~1 km;
Eilander et al. 2021, [Zenodo 7936280](https://zenodo.org/records/7936280), ODC-BY). `src/rwq/upstream.py`
gives every 1 km cell the WorldCover class at its centre and accumulates the area of each class down the
network, so each station gets the share of cropland, built-up land, tree cover and grassland over its whole
upstream area, plus the size of that area. The global grid is processed in five continental windows to fit in
memory. Committed as `data/processed/upstream.parquet`.

*Check against reported catchments.* GRQA gives a catchment area for 10,781 of the stations. The computed
upstream area is within a factor of 2 of it for 57% of them (72% for catchments under 100 km²). A first version
with the 10 km network managed 37% (24% for small catchments), because a station on a small stream inherited the
catchment of the big river in its cell. Moving to 1 km raised ROC-AUC by about 0.01 at new stations and 0.015
in new regions.

**Rain**: PERSIANN-CDR daily precipitation (0.25°, 60°S-60°N, NOAA Climate Data Record, public AWS bucket
`noaa-cdr-precip-persiann-pds`). `src/rwq/rain.py` keeps only the station pixels and computes the rain of the
1, 3, 7 and 30 days before each sample day (the sample day itself is left out, since the sampling time is unknown),
the station's normal 30-day rain, and how wet the last 30 days were compared with normal. Committed as
`data/processed/rain.parquet`.

## Limitations

- **The sample mix is not a random sample of the world's rivers.** It is mostly the US and Europe, with some of
  India, Mexico and Brazil, and the mix changes over time (for example, Waterbase data dominate after 2020).
  The share of high samples by year ([yearly_share.png](results/yearly_share.png)) mixes real trends with this
  change in coverage.
- **Same-day matching only.** A probe reading taken a day apart from the nitrate sample is not used.
- **Land cover is from one year (2021)**, while the samples span 1990-2023 and farming changed in that time.
- **Stations are placed on the 1 km river grid by their coordinates alone.** About 4 in 10 computed catchments
  still differ from the reported one by more than a factor of 2, mostly where a station sits just beside a larger
  river on the grid. Snapping with the reported catchment area, where it exists, would fix part of this.
- **Rain grid is coarse (~25 km) and stops at 60° latitude**, so stations in Scandinavia, Alaska and northern
  Canada have no rain values.
- The drop in screening performance in 2021-2023 has not been fully explained. It coincides with the change in
  data sources, so part of it may be a reporting change rather than a change in the rivers.
- This is a research and portfolio project, not a tool for real monitoring decisions.

## How to run

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
make all         # evaluate (~35 min on 4 cores), figures, tests
```

`make data` rebuilds all processed tables from scratch (about 14 GB of downloads: GRQA, WorldCover tiles,
the MERIT river network and 12,400 daily rain files, of which only the station pixels are kept; ~30 minutes).
`notebooks/walkthrough.ipynb` explains the data and results step by step and re-runs one experiment in about a
minute. All randomness is fixed (`RANDOM_STATE = 42`). Tested with Python 3.13.

```
src/rwq/config.py          every constant that shapes the results (threshold, grid sizes, split year)
src/rwq/download.py        fetch GRQA from Zenodo
src/rwq/build_dataset.py   raw files -> one clean table
src/rwq/landcover.py       land cover around each station (ESA WorldCover)
src/rwq/upstream.py        land cover of the whole upstream area (MERIT Hydro IHU 1 km + WorldCover)
src/rwq/rain.py            rain before each sample (PERSIANN-CDR)
src/rwq/features.py        label, season, station/region keys, station history
src/rwq/evaluate.py        tests A, B and C -> results/metrics.json
src/rwq/figures.py         the figures above
src/rwq/comparisons.py     random vs grouped splits, other model families, importance, results by region
tests/                     unit tests (run on every push by GitHub Actions)
```

## Glossary

- **ROC-AUC**: the chance that a randomly chosen high-nitrate sample gets a higher risk score than a randomly
  chosen normal one. 0.5 is guessing, 1 is perfect.
- **PR-AUC**: average precision. More informative when the "high" class is rare (6% here); guessing scores 0.06.
- **Grouped cross-validation**: splitting the data so that all samples of a station (or region) are either all in
  training or all in testing.
- **Nitrate-N**: nitrate expressed as the weight of its nitrogen; multiply by 4.43 to get mg/L of nitrate.

## How to cite

Gligor, R. (2026). river-water-quality-ml: screening river samples for high nitrate from field probes, land use and rain. Zenodo. https://doi.org/10.5281/zenodo.25745454

## Licence

Code, figures and text: all rights reserved (see [LICENSE](LICENSE)). The processed data are derived from GRQA
and ESA WorldCover (CC BY 4.0), MERIT Hydro IHU (ODC-BY) and PERSIANN-CDR (NOAA open data), and keep those
terms.
