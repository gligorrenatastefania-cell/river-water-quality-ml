# River nitrate: can cheap measurements tell which samples need a lab test?

Nitrate in rivers comes mostly from farm fertiliser and sewage, and measuring it needs a laboratory analysis.
Temperature, pH and dissolved oxygen, on the other hand, can be read on the spot with a cheap field probe.
This project asks whether those cheap readings, together with where and when a sample was taken, can pick out
the river samples that are likely to be **high in nitrate**, so that fewer samples need to go to the lab.

It uses **537,969 real samples from 23,928 monitoring stations** (1990-2023) in the Global River Water Quality
Archive, and tests every model on stations, regions or years it has never seen.

This is the follow-up to [water_quality-ml](https://github.com/gligorrenatastefania-cell/water_quality-ml),
where nine measurements on the Kaggle "water potability" dataset reached a ceiling of ROC-AUC 0.67. The aim here
was to see what happens with real monitoring data and a question that can actually be checked.

## Main findings

| Test | Field probe only | Probe + season + location | Nearest stations, no measurements |
|---|---|---|---|
| A. New stations | 0.66 | **0.88** | 0.85 |
| B. New regions (~200 km away) | 0.61 | 0.77 | **0.78** |

*ROC-AUC, mean of 5 folds: 0.5 is a coin flip, 1 is perfect.*

1. **The probe alone is a weak signal, even on real data.** Its score on new stations (0.66) is almost exactly
   what the Kaggle model reached. The one clear pattern is seasonal: high-nitrate samples come from colder,
   better-oxygenated water, because river nitrate peaks in winter.
2. **Location does most of the work.** High nitrate is concentrated in farming regions (the US Corn Belt,
   north-west Europe, parts of India). Knowing only the coordinates gives 0.86; adding the probe and the month
   raises it to 0.88.
3. **Useful as a lab screen inside a monitored area.** At a new station, sending the 40% highest-risk samples to
   the lab would catch about 90% of the high-nitrate ones. With the cut-off fixed in advance on training data,
   the model sent 42% of test samples to the lab and caught 91% of the high ones.
4. **No better than the neighbours in an unmonitored region.** Far from any training station the model scores
   0.77, the same as simply averaging the 10 nearest known stations (0.78), and it would need 75% of samples
   tested to catch 90%.
5. **A station's own history is the best predictor, but it goes stale.** For 1,481 stations monitored before
   2013, a model using their past nitrate scored 0.92 on 2013-2023. With a cut-off set on 2011-2012 it caught
   84-91% of high samples up to 2020 while sending about 13-14% to the lab, but only 48% in 2021-2023.

![ROC-AUC by test and feature set](results/accuracy.png)

![Lab tests needed to catch 90% of high-nitrate samples](results/screening.png)

![Share of high-nitrate samples per station](results/station_map.png)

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
directly. The screening cut-off (catch at least 90% of high samples) is always chosen on training data: on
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

## Limitations

- **The sample mix is not a random sample of the world's rivers.** It is mostly the US and Europe, with some of
  India, Mexico and Brazil, and the mix changes over time (for example, Waterbase data dominate after 2020).
  The share of high samples by year ([yearly_share.png](results/yearly_share.png)) mixes real trends with this
  change in coverage.
- **Same-day matching only.** A probe reading taken a day apart from the nitrate sample is not used.
- **No land-use or rainfall data yet.** Adding the share of farmland upstream and recent rainfall is the obvious
  next step and would likely help most in unmonitored regions.
- The drop in screening performance in 2021-2023 has not been fully explained. It coincides with the change in
  data sources, so part of it may be a reporting change rather than a change in the rivers.
- This is a research and portfolio project, not a tool for real monitoring decisions.

## How to run

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
make all         # evaluate (~6 min on 4 cores), figures, tests
```

`make data` rebuilds the processed table from the raw archive (downloads 1.2 GB, about 1 minute to process).
`notebooks/walkthrough.ipynb` explains the data and results step by step and re-runs one experiment in about a
minute. All randomness is fixed (`RANDOM_STATE = 42`). Tested with Python 3.13.

```
src/rwq/config.py          every constant that shapes the results (threshold, grid sizes, split year)
src/rwq/download.py        fetch GRQA from Zenodo
src/rwq/build_dataset.py   raw files -> one clean table
src/rwq/features.py        label, season, station/region keys, station history
src/rwq/evaluate.py        tests A, B and C -> results/metrics.json
src/rwq/figures.py         the figures above
tests/                     unit tests (run on every push by GitHub Actions)
```

## Glossary

- **ROC-AUC**: the chance that a randomly chosen high-nitrate sample gets a higher risk score than a randomly
  chosen normal one. 0.5 is guessing, 1 is perfect.
- **PR-AUC**: average precision. More informative when the "high" class is rare (6% here); guessing scores 0.06.
- **Grouped cross-validation**: splitting the data so that all samples of a station (or region) are either all in
  training or all in testing.
- **Nitrate-N**: nitrate expressed as the weight of its nitrogen; multiply by 4.43 to get mg/L of nitrate.

## Licence

Code, figures and text: all rights reserved (see [LICENSE](LICENSE)). The processed data are derived from GRQA
and remain under CC BY 4.0.
