"""Three honest tests of how well cheap measurements flag high-nitrate river samples.

A. New stations:  5-fold cross-validation where all samples from a station (~1 km cell) sit in
                  the same fold, so the model is always scored on stations it has never seen.
B. New regions:   the same, but whole 2 x 2 degree blocks (~200 km) are held out together.
C. Future years:  stations with a monitoring history; train on samples before 2013 and test on
                  2013 onwards, adding each station's own past nitrate as features. Here the
                  screening cut-off is set on the latest training years (2011-2012).

For every test we also report a screening result: choose a cut-off on training data only so
that 90% of high-nitrate samples would be flagged, then count how many lab analyses could be
skipped on the test data and what share of high-nitrate samples was actually caught.
"""
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.neighbors import KNeighborsRegressor

from .config import N_FOLDS, PROCESSED, RANDOM_STATE, RESULTS_DIR, TARGET_RECALL, TIME_SPLIT_YEAR
from .features import FEATURE_SETS, FIELD, HISTORY, LOCATION, SEASON, load_dataset, station_history
from .landcover import LANDCOVER


# Two settings for the boosted trees: the library default, and a slower, more regularised one
# (bigger leaves) that generalises better to places the model has not seen. Which one is used
# is decided separately in every training set, on held-out training stations (never on test data).
MODEL_SETTINGS = {
    "default": dict(max_iter=300, learning_rate=0.1),
    "regularised": dict(max_iter=600, learning_rate=0.05, min_samples_leaf=500, l2_regularization=1.0),
}


def make_model(setting: str = "default") -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        early_stopping=False, random_state=RANDOM_STATE, **MODEL_SETTINGS[setting])


def neighbour_score(train: pd.DataFrame, test: pd.DataFrame, k: int = 10) -> np.ndarray:
    """Baseline that uses no measurements at all: the average (log) nitrate of the k nearest
    training stations. If this matches the model, the measurements add nothing."""
    st = train.groupby("station").agg(lat=("lat", "first"), lon=("lon", "first"),
                                      log_n=("no3n", lambda s: np.log1p(s).mean()))
    knn = KNeighborsRegressor(n_neighbors=k).fit(np.radians(st[["lat", "lon"]]), st["log_n"])
    return knn.predict(np.radians(test[["lat", "lon"]]))


def recall_cutoff(y: np.ndarray, score: np.ndarray, target: float = TARGET_RECALL) -> float:
    """Highest cut-off that still flags at least `target` of the positives."""
    pos = np.sort(score[y == 1])[::-1]
    if len(pos) == 0:
        raise ValueError("no positive samples to set a cut-off")
    return float(pos[int(np.ceil(target * len(pos))) - 1])


def screening(y: np.ndarray, score: np.ndarray, cutoff: float) -> dict:
    flagged = score >= cutoff
    return {"recall": float(flagged[y == 1].mean()), "share_flagged": float(flagged.mean())}


def fit_with_cutoff(train: pd.DataFrame, features: list, group_col: str):
    """Hold out 20% of the training groups. On them, pick the model setting with the best
    PR-AUC and set the screening cut-off; then refit that setting on all training rows.
    Nothing here ever looks at the test data."""
    inner = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
    a, b = next(inner.split(train, groups=train[group_col]))
    y_b = train.iloc[b]["high"].to_numpy()
    best = None
    for setting in MODEL_SETTINGS:
        m = make_model(setting).fit(train.iloc[a][features], train.iloc[a]["high"])
        p = m.predict_proba(train.iloc[b][features])[:, 1]
        score = average_precision_score(y_b, p)
        if best is None or score > best[0]:
            best = (score, setting, recall_cutoff(y_b, p))
    _, setting, cutoff = best
    return make_model(setting).fit(train[features], train["high"]), cutoff, setting


def summarise(rows: list) -> dict:
    arr = pd.DataFrame(rows)
    return {c: {"mean": round(float(arr[c].mean()), 4), "std": round(float(arr[c].std(ddof=0)), 4)}
            for c in arr.columns}


def grouped_cv(df: pd.DataFrame, group_col: str, oof: pd.DataFrame | None = None) -> dict:
    results = {name: [] for name in list(FEATURE_SETS) + ["nearest stations (no measurements)"]}
    for fold, (tr, te) in enumerate(GroupKFold(n_splits=N_FOLDS).split(df, groups=df[group_col])):
        train, test = df.iloc[tr], df.iloc[te]
        y = test["high"].to_numpy()
        for name, feats in FEATURE_SETS.items():
            model, cutoff, setting = fit_with_cutoff(train, feats, group_col)
            p = model.predict_proba(test[feats])[:, 1]
            results[name].append({"roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
                                  **screening(y, p, cutoff), "regularised_chosen": setting == "regularised"})
            if oof is not None:
                oof.loc[test.index, name] = p
        p = neighbour_score(train, test)
        results["nearest stations (no measurements)"].append(
            {"roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p)})
        print(f"  {group_col} fold {fold + 1}/{N_FOLDS} done", flush=True)
    return {name: summarise(rows) for name, rows in results.items()}


def future_years(df: pd.DataFrame, min_history: int = 5) -> dict:
    hist = station_history(df, last_year=TIME_SPLIT_YEAR)
    d = df.join(hist, how="inner")
    d = d[d["hist_n"] >= min_history]
    train = d[d["year"] < TIME_SPLIT_YEAR]
    test = d[d["year"] >= TIME_SPLIT_YEAR]
    y = test["high"].to_numpy()
    sets = {
        "station history only": HISTORY,
        "station history + field probe + season": HISTORY + FIELD + SEASON,
        "field probe + season + location": FIELD + SEASON + LOCATION,
    }
    out = {"n_train": int(len(train)), "n_test": int(len(test)),
           "n_stations": int(test["station"].nunique()), "prevalence_test": round(float(y.mean()), 4)}
    # The cut-off is set on the two most recent training years (model fitted on the years
    # before them), because nitrate levels drift over time and an older cut-off would be stale.
    early = train[train["year"] < TIME_SPLIT_YEAR - 2]
    recent = train[train["year"] >= TIME_SPLIT_YEAR - 2]
    for name, feats in sets.items():
        m = make_model().fit(early[feats], early["high"])
        cutoff = recall_cutoff(recent["high"].to_numpy(), m.predict_proba(recent[feats])[:, 1])
        model = make_model().fit(train[feats], train["high"])
        p = model.predict_proba(test[feats])[:, 1]
        by_period = {}
        for y0, y1 in [(2013, 2016), (2017, 2020), (2021, 2023)]:
            sel = ((test["year"] >= y0) & (test["year"] <= y1)).to_numpy()
            if y[sel].sum() > 0:
                by_period[f"{y0}-{y1}"] = {k: round(v, 4) for k, v in screening(y[sel], p[sel], cutoff).items()}
        out[name] = {"roc_auc": round(roc_auc_score(y, p), 4), "pr_auc": round(average_precision_score(y, p), 4),
                     **{k: round(v, 4) for k, v in screening(y, p, cutoff).items()},
                     "screening_by_period": by_period}
    # Simplest possible rule: score = the station's past share of high samples.
    p = test["hist_high_rate"].to_numpy()
    out["rule: past share of high samples"] = {"roc_auc": round(roc_auc_score(y, p), 4),
                                               "pr_auc": round(average_precision_score(y, p), 4)}
    return out


def main() -> None:
    df = load_dataset(PROCESSED, LANDCOVER)
    RESULTS_DIR.mkdir(exist_ok=True)
    summary = {
        "n_samples": int(len(df)), "n_stations": int(df["station"].nunique()),
        "n_regions": int(df["region"].nunique()), "prevalence": round(float(df["high"].mean()), 4),
    }
    oof = pd.DataFrame(index=df.index, columns=list(FEATURE_SETS), dtype=float)
    print("A. new stations")
    summary["A_new_stations"] = grouped_cv(df, "station", oof)
    print("B. new regions")
    summary["B_new_regions"] = grouped_cv(df, "region")
    print("C. future years")
    summary["C_future_years"] = future_years(df)
    (RESULTS_DIR / "metrics.json").write_text(json.dumps(summary, indent=2))
    oof.astype("float32").round(4).join(df[["high"]].astype("int8")).to_parquet(
        RESULTS_DIR / "oof_new_stations.parquet", compression="zstd")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
