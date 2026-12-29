"""Extra analyses for the write-up: how much a random split flatters the model, how other model
families do on the same data, which blocks of information matter, and where the model works.

1. Split comparison: the full model scored with a random 5-fold split (samples from the same
   station land in training and test) against the station- and region-grouped splits.
2. Model families on the same features and folds: gradient-boosted trees (this project),
   random forest (the method of the US-wide nutrient model of Shen et al. 2020) and logistic
   regression (median imputation + scaling, a linear baseline).
3. Importance by block: on each region-grouped test fold, shuffle one block of features at a
   time (all its columns together, rows shuffled within the fold) and record the ROC-AUC loss.
4. Results by continent, from the region-grouped out-of-fold predictions.

Outputs results/comparisons.json and results/importance.png.
"""
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import N_FOLDS, PROCESSED, RANDOM_STATE, RESULTS_DIR
from .evaluate import make_model
from .features import FIELD, LAND_COVER, LOCATION, RAIN, SEASON, UPSTREAM, load_dataset
from .landcover import LANDCOVER

FULL = FIELD + SEASON + LOCATION + LAND_COVER + UPSTREAM + RAIN
BLOCKS = {"field probe": FIELD, "season": SEASON, "location": LOCATION,
          "land cover nearby": LAND_COVER, "upstream land": UPSTREAM, "recent rain": RAIN}


def continent(lat: pd.Series, lon: pd.Series) -> pd.Series:
    out = pd.Series("other", index=lat.index)
    out[(lon < -30) & (lat >= 24)] = "USA and Canada"
    out[(lon < -30) & (lat < 24)] = "Latin America"
    out[(lon >= -30) & (lon < 45) & (lat >= 34)] = "Europe"
    out[(lon >= 60) & (lon < 100) & (lat < 40)] = "South Asia"
    return out


MODELS = {
    "gradient-boosted trees": lambda: make_model("regularised"),
    "random forest": lambda: RandomForestClassifier(
        n_estimators=200, min_samples_leaf=50, max_features="sqrt", n_jobs=-1, random_state=RANDOM_STATE),
    "logistic regression": lambda: make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
        LogisticRegression(max_iter=2000)),
}


def lab_share_at_recall(y, p, target=0.9):
    order = np.argsort(-p)
    caught = np.cumsum(y[order]) / y.sum()
    return float((np.searchsorted(caught, target) + 1) / len(y))


def scores(y, p):
    return {"roc_auc": round(roc_auc_score(y, p), 4), "pr_auc": round(average_precision_score(y, p), 4),
            "lab_share_for_90pct": round(lab_share_at_recall(y, p), 4)}


def splits(df):
    yield "random 5-fold (same stations in train and test)", KFold(N_FOLDS, shuffle=True, random_state=RANDOM_STATE).split(df)
    yield "new stations", GroupKFold(N_FOLDS).split(df, groups=df["station"])
    yield "new regions", GroupKFold(N_FOLDS).split(df, groups=df["region"])


def main() -> None:
    df = load_dataset(PROCESSED, LANDCOVER)
    y = df["high"].to_numpy()
    rng = np.random.default_rng(RANDOM_STATE)
    out = {"split_and_model": {}, "importance_new_regions": {}, "by_continent_new_regions": {}}
    region_oof = np.full(len(df), np.nan)
    drops = {b: [] for b in BLOCKS}
    for split_name, folds in splits(df):
        oof = {m: np.full(len(df), np.nan) for m in MODELS}
        for k, (tr, te) in enumerate(folds):
            for m, make in MODELS.items():
                if split_name.startswith("random") and m != "gradient-boosted trees":
                    continue
                model = make().fit(df.iloc[tr][FULL], y[tr])
                oof[m][te] = model.predict_proba(df.iloc[te][FULL])[:, 1]
                if split_name == "new regions" and m == "gradient-boosted trees":
                    test = df.iloc[te][FULL]
                    base = roc_auc_score(y[te], oof[m][te])
                    for b, cols in BLOCKS.items():
                        shuffled = test.copy()
                        shuffled[cols] = test[cols].to_numpy()[rng.permutation(len(test))]
                        drops[b].append(base - roc_auc_score(y[te], model.predict_proba(shuffled)[:, 1]))
            print(f"  {split_name}: fold {k + 1}/{N_FOLDS}", flush=True)
        out["split_and_model"][split_name] = {m: scores(y, p) for m, p in oof.items() if not np.isnan(p).any()}
        if split_name == "new regions":
            region_oof = oof["gradient-boosted trees"]
    out["importance_new_regions"] = {b: {"mean_auc_loss": round(float(np.mean(v)), 4),
                                         "std": round(float(np.std(v)), 4)} for b, v in drops.items()}
    cont = continent(df["lat"], df["lon"])
    for c in sorted(cont.unique()):
        sel = (cont == c).to_numpy()
        if y[sel].sum() >= 20:
            out["by_continent_new_regions"][c] = {"samples": int(sel.sum()), "stations": int(df.loc[sel, "station"].nunique()),
                                                  "share_high": round(float(y[sel].mean()), 4), **scores(y[sel], region_oof[sel])}
    (RESULTS_DIR / "comparisons.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    importance_figure(out["importance_new_regions"], RESULTS_DIR / "importance.png")


def importance_figure(imp: dict, path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    items = sorted(imp.items(), key=lambda kv: kv[1]["mean_auc_loss"])
    fig, ax = plt.subplots(figsize=(7, 3.6))
    names = [k for k, _ in items]
    vals = [v["mean_auc_loss"] for _, v in items]
    errs = [v["std"] for _, v in items]
    ax.barh(names, vals, xerr=errs, color="#257de0", height=0.55,
            error_kw={"ecolor": "#666666", "elinewidth": 1, "capsize": 2})
    for i, (v, e) in enumerate(zip(vals, errs)):
        ax.text(v + e + 0.002, i, f"{v:.3f}", va="center", color="#191919")
    ax.set_xlabel("Loss of ROC-AUC when the block is shuffled")
    ax.set_title("What the model relies on in unseen regions", loc="left", fontweight="bold")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="x", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
