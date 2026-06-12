"""
Baseline pipeline — REBAGG (Branco et al., 2018).

Executes REBAGG over all CSVs in data/ with cross-validation.
Calculated metrics per fold: SERA, F¹_φ, MAE, MSE.
Results saved in results/rebagg_results.csv and results/rebagg_summary.csv.

The relevance function φ is calculated using adjusted boxplot (Medcouple) + CubicHermiteSpline,
faithful to the Ribeiro/UBL method — NOT using KDE density. The curve is fitted only
on the training data and frozen for application on testing and predictions.

Uso
---
    python run_rebagg.py
    python run_rebagg.py --datasets_dir ../data --output results
"""
import warnings
warnings.filterwarnings("ignore")
import os
os.environ["PYTHONWARNINGS"] = "ignore"


from sklearn.tree import DecisionTreeRegressor
import sys
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold

import resreg

sys.path.append(str(Path(__file__).parent))
from metrics.metrics import sera, f1_phi, mae, mse
from relevance import fit_phi_relevance

# ---------------------------------------------------------------------------
# Default paths
# ---------------------------------------------------------------------------
BASE_DIR     = Path(__file__).parent
DATASETS_DIR = BASE_DIR.parent / "data"
RESULTS_DIR  = BASE_DIR / "results"

# ---------------------------------------------------------------------------
# REBAGG Hyperparameters — faithful to Branco et al. (2018)
# ---------------------------------------------------------------------------
N_ESTIMATORS        = 10     # m: number of models in the ensemble
SAMPLE_SIZE         = 1.0    # s: sample size equal to original train size
RELEVANCE_THRESHOLD = 0.8    # ϕ(y) ≥ 0.8 defines rare cases (fixed, as in the paper)
XTRM_TYPE           = "both" # relevant extremes (default): "both", "high" or "low"

# Some datasets have the target strongly concentrated at zero (e.g., forestFires,
# analcatdata_apnea3 have ~50% zeros and median = 0). With "both", the degenerate 
# boxplot marks almost everything as rare and REBAGG fails to form valid domains.
# In these cases, only the HIGH tail is of interest (extreme events), so
# we use "high" (Type U in Table 5 of Ribeiro & Moniz, 2020). Override per dataset:
XTRM_OVERRIDE = {
    "analcatdata_apnea3": "high",
    "forestFires":        "high",
}

# Datasets where the target is not named 'target' nor is it the last column.
# airfoild: target column is 'ScaledSoundPressure' (sound pressure in dB).
TARGET_COLUMN = {
    "airfoild": "ScaledSoundPressure",
}

# Mapping of the 4 paper variants to the resreg API:
#   "balance"      → random_oversample + size_method=balance
#   "variation"    → random_oversample + size_method=variation
#   "balance.SMT"  → smoter           + size_method=balance
#   "variation.SMT"→ smoter           + size_method=variation
VARIANT = "balance"

VARIANT_MAP = {
    "balance":       ("random_oversample", "balance"),
    "variation":     ("random_oversample", "variation"),
    "balance.SMT":   ("smoter",            "balance"),
    "variation.SMT": ("smoter",            "variation"),
}
SAMPLE_METHOD, SIZE_METHOD = VARIANT_MAP[VARIANT]

# ---------------------------------------------------------------------------
# Base model — Random Forest (Branco et al., 2018)
# ntree ∈ {500, 750, 1500}, mtry ∈ {5, 7}
# ---------------------------------------------------------------------------
RF_N_ESTIMATORS = 500
RF_MAX_FEATURES = 5

# ---------------------------------------------------------------------------
# Cross-validation — 5-fold × 2 reps (TCC protocol)
# ---------------------------------------------------------------------------
N_SPLITS    = 5
N_REPEATS   = 2
RANDOM_SEED = 42


# ---------------------------------------------------------------------------
# Pipeline per dataset
# ---------------------------------------------------------------------------

def run_dataset(csv_path: Path) -> list[dict]:
    """Executes REBAGG with CV on a dataset. Returns a list of results per fold."""
    df = pd.read_csv(csv_path)

    # Separation of target from features, in order of priority:
    #  1) Explicit mapping (TARGET_COLUMN) — for datasets with target column
    #     named differently than 'target' (e.g., airfoild → ScaledSoundPressure)
    #  2) Column named 'target' — convention of most benchmark datasets
    #  3) Fallback: last column — Branco/Torgo convention for datasets
    #     without explicit label (e.g., dAiler)
    if csv_path.stem in TARGET_COLUMN:
        tgt = TARGET_COLUMN[csv_path.stem]
        y = df[tgt].values.astype(float)
        X = df.drop(columns=[tgt]).values.astype(float)
        print(f"  Info: Separated via TARGET_COLUMN. Target: {tgt}")
    elif "target" in df.columns:
        y = df["target"].values.astype(float)
        X = df.drop(columns=["target"]).values.astype(float)
        print("  Info: Separated via 'target' column")
    else:
        X = df.iloc[:, :-1].values.astype(float)
        y = df.iloc[:, -1].values.astype(float)
        print("  Info: Separated via last column (fallback)")

    records  = []
    rep_seed = RANDOM_SEED

    # defines the type of extreme for this dataset (override if necessary)
    xtrm = XTRM_OVERRIDE.get(csv_path.stem, XTRM_TYPE)

    for rep in range(N_REPEATS):
        kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=rep_seed)
        rep_seed += 1

        for fold, (train_idx, test_idx) in enumerate(kf.split(X)):
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]

            # fits the relevance curve ONLY on the train set and freezes it.
            # the same curve is applied to train, test and predictions.
            phi_func  = fit_phi_relevance(y_train, xtrm_type=xtrm)
            phi_train = phi_func(y_train)
            phi_test  = phi_func(y_test)

            base = RandomForestRegressor(
                n_estimators=RF_N_ESTIMATORS,
                max_features=RF_MAX_FEATURES,
                random_state=rep_seed,
                n_jobs=1,
            )

            model = resreg.Rebagg(
                m=N_ESTIMATORS,
                s=SAMPLE_SIZE,
                base_reg=base,
            )

            model.fit(
                X_train, y_train,
                relevance=phi_train,
                relevance_threshold=RELEVANCE_THRESHOLD,
                sample_method=SAMPLE_METHOD,
                size_method=SIZE_METHOD,
                random_state=rep_seed,
            )

            y_pred   = model.predict(X_test)
            phi_pred = phi_func(y_pred)   # same frozen curve from train set

            sera_val = sera(y_test, y_pred, phi_test)
            # calculates bloss with full y (faithful to uba: loss.control(y))
            # and passes y_full + phi_func to f1_phi which uses continuous utility
            f1_val   = f1_phi(y_test, y_pred, phi_test, phi_pred,
                              y_full=y,
                              phi_func=phi_func,
                              relevance_threshold=RELEVANCE_THRESHOLD,
                              xtrm_type=xtrm)
            
            mae_val  = mae(y_test, y_pred)
            mse_val  = mse(y_test, y_pred)

            records.append({
                "dataset": csv_path.stem,
                "variant": VARIANT,
                "xtrm":    xtrm,
                "rep":     rep + 1,
                "fold":    fold + 1,
                "sera":    round(sera_val, 6),
                "f1_phi":  round(f1_val, 6) if not np.isnan(f1_val) else None,
                "mae":     round(mae_val, 6),
                "mse":     round(mse_val, 6),
                "n_train": len(train_idx),
                "n_test":  len(test_idx),
            })

            print(
                f"  [{csv_path.stem}] rep={rep+1} fold={fold+1} "
                f"SERA={sera_val:.4f}  F1φ={f1_val:.4f}  "
                f"MAE={mae_val:.4f}  MSE={mse_val:.4f}"
            )

    return records


def save_checkpoint(all_records: list, output_dir: Path) -> None:
    """Saves partial results after each completed dataset."""
    if not all_records:
        return

    results_df = pd.DataFrame(all_records)
    results_df.to_csv(output_dir / "rebagg_results.csv", index=False)

    summary = (
        results_df.groupby("dataset")[["sera", "f1_phi", "mae", "mse"]]
        .agg(["mean", "std"])
        .round(4)
    )
    summary.columns = [
        "sera_mean", "sera_std",
        "f1phi_mean", "f1phi_std",
        "mae_mean", "mae_std",
        "mse_mean", "mse_std",
    ]
    summary.to_csv(output_dir / "rebagg_summary.csv")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Baseline REBAGG")
    parser.add_argument("--datasets_dir", type=Path, default=DATASETS_DIR)
    parser.add_argument("--output",       type=Path, default=RESULTS_DIR)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)

    csv_files = sorted(args.datasets_dir.glob("*.csv"))
    if not csv_files:
        print(f"No CSV found in {args.datasets_dir}")
        return

    print(f"Variant              : {VARIANT}")
    print(f"Relevance            : adjusted boxplot + Hermite (xtrm={XTRM_TYPE}, override={list(XTRM_OVERRIDE)})")
    print(f"Chosen F1 Metric     : UBA (faithful to R)")
    print(f"Threshold            : {RELEVANCE_THRESHOLD} (fixo)")
    print(f"CV                   : {N_SPLITS}-fold × {N_REPEATS} reps")
    print(f"Found datasets       : {len(csv_files)}")
    print(f"Results at           : {args.output / 'rebagg_results.csv'}\n")

    all_records = []

    for i, csv_path in enumerate(csv_files, 1):
        print(f"[{i}/{len(csv_files)}] {csv_path.name}")
        try:
            records = run_dataset(csv_path)
            all_records.extend(records)
            save_checkpoint(all_records, args.output)
            print(f"  ✓ checkpoint saved ({len(all_records)} accumulated records)\n")
        except Exception as e:
            print(f"  ERROR: {e}\n")

    print(f"Done. {len(all_records)} records saved in {args.output / 'rebagg_results.csv'}")

    if all_records:
        results_df = pd.DataFrame(all_records)
        summary = (
            results_df.groupby("dataset")[["sera", "f1_phi", "mae", "mse"]]
            .agg(["mean", "std"])
            .round(4)
        )
        summary.columns = [
            "sera_mean", "sera_std",
            "f1phi_mean", "f1phi_std",
            "mae_mean", "mae_std",
            "mse_mean", "mse_std",
        ]
        print("\n", summary.to_string())


if __name__ == "__main__":
    main()