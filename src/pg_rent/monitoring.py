"""PSI, locality MAE, chronological retraining, promotion, and holdout utilities."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import yaml
from mlflow import MlflowClient
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline

from .cleaning import clean_data
from .config import load_config
from .preprocessing import build_preprocessor, features_and_target


ROOT = Path(__file__).resolve().parents[2]
NUMERIC_FEATURES = [
    "distance_to_campus_km",
    "room_area_sqft",
    "sharing",
    "meals_per_day",
    "building_age_yr",
    "wifi_mbps",
]


def calculate_psi(reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
    """Calculate PSI using 10 reference-derived equal-width bins.

    Values beyond the reference range are included in the first or last bin.
    Missing values are excluded. A Jeffreys-style 0.5 pseudo-count is added to
    every bin before converting counts to proportions, which keeps empty bins
    finite in the logarithm.
    """
    if bins != 10:
        raise ValueError("Stage 4 PSI is defined with exactly 10 bins")
    reference_values = pd.to_numeric(reference, errors="coerce").dropna().to_numpy()
    current_values = pd.to_numeric(current, errors="coerce").dropna().to_numpy()
    if reference_values.size == 0 or current_values.size == 0:
        raise ValueError("PSI requires at least one non-missing value per dataset")

    low = float(reference_values.min())
    high = float(reference_values.max())
    if low == high:
        half_width = max(abs(low) * 1e-6, 1e-6)
        low -= half_width
        high += half_width
    internal_edges = np.linspace(low, high, bins + 1)[1:-1]

    # digitize returns values outside the reference range in the edge buckets.
    ref_counts = np.bincount(
        np.digitize(reference_values, internal_edges), minlength=bins
    )
    cur_counts = np.bincount(
        np.digitize(current_values, internal_edges), minlength=bins
    )
    ref_smoothed = ref_counts.astype(float) + 0.5
    cur_smoothed = cur_counts.astype(float) + 0.5
    ref_pct = ref_smoothed / ref_smoothed.sum()
    cur_pct = cur_smoothed / cur_smoothed.sum()
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def psi_interpretation(value: float) -> str:
    """Map PSI to commonly used drift bands."""
    if value < 0.10:
        return "low"
    if value < 0.25:
        return "moderate"
    return "high"


def calculate_all_psi(
    reference: pd.DataFrame, current: pd.DataFrame, bins: int = 10
) -> pd.DataFrame:
    """Calculate 10-bin PSI for every configured numeric feature."""
    if bins != 10:
        raise ValueError("Stage 4 PSI is defined with exactly 10 bins")
    rows = []
    for column in NUMERIC_FEATURES:
        if column in reference and column in current:
            value = calculate_psi(reference[column], current[column], bins)
            rows.append(
                {
                    "feature": column,
                    "psi": value,
                    "interpretation": psi_interpretation(value),
                }
            )
    return pd.DataFrame(rows).sort_values("psi", ascending=False, ignore_index=True)


def locality_mae(model: Any, later: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Evaluate v1 MAE separately for every locality."""
    rows = []
    X, y = features_and_target(later, "rent_rs")
    if y is None:
        raise ValueError("later.csv must contain rent_rs")
    for locality, indices in later.groupby("locality", sort=True).groups.items():
        local_X = X.loc[indices]
        local_y = y.loc[indices]
        pred = model.predict(local_X)
        rows.append(
            {
                "locality": locality,
                "row_count": len(indices),
                "mae": float(mean_absolute_error(local_y, pred)),
            }
        )
    result = pd.DataFrame(rows).sort_values("mae", ascending=False, ignore_index=True)
    worst = str(result.iloc[0]["locality"])
    return result, worst


def chronological_split(
    later: pd.DataFrame, first_fraction: float = 0.70
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sort later data by date and split it chronologically without leakage."""
    if not 0 < first_fraction < 1:
        raise ValueError("first_fraction must be between 0 and 1")
    if len(later) < 2:
        raise ValueError("At least two later records are required for a split")
    sorted_later = later.copy()
    sorted_later["date"] = pd.to_datetime(sorted_later["date"], errors="raise")
    sorted_later = sorted_later.sort_values(
        ["date", "record_id"], kind="stable"
    ).reset_index(drop=True)
    split_index = int(len(sorted_later) * first_fraction)
    split_index = max(1, min(split_index, len(sorted_later) - 1))
    return sorted_later.iloc[:split_index].copy(), sorted_later.iloc[
        split_index:
    ].copy()


def sha256_file(path: str | Path) -> str:
    """Compute a dataset SHA-256 from original bytes."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def promotion_decision(
    v1_mae: float, v2_mae: float, threshold: float = 0.15
) -> dict[str, Any]:
    """Apply the assignment's relative 15% improvement promotion rule."""
    if not np.isfinite([v1_mae, v2_mae, threshold]).all():
        raise ValueError("MAEs and threshold must be finite")
    if v1_mae < 0 or v2_mae < 0 or not 0 <= threshold < 1:
        raise ValueError("MAEs must be nonnegative and threshold in [0, 1)")
    relative_improvement = (v1_mae - v2_mae) / v1_mae if v1_mae > 0 else 0.0
    promote = relative_improvement >= threshold
    return {
        "promote": promote,
        "decision": "promote" if promote else "keep",
        "relative_improvement": float(relative_improvement),
    }


def write_holdout_predictions(
    holdout: pd.DataFrame, predictions: Any, output_path: str | Path
) -> pd.DataFrame:
    """Validate predictions and write exactly record_id,prediction in input order."""
    if "record_id" not in holdout:
        raise ValueError("Holdout data must contain record_id")
    record_ids = holdout["record_id"].reset_index(drop=True)
    if record_ids.isna().any() or record_ids.duplicated().any():
        raise ValueError("Holdout record_id values must be present and unique")

    values = np.asarray(predictions, dtype=float).reshape(-1)
    if len(values) != len(holdout):
        raise ValueError("Prediction count differs from holdout row count")
    if not np.isfinite(values).all():
        raise ValueError("Predictions contain NaN or infinite values")

    result = pd.DataFrame({"record_id": record_ids, "prediction": values})
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(path, index=False)
    return result


def write_model_comparison(
    output_path: Path,
    v1_mae: float,
    v2_mae: float,
    evaluation_count: int,
    training_count: int,
    later_training_count: int,
    promotion: dict[str, Any],
    v2_version: int,
) -> pd.DataFrame:
    """Write v1/v2 evaluation metrics and the evidence-based promotion decision."""
    evaluation_description = "Chronologically last 30% of later.csv"
    rows = [
        {
            "model_version": 1,
            "training_dataset": "Cleaned original train.csv only",
            "evaluation_dataset": evaluation_description,
            "evaluation_record_count": evaluation_count,
            "mae": v1_mae,
            "absolute_mae_improvement": 0.0,
            "improvement_percentage": 0.0,
            "promotion_decision": promotion["decision"],
        },
        {
            "model_version": v2_version,
            "training_dataset": f"Cleaned train.csv + first 70% of later.csv ({training_count} + {later_training_count} rows)",
            "evaluation_dataset": evaluation_description,
            "evaluation_record_count": evaluation_count,
            "mae": v2_mae,
            "absolute_mae_improvement": v1_mae - v2_mae,
            "improvement_percentage": promotion["relative_improvement"] * 100.0,
            "promotion_decision": promotion["decision"],
        },
    ]
    comparison = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(output_path, index=False)
    return comparison


def write_stage4_report(
    output_path: Path,
    psi: pd.DataFrame,
    locality: pd.DataFrame,
    first_later_count: int,
    final_later_count: int,
    v1_mae: float,
    v2_mae: float,
    promotion: dict[str, Any],
    v2_version: int,
    champion_version: int,
    holdout_count: int,
) -> None:
    """Write a concise narrative of measured Stage 4 outcomes and methods."""
    lines = [
        "# Stage 4 Results",
        "",
        "## Method",
        "PSI uses 10 equal-width bins spanning the cleaned training reference range. Values outside that range are counted in the first/last bins; missing values are excluded. A 0.5 pseudo-count is added to each bin before calculating proportions and the PSI logarithm.",
        "Later data is sorted by date and record_id. The first 70% is used with cleaned train.csv for retraining; only the final 30% is used for v1/v2 evaluation. The preprocessing pipeline is fitted only on retraining data.",
        "",
        "## PSI",
        "| Feature | PSI | Interpretation |",
        "|---|---:|---|",
    ]
    for row in psi.to_dict("records"):
        lines.append(
            f"| {row['feature']} | {row['psi']:.6f} | {row['interpretation']} |"
        )
    lines += [
        "",
        f"Most drifted feature: **{psi.iloc[0]['feature']}**.",
        "",
        "## Locality MAE (v1 on all later.csv rows)",
        "| Locality | Records | MAE |",
        "|---|---:|---:|",
    ]
    for row in locality.to_dict("records"):
        lines.append(f"| {row['locality']} | {row['row_count']} | {row['mae']:.6f} |")
    lines += [
        "",
        f"Worst-performing locality: **{locality.iloc[0]['locality']}**.",
        "",
        "## Retraining and Promotion",
        f"Chronological later split: {first_later_count} training rows and {final_later_count} evaluation rows.",
        f"v1 MAE: {v1_mae:.6f}; v2 MAE: {v2_mae:.6f}.",
        f"Absolute MAE improvement: {v1_mae - v2_mae:.6f} rupees.",
        f"Relative improvement: {promotion['relative_improvement'] * 100:.4f}% (promotion threshold: 15%).",
        f"Decision: **{promotion['decision']}**. v2 was registered as version {v2_version}; current champion is version {champion_version}.",
        "",
        "## Holdout",
        f"Wrote {holdout_count} predictions to `predictions/holdout_predictions.csv`.",
    ]
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_monitoring_and_retraining() -> dict[str, Any]:
    """Compute PSI, locality MAE, retrain v2, apply promotion, and write holdout predictions."""
    """Compute Stage 4 analyses, retrain/register v2, apply promotion, and predict holdout."""
    config = load_config(ROOT / "params.yaml")
    train_path = ROOT / config["data"]["train_csv"]
    later_path = ROOT / config.get("data", {}).get("later_csv", "data/later.csv")
    holdout_path = ROOT / config.get("data", {}).get(
        "holdout_csv", "data/holdout_features.csv"
    )
    target = config["data"]["target_column"]
    monitor_config = config.get("monitoring", {})
    first_fraction = float(monitor_config.get("later_train_fraction", 0.70))
    promotion_threshold = float(monitor_config.get("promotion_threshold", 0.15))
    psi_bins = int(monitor_config.get("psi_bins", 10))
    seed = int(config["split"]["random_seed"])
    experiment_name = config["mlflow"]["experiment_name"]
    model_name = config["mlflow"]["registered_model_name"]

    train_clean = clean_data(pd.read_csv(train_path))
    later_clean = clean_data(pd.read_csv(later_path), correct_train_unit_mixup=False)
    holdout_original = pd.read_csv(holdout_path)
    train_hash = sha256_file(train_path)
    later_hash = sha256_file(later_path)

    psi = calculate_all_psi(train_clean, later_clean, bins=psi_bins)
    if psi.empty:
        raise ValueError("No numeric features were available for PSI")
    reports_dir = ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    psi.to_csv(reports_dir / "psi_results.csv", index=False)

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    client = MlflowClient()
    v1 = mlflow.pyfunc.load_model(f"models:/{model_name}/1")
    locality, worst = locality_mae(v1, later_clean)
    locality.to_csv(reports_dir / "locality_mae.csv", index=False)

    first_later, final_later = chronological_split(later_clean, first_fraction)
    retrain = pd.concat([train_clean, first_later], ignore_index=True)
    X_retrain, y_retrain = features_and_target(retrain, target)
    X_check, y_check = features_and_target(final_later, target)
    if y_retrain is None or y_check is None:
        raise ValueError(f"Training and evaluation data must include {target}")

    model_params = dict(config["models"]["extra_trees_300"])
    model_params["random_state"] = seed
    v2 = Pipeline(
        [
            ("preprocessor", build_preprocessor()),
            ("regressor", ExtraTreesRegressor(**model_params)),
        ]
    )
    v2.fit(X_retrain, y_retrain)
    v1_mae = float(mean_absolute_error(y_check, v1.predict(X_check)))
    v2_mae = float(mean_absolute_error(y_check, v2.predict(X_check)))
    promotion = promotion_decision(v1_mae, v2_mae, threshold=promotion_threshold)

    mlflow.set_experiment(experiment_name)
    with mlflow.start_run(run_name="v2-chronological-retrain") as v2_run:
        mlflow.log_param("data_sha256", train_hash)
        mlflow.log_param("later_data_sha256", later_hash)
        mlflow.log_param("later_train_fraction", first_fraction)
        mlflow.log_param("promotion_threshold", promotion_threshold)
        mlflow.log_param("training_rows_original", len(train_clean))
        mlflow.log_param("training_rows_later", len(first_later))
        mlflow.log_param("evaluation_rows", len(final_later))
        mlflow.log_param(
            "evaluation_date_start", final_later["date"].min().strftime("%Y-%m-%d")
        )
        mlflow.log_param(
            "evaluation_date_end", final_later["date"].max().strftime("%Y-%m-%d")
        )
        mlflow.log_param("model_name", "ExtraTreesRegressor")
        for key, value in model_params.items():
            mlflow.log_param(key, value)
        mlflow.log_metric("mae_v1_evaluation", v1_mae)
        mlflow.log_metric("mae_v2_evaluation", v2_mae)
        mlflow.log_metric("absolute_mae_improvement", v1_mae - v2_mae)
        mlflow.log_metric("relative_mae_improvement", promotion["relative_improvement"])
        logged_model = mlflow.sklearn.log_model(
            v2,
            name="v2_pipeline",
            serialization_format="cloudpickle",
        )
        registered = mlflow.register_model(
            model_uri=logged_model.model_uri,
            name=model_name,
        )
        v2_version = int(registered.version)

    # Register every candidate. Only the evaluation rule controls the alias.
    champion_version = v2_version if promotion["promote"] else 1
    client.set_registered_model_alias(model_name, "champion", champion_version)
    champion = mlflow.pyfunc.load_model(f"models:/{model_name}@champion")

    comparison = write_model_comparison(
        reports_dir / "model_comparison.csv",
        v1_mae=v1_mae,
        v2_mae=v2_mae,
        evaluation_count=len(final_later),
        training_count=len(train_clean),
        later_training_count=len(first_later),
        promotion=promotion,
        v2_version=v2_version,
    )

    holdout_clean = clean_data(holdout_original, correct_train_unit_mixup=False)
    holdout_X, _ = features_and_target(holdout_clean, target)
    prediction_frame = write_holdout_predictions(
        holdout_original,
        champion.predict(holdout_X),
        ROOT / "predictions" / "holdout_predictions.csv",
    )

    write_stage4_report(
        reports_dir / "stage4_report.md",
        psi=psi,
        locality=locality,
        first_later_count=len(first_later),
        final_later_count=len(final_later),
        v1_mae=v1_mae,
        v2_mae=v2_mae,
        promotion=promotion,
        v2_version=v2_version,
        champion_version=champion_version,
        holdout_count=len(prediction_frame),
    )

    findings = yaml.safe_load((ROOT / "findings.yaml").read_text(encoding="utf-8"))
    monitoring = findings.setdefault("monitoring", {})
    monitoring.update(
        {
            "psi": {row["feature"]: float(row["psi"]) for _, row in psi.iterrows()},
            "most_drifted_feature": str(psi.iloc[0]["feature"]),
            "mae_by_group": {
                str(row["locality"]): float(row["mae"])
                for _, row in locality.iterrows()
            },
            "worst_served_group": worst,
            "mae_v1_on_check": v1_mae,
            "mae_v2_on_check": v2_mae,
            "absolute_mae_improvement": float(v1_mae - v2_mae),
            "relative_improvement": float(promotion["relative_improvement"]),
            "later_train_records": int(len(first_later)),
            "later_evaluation_records": int(len(final_later)),
            "decision": promotion["decision"],
        }
    )
    findings["tracking"]["champion_version"] = champion_version
    (ROOT / "findings.yaml").write_text(
        yaml.safe_dump(findings, sort_keys=False), encoding="utf-8"
    )

    return {
        "psi": psi.to_dict("records"),
        "most_drifted_feature": str(psi.iloc[0]["feature"]),
        "locality_mae": locality.to_dict("records"),
        "worst_served_group": worst,
        "later_training_rows": len(first_later),
        "later_evaluation_rows": len(final_later),
        "v1_mae": v1_mae,
        "v2_mae": v2_mae,
        "promotion": promotion,
        "v2_version": v2_version,
        "v2_run_id": v2_run.info.run_id,
        "champion_version": champion_version,
        "holdout_rows": len(prediction_frame),
        "holdout_path": str(ROOT / "predictions" / "holdout_predictions.csv"),
        "model_comparison": comparison.to_dict("records"),
    }


if __name__ == "__main__":
    print(run_monitoring_and_retraining())
