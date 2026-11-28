"""Synthetic tests for PSI, chronology, promotion, and holdout utilities."""

import numpy as np
import pandas as pd

from pg_rent.monitoring import (
    calculate_psi,
    chronological_split,
    locality_mae,
    promotion_decision,
    write_model_comparison,
    write_holdout_predictions,
)


def test_psi_zero_frequency_bin_is_safe():
    reference = pd.Series([1.0, 1.0, 1.0, 2.0])
    current = pd.Series([10.0, 10.0, 10.0, 10.0])
    psi = calculate_psi(reference, current)
    assert np.isfinite(psi)
    assert psi >= 0


def test_psi_identical_distributions_are_zero():
    values = pd.Series(np.arange(100, dtype=float))
    assert calculate_psi(values, values.copy()) == 0.0


def test_psi_detects_distribution_change():
    reference = pd.Series(np.linspace(0, 1, 200))
    current = pd.Series(np.linspace(4, 5, 200))
    assert calculate_psi(reference, current) > 1.0


def test_psi_handles_constant_features():
    reference = pd.Series([7.0] * 20)
    same = pd.Series([7.0] * 20)
    shifted = pd.Series([8.0] * 20)
    assert calculate_psi(reference, same) == 0.0
    assert np.isfinite(calculate_psi(reference, shifted))


def test_psi_ignores_missing_values_but_requires_observations():
    reference = pd.Series([1.0, 2.0, np.nan, 3.0])
    current = pd.Series([1.0, np.nan, 2.0, 3.0])
    assert calculate_psi(reference, current) == 0.0
    with np.testing.assert_raises(ValueError):
        calculate_psi(pd.Series([np.nan]), current)


def test_chronological_split_uses_sorted_dates():
    later = pd.DataFrame(
        {
            "date": ["2026-08-03", "2026-07-01", "2026-07-31", "2026-07-15"],
            "record_id": ["R4", "R1", "R3", "R2"],
            "rent_rs": [4000, 1000, 3000, 2000],
        }
    )
    first, final = chronological_split(later, 0.75)
    assert first["record_id"].tolist() == ["R1", "R2", "R3"]
    assert final["record_id"].tolist() == ["R4"]


def test_chronological_split_has_no_record_or_future_date_overlap():
    later = pd.DataFrame(
        {
            "date": pd.date_range("2026-07-01", periods=10).astype(str),
            "record_id": [f"R{i}" for i in range(10)],
        }
    ).sample(frac=1, random_state=9)
    first, final = chronological_split(later, 0.70)
    assert len(first) == 7
    assert len(final) == 3
    assert set(first.record_id).isdisjoint(final.record_id)
    assert first.date.max() < final.date.min()


def test_locality_mae_groups_and_uses_absolute_errors():
    class ConstantModel:
        def predict(self, frame):
            return np.full(len(frame), 10.0)

    later = pd.DataFrame(
        {
            "record_id": ["A1", "A2", "B1"],
            "locality": ["East", "East", "West"],
            "rent_rs": [8.0, 12.0, 15.0],
            "room_area_sqft": [100, 120, 150],
        }
    )
    results, worst = locality_mae(ConstantModel(), later)
    east = results.set_index("locality").loc["East"]
    west = results.set_index("locality").loc["West"]
    assert east.row_count == 2
    assert east.mae == 2.0
    assert west.row_count == 1
    assert west.mae == 5.0
    assert worst == "West"


def test_promotion_threshold_requires_15_percent_improvement():
    keep = promotion_decision(1000.0, 900.0)
    promote = promotion_decision(1000.0, 840.0)
    assert keep["decision"] == "keep"
    assert promote["decision"] == "promote"


def test_promotion_exact_threshold_and_worse_models():
    assert promotion_decision(1000.0, 850.0)["promote"] is True
    assert promotion_decision(1000.0, 840.0)["promote"] is True
    assert promotion_decision(1000.0, 851.0)["promote"] is False
    assert promotion_decision(1000.0, 1000.0)["promote"] is False
    assert promotion_decision(1000.0, 1100.0)["promote"] is False


def test_model_comparison_report_records_absolute_and_relative_improvement(tmp_path):
    promotion = promotion_decision(1000.0, 800.0)
    result = write_model_comparison(
        tmp_path / "model_comparison.csv",
        v1_mae=1000.0,
        v2_mae=800.0,
        evaluation_count=30,
        training_count=100,
        later_training_count=70,
        promotion=promotion,
        v2_version=2,
    )
    v2_row = result.loc[result["model_version"] == 2].iloc[0]
    assert v2_row["evaluation_record_count"] == 30
    assert v2_row["absolute_mae_improvement"] == 200.0
    assert v2_row["improvement_percentage"] == 20.0


def test_holdout_output_columns_count_and_ids(tmp_path):
    holdout = pd.DataFrame({"record_id": ["R1", "R2"], "feature": [1, 2]})
    result = write_holdout_predictions(holdout, [5.5, 6.5], tmp_path / "preds.csv")
    reread = pd.read_csv(tmp_path / "preds.csv")
    assert result.columns.tolist() == ["record_id", "prediction"]
    assert reread.columns.tolist() == ["record_id", "prediction"]
    assert len(reread) == len(holdout)
    assert reread.record_id.tolist() == holdout.record_id.tolist()
    assert np.isfinite(reread.prediction).all()


def test_holdout_output_rejects_bad_predictions_and_duplicate_ids(tmp_path):
    holdout = pd.DataFrame({"record_id": ["R1", "R2"]})
    with np.testing.assert_raises(ValueError):
        write_holdout_predictions(holdout, [1.0], tmp_path / "bad.csv")
    with np.testing.assert_raises(ValueError):
        write_holdout_predictions(holdout, [1.0, np.inf], tmp_path / "bad.csv")
    duplicate_ids = pd.DataFrame({"record_id": ["R1", "R1"]})
    with np.testing.assert_raises(ValueError):
        write_holdout_predictions(duplicate_ids, [1.0, 2.0], tmp_path / "bad.csv")
