from __future__ import annotations

import itertools
import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler

from src.config import INSURANCE_RAW_COLUMNS, PATHS
from src.features.insurance_features import (
    InsuranceFeatureEngineer,
    bmi_category,
    compute_insurance_counterfactuals,
)
from src.models.quantile_guard import format_prediction_interval
from src.validation.insurance_validator import (
    DataValidationError,
    validate_inference_dataframe,
    validate_training_dataframe,
)


def _valid_row(**overrides) -> dict:
    base = {
        "age": 34,
        "sex": "female",
        "bmi": 29.4,
        "children": 1,
        "smoker": "yes",
        "region": "southeast",
    }
    base.update(overrides)
    return base


# Suite A: Data validation & schema edge-case traps

def test_validator_rejects_boolean_and_fractional_integer_traps():
    for bad in [
        _valid_row(age=True),
        _valid_row(children=False),
        _valid_row(bmi=True),
        _valid_row(age=34.5),
        _valid_row(children=1.9),
    ]:
        with pytest.raises(DataValidationError):
            validate_inference_dataframe(pd.DataFrame([bad]))


def test_validator_rejects_non_finite_and_locale_strings():
    for bad_bmi in [
        float("nan"),
        float("inf"),
        float("-inf"),
        "NaN",
        "Infinity",
        "30,5",
        "30.5 kg/m2",
        "1e309",
        "",
        "   ",
        None,
    ]:
        with pytest.raises(DataValidationError):
            validate_inference_dataframe(pd.DataFrame([_valid_row(bmi=bad_bmi)]))


def test_validator_boundaries_and_no_silent_clipping():
    # Exact legal limits pass cleanly
    for ok in [
        _valid_row(age=18, bmi=12.0, children=0),
        _valid_row(age=100, bmi=65.0, children=12),
    ]:
        clean, report = validate_inference_dataframe(pd.DataFrame([ok]))
        assert report.passed is True
        assert len(clean) == 1

    # Boundary violations rejected both at validator and feature transformer (no silent clip)
    for bad in [
        _valid_row(age=17),
        _valid_row(age=101),
        _valid_row(age=250),
        _valid_row(bmi=11.999),
        _valid_row(bmi=65.001),
        _valid_row(bmi=500.0),
        _valid_row(children=-1),
        _valid_row(children=13),
    ]:
        df_bad = pd.DataFrame([bad])
        with pytest.raises(DataValidationError):
            validate_inference_dataframe(df_bad)
        with pytest.raises(DataValidationError):
            InsuranceFeatureEngineer().transform(df_bad)


def test_validator_categories_xss_and_schema_drift():
    # Whitespace and case canonicalize cleanly
    clean, _ = validate_inference_dataframe(pd.DataFrame([_valid_row(smoker="  YES  ", region=" SouthEast ")]))
    assert clean.loc[0, "smoker"] == "yes"
    assert clean.loc[0, "region"] == "southeast"

    for bad_region in ["M", "unknown", "<script>alert(1)</script>", "yes'; DROP TABLE--"]:
        with pytest.raises(DataValidationError):
            validate_inference_dataframe(pd.DataFrame([_valid_row(region=bad_region)]))

    # Missing column and extra column rejection
    df_missing = pd.DataFrame([_valid_row()]).drop(columns=["smoker"])
    with pytest.raises(DataValidationError):
        validate_inference_dataframe(df_missing)
    with pytest.raises(DataValidationError):
        InsuranceFeatureEngineer().transform(df_missing)

    df_extra = pd.DataFrame([{**_valid_row(), "secret_leak": 999}])
    with pytest.raises(DataValidationError):
        validate_inference_dataframe(df_extra, allow_extra_columns=False)


def test_training_validator_dedup_minimum_rows_and_constant_target():
    # Empty, tiny, and zero-variance target datasets fail cleanly
    with pytest.raises(DataValidationError):
        validate_training_dataframe(pd.DataFrame(columns=list(INSURANCE_RAW_COLUMNS) + ["charges"]))

    tiny = pd.DataFrame([{**_valid_row(), "charges": 5000.0 + i} for i in range(10)])
    with pytest.raises(DataValidationError):
        validate_training_dataframe(tiny)

    const_target = pd.DataFrame([{**_valid_row(age=18 + (i % 40), bmi=20.0 + (i % 20)), "charges": 5000.0} for i in range(50)])
    with pytest.raises(DataValidationError):
        validate_training_dataframe(const_target)

    # Case/whitespace near-twin duplicates caught post-normalization
    rows = [{**_valid_row(age=20 + (i % 30), bmi=20.0 + (i % 15) * 0.7), "charges": 4000.0 + i * 100.0} for i in range(45)]
    rows.append({**_valid_row(age=20, bmi=20.0, smoker=" YES  "), "charges": 4000.0})
    rows[0] = {**_valid_row(age=20, bmi=20.0, smoker="yes"), "charges": 4000.0}
    clean_df, rep = validate_training_dataframe(pd.DataFrame(rows))
    assert rep.duplicate_rows_removed >= 1
    assert len(clean_df) == len(rows) - rep.duplicate_rows_removed


# Suite B: Zero-leakage, quantile crossing sweep, and immutability

def test_quantile_crossing_grid_and_clamp_invariant():
    crossed = format_prediction_interval(45000.0, 30000.0, 20000.0)
    assert crossed.clamped_or_reordered is True
    assert 0.0 < crossed.low <= crossed.point <= crossed.high

    reg = joblib.load(PATHS.insurance_model_dir / "champion_regressor.joblib")
    q10 = joblib.load(PATHS.insurance_model_dir / "quantile_p10.joblib")
    q90 = joblib.load(PATHS.insurance_model_dir / "quantile_p90.joblib")

    grid = list(itertools.product(
        [18, 35, 64, 95],
        ["female", "male"],
        [12.0, 24.9, 25.0, 30.0, 50.0, 65.0],
        [0, 5, 12],
        ["no", "yes"],
        ["southwest"],
    ))
    df_grid = pd.DataFrame(grid, columns=list(INSURANCE_RAW_COLUMNS))
    pts = reg.predict(df_grid)
    los = q10.predict(df_grid)
    his = q90.predict(df_grid)

    for lo, pt, hi in zip(los, pts, his):
        iv = format_prediction_interval(lo, pt, hi)
        assert np.isfinite(iv.low) and np.isfinite(iv.point) and np.isfinite(iv.high)
        assert 0.0 < iv.low <= iv.point <= iv.high


def test_scaler_isolation_and_dataframe_immutability():
    train_df = pd.DataFrame([_valid_row(age=25, bmi=22.0), _valid_row(age=35, bmi=26.0)])
    test_df = pd.DataFrame([_valid_row(age=99, bmi=64.0)])

    fe = InsuranceFeatureEngineer()
    train_orig = train_df.copy(deep=True)
    eng_train = fe.fit_transform(train_df)
    eng_test = fe.transform(test_df)

    pd.testing.assert_frame_equal(train_df, train_orig)

    scaler = StandardScaler().fit(eng_train[["age", "bmi"]])
    combined_scaler = StandardScaler().fit(pd.concat([eng_train, eng_test], ignore_index=True)[["age", "bmi"]])
    assert scaler.mean_[1] != pytest.approx(combined_scaler.mean_[1], abs=1.0)
    assert bmi_category(30.0).startswith("Obese")
    assert bmi_category(25.0) == "Overweight"


def test_counterfactual_scenarios_all_branches_finite():
    reg = joblib.load(PATHS.insurance_model_dir / "champion_regressor.joblib")
    for prof in [
        _valid_row(age=22, bmi=21.0, smoker="no"),
        _valid_row(age=30, bmi=25.0, smoker="no"),
        _valid_row(age=30, bmi=22.0, smoker="yes"),
        _valid_row(age=45, bmi=36.0, smoker="yes"),
    ]:
        df_prof = pd.DataFrame([prof])
        before = df_prof.copy(deep=True)
        scenarios = compute_insurance_counterfactuals(prof, reg.predict)
        pd.testing.assert_frame_equal(df_prof, before)
        assert len(scenarios) >= 1
        for sc in scenarios:
            assert sc["projected_cost"] >= 0.0
            assert sc["annual_savings"] >= 0.0
            assert 0.0 <= sc["reduction_pct"] <= 100.0
            assert "van Geloven" in sc["associative_note"]
