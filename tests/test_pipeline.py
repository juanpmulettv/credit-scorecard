"""Tests del pipeline. Usan datos sintéticos, así que corren sin descargar nada de Kaggle."""
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import MORA_COLS, TARGET, clean
from src.metrics import ks_stat
from src.predict import load_artifacts, risk_band, score_client
from src.scorecard import scaling, score_clients
from src.train import MIN_IV, run_pipeline
from src.woe import fit_woe, is_monotonic, split_data, transform_woe

RAW_REAL = Path("data/raw/cs-training.csv")
_CACHE = {}


def make_data(n=8000, seed=0):
    """Dataset sintético con la misma estructura que Give Me Some Credit."""
    rng = np.random.default_rng(seed)
    util = rng.beta(0.6, 1.5, n) * 1.3
    age = rng.integers(21, 85, n)
    n3059, n6089, n90 = rng.poisson(0.3, n), rng.poisson(0.15, n), rng.poisson(0.15, n)
    income = rng.lognormal(8.6, 0.5, n)
    deps = rng.integers(0, 5, n).astype(float)
    z = (-4.0 + 2.2 * util - 0.025 * (age - 45) + 0.7 * n3059 + 0.6 * n90 + 0.5 * n6089
         - 0.0004 * (income - 5400) + 0.3 * deps)
    df = pd.DataFrame({
        TARGET: (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int),
        "RevolvingUtilizationOfUnsecuredLines": util,
        "age": age,
        "NumberOfTime30-59DaysPastDueNotWorse": n3059,
        "DebtRatio": rng.lognormal(-1, 1, n),
        "MonthlyIncome": income,
        "NumberOfOpenCreditLinesAndLoans": rng.integers(0, 20, n),
        "NumberOfTimes90DaysLate": n90,
        "NumberRealEstateLoansOrLines": rng.integers(0, 5, n),
        "NumberOfTime60-89DaysPastDueNotWorse": n6089,
        "NumberOfDependents": deps,
    })
    df.loc[rng.random(n) < 0.2, "MonthlyIncome"] = np.nan
    df.loc[rng.random(n) < 0.03, "NumberOfDependents"] = np.nan
    df.index = range(1, n + 1)
    return df


def pipeline_result():
    if "res" not in _CACHE:
        tmp = tempfile.mkdtemp()
        _CACHE["res"] = run_pipeline(make_data(), models_dir=f"{tmp}/m", reports_dir=f"{tmp}/r",
                                     save_plots=False)
        _CACHE["art_path"] = f"{tmp}/m/scorecard.json"
    return _CACHE["res"]


# ---------------- limpieza ----------------
def test_clean_drops_duplicates_and_invalid_age():
    df = make_data(200)
    df.loc[5, "age"] = 0
    df = pd.concat([df, df.iloc[[10]]])           # un duplicado exacto
    out, _ = clean(df)
    assert (out["age"] >= 18).all()
    assert not out.duplicated().any()
    assert len(out) == len(df) - 2


def test_clean_special_codes_flagged_and_zeroed():
    df = make_data(100)
    df.loc[3, "NumberOfTimes90DaysLate"] = 98
    df.loc[4, "NumberOfTime30-59DaysPastDueNotWorse"] = 96
    out, _ = clean(df)
    assert out.loc[3, "mora_codigo_especial"] == 1 and out.loc[4, "mora_codigo_especial"] == 1
    assert out["mora_codigo_especial"].sum() == 2
    assert (out[MORA_COLS] < 96).all().all()


def test_clean_leaves_no_nulls_and_flags_missing_income():
    df = make_data(500)
    n_missing = int(df["MonthlyIncome"].isna().sum())
    out, _ = clean(df)
    assert out[["MonthlyIncome", "NumberOfDependents"]].isna().sum().sum() == 0
    assert out["income_missing"].sum() >= n_missing - 5   # los duplicados pueden restar alguno


def test_clean_reuses_train_stats_on_test():
    train, test = make_data(400, 1), make_data(400, 2)
    _, stats = clean(train)
    test.loc[test.index[:5], "MonthlyIncome"] = np.nan
    out, stats2 = clean(test, stats)
    assert stats2 is stats
    assert (out.loc[test.index[:5], "MonthlyIncome"] == stats["income_median"]).all()


# ---------------- split y WoE ----------------
def test_split_is_stratified_and_reproducible():
    df = make_data(4000)
    a1, b1 = split_data(df)
    a2, _ = split_data(df)
    assert abs(a1[TARGET].mean() - b1[TARGET].mean()) < 0.01
    assert a1.index.equals(a2.index)


def test_woe_direction_and_monotonic_bins():
    tr, _ = clean(make_data(6000))
    spec = fit_woe(tr, ["RevolvingUtilizationOfUnsecuredLines", "NumberOfTimes90DaysLate"])
    for f, s in spec.items():
        t = s["table"]
        assert is_monotonic(t) and t["iv"].sum() > MIN_IV
        assert t["woe"].iloc[0] * t["woe"].iloc[-1] < 0   # extremos con signo opuesto
    # más utilización => más riesgo => WoE menor
    assert spec["RevolvingUtilizationOfUnsecuredLines"]["table"]["woe"].iloc[0] > \
           spec["RevolvingUtilizationOfUnsecuredLines"]["table"]["woe"].iloc[-1]


def test_transform_woe_handles_unseen_extremes():
    tr, _ = clean(make_data(3000))
    spec = fit_woe(tr, ["age", "NumberOfTimes90DaysLate"])
    extra = tr.head(3).copy()
    extra["age"] = [18, 110, 55]
    extra["NumberOfTimes90DaysLate"] = [0, 19, 1000]
    assert not transform_woe(extra, spec).isna().any().any()


# ---------------- scorecard ----------------
def test_scaling_pdo_doubles_odds():
    factor, offset = scaling(600, 50, 20)
    assert abs(offset + factor * np.log(50) - 600) < 1e-9
    assert abs(factor * np.log(100) + offset - 620) < 1e-9       # duplicar odds = +PDO


def test_model_signs_and_discrimination():
    res = pipeline_result()
    assert (res["model"].coef_[0] < 0).all()
    assert res["metrics"]["auc_test"] > 0.75
    assert 0 < res["metrics"]["ks_test"] < 1
    assert abs(res["metrics"]["auc_train"] - res["metrics"]["auc_test"]) < 0.05


def test_ks_is_perfect_for_perfect_separation_and_zero_for_constant():
    y = np.array([0, 0, 0, 1, 1, 1])
    assert ks_stat(y, np.array([.1, .1, .2, .8, .9, .9])) == 1.0
    assert ks_stat(y, np.full(6, .5)) == 0.0


def test_scores_higher_for_goods_on_average():
    res = pipeline_result()
    s, y = res["scores_test"], res["y_test"]
    assert s[y == 0].mean() > s[y == 1].mean()


# ---------------- predicción individual ----------------
def test_score_client_matches_batch_scoring():
    res = pipeline_result()
    art = load_artifacts(_CACHE["art_path"])
    raw = make_data(300, seed=5)
    clean_df, _ = clean(raw, res["stats"])
    batch = score_clients(clean_df, res["spec"], res["card"])
    cols = [c for c in raw.columns if c != TARGET]
    for idx, row in raw.iterrows():
        client = {k: (None if pd.isna(row[k]) else float(row[k])) for k in cols}
        assert score_client(art, client)["score"] == batch.loc[idx]


def test_worse_profile_gets_lower_score_and_higher_pd():
    res = pipeline_result()
    art = load_artifacts(_CACHE["art_path"])
    good = dict(RevolvingUtilizationOfUnsecuredLines=0.05, age=60,
                **{"NumberOfTime30-59DaysPastDueNotWorse": 0, "NumberOfTime60-89DaysPastDueNotWorse": 0},
                NumberOfTimes90DaysLate=0, MonthlyIncome=6000.0, NumberOfOpenCreditLinesAndLoans=8,
                NumberOfDependents=1.0, DebtRatio=0.3, NumberRealEstateLoansOrLines=1)
    bad = dict(good, RevolvingUtilizationOfUnsecuredLines=1.2, age=22, NumberOfTimes90DaysLate=3)
    g, b = score_client(art, good), score_client(art, bad)
    assert g["score"] > b["score"] and g["pd"] < b["pd"]
    assert 0 <= g["pd"] <= 1 and 0 <= b["pd"] <= 1
    assert risk_band(g["score"]) != risk_band(b["score"])


def test_unknown_income_and_dependents_are_imputed():
    res = pipeline_result()
    art = load_artifacts(_CACHE["art_path"])
    base = dict(RevolvingUtilizationOfUnsecuredLines=0.3, age=40,
                **{"NumberOfTime30-59DaysPastDueNotWorse": 0, "NumberOfTime60-89DaysPastDueNotWorse": 0},
                NumberOfTimes90DaysLate=0, NumberOfOpenCreditLinesAndLoans=5)
    assert "MonthlyIncome" in art["features"] and "NumberOfDependents" in art["features"]
    unknown = score_client(art, dict(base, MonthlyIncome=None, NumberOfDependents=None))
    median = score_client(art, dict(base, MonthlyIncome=res["stats"]["income_median"],
                                    NumberOfDependents=res["stats"]["dependents_median"]))
    assert unknown["score"] == median["score"]


def test_risk_band_thresholds():
    assert [risk_band(s) for s in (601, 600, 551, 550, 501, 500)] == \
           ["Bajo", "Medio", "Medio", "Alto", "Alto", "Muy alto"]


# ---------------- datos reales (solo si el CSV está descargado) ----------------
def test_real_data_reaches_expected_performance():
    if not RAW_REAL.exists():
        import pytest
        pytest.skip("cs-training.csv no está en data/raw/")
    raw = pd.read_csv(RAW_REAL, index_col=0)
    tmp = tempfile.mkdtemp()
    res = run_pipeline(raw, models_dir=f"{tmp}/m", reports_dir=f"{tmp}/r", save_plots=False)
    assert res["metrics"]["auc_test"] > 0.84
    assert res["metrics"]["ks_test"] > 0.50
    assert (res["model"].coef_[0] < 0).all()
    assert res["scores_test"].max() <= 616 and len(res["features"]) == 9
