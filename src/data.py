"""Carga y limpieza de Give Me Some Credit."""
from pathlib import Path
import pandas as pd

TARGET = "SeriousDlqin2yrs"
MORA_COLS = ["NumberOfTime30-59DaysPastDueNotWorse",
             "NumberOfTime60-89DaysPastDueNotWorse",
             "NumberOfTimes90DaysLate"]
RAW_PATH = Path("data/raw/cs-training.csv")


def load_raw(path: Path = RAW_PATH) -> pd.DataFrame:
    return pd.read_csv(path, index_col=0)


def clean(df, stats=None):
    df = df.copy()
    if stats is None:
        df = df.drop_duplicates()
        df = df[df["age"] >= 18]
        stats = {"income_median": float(df["MonthlyIncome"].median()),
                 "dependents_median": float(df["NumberOfDependents"].median()),
                 "util_p99": float(df["RevolvingUtilizationOfUnsecuredLines"].quantile(0.99))}
    df["mora_codigo_especial"] = (df[MORA_COLS] >= 96).any(axis=1).astype(int)
    for c in MORA_COLS:
        df.loc[df[c] >= 96, c] = 0
    df["income_missing"] = df["MonthlyIncome"].isna().astype(int)
    df["MonthlyIncome"] = df["MonthlyIncome"].fillna(stats["income_median"])
    df["NumberOfDependents"] = df["NumberOfDependents"].fillna(stats["dependents_median"])
    df["RevolvingUtilizationOfUnsecuredLines"] = df["RevolvingUtilizationOfUnsecuredLines"].clip(upper=stats["util_p99"])
    return df, stats
