"""Conversión del modelo logístico en una tabla de puntajes."""
import numpy as np
import pandas as pd


def scaling(base_score=600, base_odds=50, pdo=20):
    factor = pdo / np.log(2)
    offset = base_score - factor * np.log(base_odds)
    return factor, offset


def interval_label(iv):
    lo = "-inf" if np.isneginf(iv.left) else f"{iv.left:,.2f}"
    hi = "inf" if np.isposinf(iv.right) else f"{iv.right:,.2f}"
    return f"({lo}, {hi}]"


def build_scorecard(spec, model, features, base_score=600, base_odds=50, pdo=20):
    factor, offset = scaling(base_score, base_odds, pdo)
    n = len(features)
    b0 = float(model.intercept_[0])
    rows = []
    for f, coef in zip(features, model.coef_[0]):
        t = spec[f]["table"]
        for i, r in t.iterrows():
            pts = offset / n - factor * (coef * r["woe"] + b0 / n)
            rows.append({"variable": f, "bin_idx": i, "tramo": interval_label(r["bin"]),
                         "n": r["n"], "tasa_impago": r["tasa_impago"], "woe": r["woe"],
                         "puntos": int(round(pts))})
    return pd.DataFrame(rows)


def score_clients(df, spec, card):
    total = pd.Series(0, index=df.index, dtype=float)
    for f, g in card.groupby("variable"):
        idx = pd.cut(df[f], bins=spec[f]["edges"], include_lowest=True, labels=False)
        total += idx.map(dict(zip(g["bin_idx"], g["puntos"]))).astype(float)
    return total
