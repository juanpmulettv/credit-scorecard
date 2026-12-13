"""Guardado de artefactos y predicción para un cliente individual."""
import json
from pathlib import Path

import numpy as np

from src.data import MORA_COLS

ARTIFACT_PATH = Path("models/scorecard.json")


def save_artifacts(path, spec, model, features, stats, card,
                   base_score=600, base_odds=50, pdo=20, metrics=None):
    """Guarda todo lo necesario para puntuar clientes nuevos en un JSON portable."""
    bins = {}
    for f in features:
        g = card[card["variable"] == f].sort_values("bin_idx")
        bins[f] = {
            "edges": [float(e) for e in spec[f]["edges"]],
            "tramos": g["tramo"].tolist(),
            "woe": g["woe"].astype(float).tolist(),
            "puntos": g["puntos"].astype(int).tolist(),
            "tasa_impago": g["tasa_impago"].astype(float).tolist(),
            "n": g["n"].astype(int).tolist(),
        }
    art = {
        "features": list(features),
        "intercept": float(model.intercept_[0]),
        "coef": {f: float(c) for f, c in zip(features, model.coef_[0])},
        "stats": stats,
        "scaling": {"base_score": base_score, "base_odds": base_odds, "pdo": pdo},
        "metrics": metrics or {},
        "bins": bins,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(art, indent=1))  # inf se guarda como Infinity (Python lo lee bien)
    return art


def load_artifacts(path=ARTIFACT_PATH):
    return json.loads(Path(path).read_text())


def score_client(art, client):
    """Puntaje y PD de un cliente.

    `client` es un dict con las variables crudas. MonthlyIncome y NumberOfDependents
    pueden ser None (desconocidos): se imputan con la mediana de entrenamiento,
    igual que en `clean`.
    """
    st = art["stats"]
    c = dict(client)

    # Mismas reglas que clean()
    c["mora_codigo_especial"] = int(any((c.get(m) or 0) >= 96 for m in MORA_COLS))
    for m in MORA_COLS:
        if (c.get(m) or 0) >= 96:
            c[m] = 0
    if c.get("MonthlyIncome") is None:
        c["MonthlyIncome"] = st["income_median"]
    if c.get("NumberOfDependents") is None:
        c["NumberOfDependents"] = st["dependents_median"]
    c["RevolvingUtilizationOfUnsecuredLines"] = min(
        c["RevolvingUtilizationOfUnsecuredLines"], st["util_p99"])

    detalle, logit, score = [], art["intercept"], 0
    for f in art["features"]:
        b = art["bins"][f]
        cuts = np.array(b["edges"][1:-1])
        i = int(np.searchsorted(cuts, c[f], side="left"))  # tramos (a, b]
        logit += art["coef"][f] * b["woe"][i]
        score += b["puntos"][i]
        detalle.append({"variable": f, "valor": c[f], "tramo": b["tramos"][i],
                        "tasa_impago_tramo": b["tasa_impago"][i],
                        "puntos": b["puntos"][i], "mejor_tramo": max(b["puntos"])})
    pd_ = 1 / (1 + np.exp(-logit))
    return {"score": int(score), "pd": float(pd_), "detalle": detalle}


def risk_band(score):
    """Bandas según el análisis de test (impago real: <1%, ~4%, ~22%, >50%)."""
    if score > 600:
        return "Bajo"
    if score > 550:
        return "Medio"
    if score > 500:
        return "Alto"
    return "Muy alto"
