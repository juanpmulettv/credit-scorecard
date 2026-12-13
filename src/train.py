"""Pipeline completo, de datos crudos a scorecard.

    python -m src.train                       # usa data/raw/cs-training.csv
    python -m src.train --data otra/ruta.csv
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from src.data import RAW_PATH, TARGET, clean, load_raw
from src.metrics import decile_table, ks_stat, plot_evaluation
from src.predict import save_artifacts
from src.scorecard import build_scorecard, score_clients
from src.woe import fit_woe, iv_summary, split_data, transform_woe

MIN_IV = 0.02  # variables con IV menor se consideran sin poder predictivo


def select_features(iv, X_all, y, min_iv=MIN_IV):
    """1) descarta IV < min_iv; 2) mientras haya coeficientes positivos, quita el mayor.
    Con WoE = ln(buenos/malos) todos los coeficientes deben ser negativos."""
    feats = iv.loc[iv["IV"] >= min_iv, "variable"].tolist()
    dropped = {v: f"IV < {min_iv}" for v in iv.loc[iv["IV"] < min_iv, "variable"]}
    while True:
        model = LogisticRegression(C=1e6, max_iter=1000).fit(X_all[feats], y)
        coef = pd.Series(model.coef_[0], index=feats)
        pos = coef[coef > 0]
        if pos.empty:
            return feats, model, dropped
        worst = pos.idxmax()
        feats.remove(worst)
        dropped[worst] = "coeficiente con signo positivo"


def run_pipeline(raw, models_dir="models", reports_dir="reports", seed=42, save_plots=True):
    models_dir, reports_dir = Path(models_dir), Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    # 1. Split ANTES de limpiar y de calcular WoE (evita fuga de información)
    tr_raw, te_raw = split_data(raw, seed=seed)
    tr, stats = clean(tr_raw)
    te, _ = clean(te_raw, stats)

    # 2. Binning y WoE solo con train
    feats_all = [c for c in tr.columns if c != TARGET]
    spec = fit_woe(tr, feats_all)
    iv = iv_summary(spec)
    X_tr_all, X_te_all = transform_woe(tr, spec), transform_woe(te, spec)

    # 3. Selección de variables y modelo
    features, model, dropped = select_features(iv, X_tr_all, tr[TARGET])
    X_tr, X_te = X_tr_all[features], X_te_all[features]
    y_tr, y_te = tr[TARGET], te[TARGET]
    p_tr, p_te = model.predict_proba(X_tr)[:, 1], model.predict_proba(X_te)[:, 1]

    # 4. Métricas
    metrics = {"auc_train": round(float(roc_auc_score(y_tr, p_tr)), 4),
               "auc_test": round(float(roc_auc_score(y_te, p_te)), 4),
               "ks_train": round(ks_stat(y_tr, p_tr), 4),
               "ks_test": round(ks_stat(y_te, p_te), 4),
               "n_train": int(len(tr)), "n_test": int(len(te)),
               "tasa_impago_train": round(float(y_tr.mean()), 4)}

    # 5. Scorecard y artefactos
    card = build_scorecard(spec, model, features)
    scores_te = score_clients(te, spec, card)
    art = save_artifacts(models_dir / "scorecard.json", spec, model, features, stats, card, metrics=metrics)

    iv.to_csv(reports_dir / "iv_summary.csv", index=False)
    card.drop(columns="bin_idx").to_csv(reports_dir / "scorecard_table.csv", index=False)
    decile_table(y_te, p_te).to_csv(reports_dir / "deciles_test.csv")
    if save_plots:
        plot_evaluation(y_tr, p_tr, y_te, p_te, path=reports_dir / "evaluation.png")

    return {"metrics": metrics, "features": features, "dropped": dropped, "iv": iv, "card": card,
            "model": model, "spec": spec, "stats": stats, "artifacts": art,
            "scores_test": scores_te, "p_test": p_te, "y_test": y_te}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(RAW_PATH))
    ap.add_argument("--models-dir", default="models")
    ap.add_argument("--reports-dir", default="reports")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    if not Path(a.data).exists():
        raise SystemExit(f"No encuentro {a.data}. Descarga cs-training.csv de Kaggle "
                         "(competencia 'Give Me Some Credit') y colócalo en data/raw/.")
    res = run_pipeline(load_raw(Path(a.data)), a.models_dir, a.reports_dir, a.seed)

    print("\n== IV por variable ==")
    print(res["iv"].round(4).to_string(index=False))
    print("\n== Variables descartadas ==")
    for v, why in res["dropped"].items():
        print(f"  {v}: {why}")
    print("\n== Variables del modelo ==", res["features"])
    print("\n== Métricas ==")
    for k, v in res["metrics"].items():
        print(f"  {k}: {v}")
    s = res["scores_test"]
    print(f"\nPuntaje test: min {s.min():.0f} | mediana {s.median():.0f} | max {s.max():.0f}")
    print(f"Artefacto: {Path(a.models_dir) / 'scorecard.json'} | reportes en {a.reports_dir}/")


if __name__ == "__main__":
    main()
