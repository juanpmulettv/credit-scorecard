"""Métricas de evaluación: AUC, KS, deciles y gráficos."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score, roc_curve


def ks_stat(y, p):
    """KS = máxima separación entre las distribuciones de score de malos y buenos.
    Usa ks_2samp, que maneja bien los empates (muchos clientes comparten probabilidad)."""
    y, p = np.asarray(y), np.asarray(p)
    return float(ks_2samp(p[y == 1], p[y == 0]).statistic)


def ks_curve(y, p):
    d = pd.DataFrame({"y": np.asarray(y), "p": p}).sort_values("p", ascending=False).reset_index(drop=True)
    cum_bad = (d["y"] == 1).cumsum() / (d["y"] == 1).sum()
    cum_good = (d["y"] == 0).cumsum() / (d["y"] == 0).sum()
    pct = (np.arange(len(d)) + 1) / len(d)
    return pct, cum_bad.to_numpy(), cum_good.to_numpy()


def decile_table(y, p, n=10):
    d = pd.DataFrame({"y": np.asarray(y), "p": p})
    d["decil"] = pd.qcut(d["p"].rank(method="first", ascending=False), n, labels=range(1, n + 1))
    t = d.groupby("decil", observed=True).agg(clientes=("y", "size"), malos=("y", "sum"),
                                              pd_predicha=("p", "mean"), tasa_real=("y", "mean"))
    t["pct_malos_acum"] = t["malos"].cumsum() / t["malos"].sum()
    return t


def plot_evaluation(y_tr, p_tr, y_te, p_te, path=None, show=False):
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    for y, p, name in [(y_tr, p_tr, "Train"), (y_te, p_te, "Test")]:
        fpr, tpr, _ = roc_curve(y, p)
        ax[0].plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y, p):.3f})")
    ax[0].plot([0, 1], [0, 1], "k--", lw=0.8)
    ax[0].set(title="Curva ROC", xlabel="Falsos positivos", ylabel="Verdaderos positivos")
    ax[0].legend()

    pct, cb, cg = ks_curve(y_te, p_te)
    i = np.argmax(np.abs(cb - cg))
    ax[1].plot(pct, cb, label="Malos acumulados")
    ax[1].plot(pct, cg, label="Buenos acumulados")
    ax[1].vlines(pct[i], cg[i], cb[i], colors="r", linestyles="--", label=f"KS={ks_stat(y_te, p_te):.3f}")
    ax[1].set(title="KS (test)", xlabel="% clientes (de mayor a menor riesgo)")
    ax[1].legend()

    t = decile_table(y_te, p_te)
    ax[2].plot(t["pd_predicha"], t["tasa_real"], "o-", label="Deciles")
    m = max(t["pd_predicha"].max(), t["tasa_real"].max())
    ax[2].plot([0, m], [0, m], "k--", lw=0.8, label="Calibración perfecta")
    ax[2].set(title="Calibración por deciles (test)", xlabel="PD predicha", ylabel="Tasa real")
    ax[2].legend()

    plt.tight_layout()
    if path:
        plt.savefig(path, dpi=120)
    if show:
        plt.show()
    plt.close(fig)
