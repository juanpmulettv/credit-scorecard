"""Binning, WoE e IV."""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

TARGET = "SeriousDlqin2yrs"


def split_data(df, test_size=0.3, seed=42):
    return train_test_split(df, test_size=test_size, stratify=df[TARGET], random_state=seed)


def _tree_edges(x, y, k, min_leaf):
    tree = DecisionTreeClassifier(max_leaf_nodes=k, min_samples_leaf=min_leaf, random_state=0)
    tree.fit(x.to_numpy().reshape(-1, 1), y)
    cuts = np.sort(tree.tree_.threshold[tree.tree_.feature >= 0])
    return [-np.inf, *cuts.tolist(), np.inf]


def fit_bin_edges(x, y, max_bins=6, min_leaf=0.002, monotonic=True):
    for k in range(max_bins, 1, -1):
        edges = _tree_edges(x, y, k, min_leaf)
        if not monotonic or is_monotonic(woe_table(x, y, edges)):
            return edges
    return edges


def woe_table(x, y, edges, eps=0.5):
    bins = pd.cut(x, bins=edges, include_lowest=True)
    g = pd.DataFrame({"bin": bins, "y": y.to_numpy()}).groupby("bin", observed=True)["y"].agg(["count", "sum"])
    g.columns = ["n", "malos"]
    g["buenos"] = g["n"] - g["malos"]
    g["tasa_impago"] = g["malos"] / g["n"]
    dist_b = (g["malos"] + eps) / (g["malos"].sum() + eps * len(g))
    dist_g = (g["buenos"] + eps) / (g["buenos"].sum() + eps * len(g))
    g["woe"] = np.log(dist_g / dist_b)
    g["iv"] = (dist_g - dist_b) * g["woe"]
    return g.reset_index()


def is_monotonic(tbl):
    d = np.diff(tbl["woe"].to_numpy())
    return bool((d >= 0).all() or (d <= 0).all())


def fit_woe(train, features, max_bins=6):
    spec = {}
    for f in features:
        if train[f].nunique() <= 2:
            edges = [-np.inf, 0.5, np.inf]
        else:
            edges = fit_bin_edges(train[f], train[TARGET], max_bins=max_bins)
        spec[f] = {"edges": edges, "table": woe_table(train[f], train[TARGET], edges)}
    return spec


def transform_woe(df, spec):
    out = pd.DataFrame(index=df.index)
    for f, s in spec.items():
        bins = pd.cut(df[f], bins=s["edges"], include_lowest=True)
        mapping = dict(zip(s["table"]["bin"], s["table"]["woe"]))
        out[f] = bins.map(mapping).astype(float)
    return out


def iv_summary(spec):
    """IV por variable, nº de tramos y si el WoE es monótono."""
    out = pd.DataFrame({"variable": list(spec),
                        "IV": [s["table"]["iv"].sum() for s in spec.values()],
                        "n_bins": [len(s["table"]) for s in spec.values()],
                        "monotono": [is_monotonic(s["table"]) for s in spec.values()]})
    return out.sort_values("IV", ascending=False).reset_index(drop=True)
