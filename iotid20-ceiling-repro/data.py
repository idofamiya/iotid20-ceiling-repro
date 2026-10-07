"""Loading, cleaning and splitting IoTID20 as far as the paper specifies."""
import json
import os
import re
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from config import SELECTED_FEATURES, LABEL_COLS


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def _cache_path(csv_path: str) -> str:
    return os.path.splitext(csv_path)[0] + "_clean51.pkl"


def load_clean(csv_path: str, report: dict | None = None) -> pd.DataFrame:
    """Read the IoTID20 CSV and clean it as in paper Fig. 2. Cached to a .pkl next to the CSV."""
    rep = report if report is not None else {}
    cache = _cache_path(csv_path)
    if os.path.exists(cache) and os.path.getmtime(cache) >= os.path.getmtime(csv_path):
        df = pd.read_pickle(cache)
        try:
            with open(cache + ".json") as f:
                rep.update(json.load(f))
        except OSError:
            pass
        return df

    raw = pd.read_csv(csv_path, low_memory=False)
    rep["raw_rows"], rep["raw_cols"] = int(raw.shape[0]), int(raw.shape[1])
    lookup = {_norm(c): c for c in raw.columns}

    missing = [f for f in SELECTED_FEATURES if _norm(f) not in lookup]
    if missing:
        print(f"WARNING: {len(missing)} Fig. 6 features not found in the CSV and skipped: {missing}")
    feats = [f for f in SELECTED_FEATURES if _norm(f) in lookup]
    lab = {}
    for k, v in LABEL_COLS.items():
        if _norm(v) not in lookup:
            raise KeyError(f"Label column '{v}' not found. CSV columns are: {list(raw.columns)}")
        lab[k] = lookup[_norm(v)]

    df = raw[[lookup[_norm(f)] for f in feats] + list(lab.values())].copy()
    df.columns = feats + list(lab.keys())
    del raw
    for c in feats:                                       # "object" -> float (paper)
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan).dropna()  # paper Fig. 2: 625,783 -> 625,415
    df = df.reset_index(drop=True)
    for k in lab:
        df[k] = df[k].astype(str).str.strip()

    rep["clean_rows"] = int(df.shape[0])
    rep["n_features_used"] = len(feats)
    rep["missing_features"] = missing
    rep["duplicate_rows_after_clean"] = int(df.duplicated().sum())
    rep["duplicate_feature_vectors_after_clean"] = int(df[feats].duplicated().sum())
    for k in lab:
        rep[f"counts_{k}"] = {str(a): int(b) for a, b in df[k].value_counts().items()}
    try:
        df.to_pickle(cache)
        with open(cache + ".json", "w") as f:
            json.dump(rep, f, indent=1)
    except OSError as e:
        print(f"(could not write cache {cache}: {e})")
    return df


def load_iotid20(csv_path: str, frac: float = 1.0, seed: int = 42, report: dict | None = None):
    """Return X (n x 51) and the three label arrays.

    frac < 1 draws a stratified (by Sub_Cat) subsample of the *real* rows so CPU runs stay
    tractable; it is applied before any oversampling/splitting in both protocols.
    """
    rep = report if report is not None else {}
    df = load_clean(csv_path, rep)
    feats = [c for c in SELECTED_FEATURES if c in df.columns]
    if frac < 1.0:
        df, _ = train_test_split(df, train_size=frac, stratify=df["subtype"], random_state=seed)
        rep["subsample_rows"] = int(df.shape[0])
    X = df[feats].to_numpy(dtype=np.float64)
    labels = {k: df[k].to_numpy() for k in LABEL_COLS}
    return X, labels


def encode(y_str: np.ndarray, task: str):
    """Binary: Normal->0, attack->1 (paper). Multiclass: sorted class names -> ints."""
    if task == "binary":
        classes = np.array(["Normal", "Anomaly"])
        return (y_str != "Normal").astype(np.int64), classes
    classes = np.array(sorted(set(y_str)))
    idx = {c: i for i, c in enumerate(classes)}
    return np.array([idx[c] for c in y_str], dtype=np.int64), classes


def split_80_10_10(X, y, seed):
    """Paper Table 1 is an 80/10/10 train/val/test split (its text says 80/20)."""
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
    X_va, X_te, y_va, y_te = train_test_split(X_tmp, y_tmp, test_size=0.5, stratify=y_tmp,
                                              random_state=seed)
    return X_tr, X_va, X_te, y_tr, y_va, y_te
