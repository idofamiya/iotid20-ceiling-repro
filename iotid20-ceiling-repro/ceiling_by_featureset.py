"""Is the label-ambiguity ceiling a property of the paper's 51 features, or of IoTID20 itself?

    python ceiling_by_featureset.py          (reads data/IoT Network Intrusion Dataset.csv, ~2 min)

For each feature set it groups rows by their exact feature vector and reports the best accuracy
ANY classifier could reach on the real data (predict each vector's majority label), plus the
balanced-accuracy ceiling (every class weighted equally, as in an oversampled/balanced test).

Feature sets:
  paper51        the 51 features of Qaddos et al. Fig. 6
  all_flow       every CICFlowMeter flow statistic (no IPs, ports, protocol, timestamp, flow id)
  flow+ports     all_flow + Src_Port, Dst_Port, Protocol
  flow+ids       flow+ports + Src_IP, Dst_IP   (identifiers: a model using these learns hosts,
                 not attacks, so a high ceiling here is a warning sign, not a result)
Writes summary/ceiling_by_featureset.json
"""
import json, os, re
import numpy as np
import pandas as pd

from config import DEFAULT_CSV, SELECTED_FEATURES, PAPER_TARGETS

ID_COLS = ["Flow_ID", "Src_IP", "Src_Port", "Dst_IP", "Dst_Port", "Protocol", "Timestamp"]
LABELS = ["Label", "Cat", "Sub_Cat"]


def norm(c):
    return re.sub(r"[^a-z0-9]", "", str(c).lower())


def ceilings(keys: pd.DataFrame, y: np.ndarray):
    h = pd.util.hash_pandas_object(keys, index=False).to_numpy()
    tab = pd.DataFrame({"h": h, "y": y}).groupby(["h", "y"]).size().unstack(fill_value=0)
    conf = tab[(tab > 0).sum(axis=1) > 1]
    acc = tab.max(axis=1).sum() / len(y)
    bal = (tab * (1.0 / tab.sum(axis=0))).max(axis=1).sum() / tab.shape[1]
    return dict(unique_vectors=int(len(tab)),
                rows_in_conflicting_vectors_pct=round(float(100 * conf.values.sum() / len(y)), 2),
                accuracy_ceiling_pct=round(float(100 * acc), 2),
                balanced_accuracy_ceiling_pct=round(float(100 * bal), 2))


def main():
    raw = pd.read_csv(DEFAULT_CSV, low_memory=False)
    look = {norm(c): c for c in raw.columns}
    col = lambda name: look.get(norm(name))
    labels = {k: col(k) for k in LABELS}
    ids = [col(c) for c in ID_COLS if col(c)]
    flow = [c for c in raw.columns if c not in ids and c not in labels.values()]
    for c in flow:
        raw[c] = pd.to_numeric(raw[c], errors="coerce")
    flow = [c for c in flow if raw[c].notna().any()]
    raw[flow] = raw[flow].replace([np.inf, -np.inf], np.nan)
    p51 = [col(f) for f in SELECTED_FEATURES if col(f)]
    df = raw.dropna(subset=p51).copy()                     # same cleaning as the main pipeline
    n_nan_other = int(df[flow].isna().any(axis=1).sum())
    df[flow] = df[flow].fillna(-1.0)                       # keep rows; mark missing explicitly

    sets = {"paper51": p51, "all_flow": flow}
    ports = [c for c in (col("Src_Port"), col("Dst_Port"), col("Protocol")) if c]
    if ports:
        sets["flow+ports"] = flow + ports
    ips = [c for c in (col("Src_IP"), col("Dst_IP")) if c]
    if ips:
        sets["flow+ids"] = flow + ports + ips

    out = {"rows": int(len(df)), "n_all_flow_features": len(flow),
           "rows_with_nan_in_other_flow_cols_filled": n_nan_other, "feature_sets": {}}
    print(f"rows {len(df):,}   all_flow features: {len(flow)}   "
          f"(rows with NaN outside the 51, filled with -1: {n_nan_other})\n")
    print(f"{'feature set':<12} {'task':<8} {'unique vec':>10} {'% rows ambiguous':>17} "
          f"{'acc ceiling':>12} {'bal-acc ceiling':>16} {'paper acc':>10}")
    for name, cols in sets.items():
        out["feature_sets"][name] = {"n_features": len(cols)}
        for task, lab in (("binary", "Label"), ("type", "Cat"), ("subtype", "Sub_Cat")):
            y = df[labels[lab]].astype(str).str.strip().to_numpy()
            if task == "binary":
                y = np.where(y == "Normal", "Normal", "Anomaly")
            r = ceilings(df[cols], y)
            out["feature_sets"][name][task] = r
            print(f"{name:<12} {task:<8} {r['unique_vectors']:>10,} {r['rows_in_conflicting_vectors_pct']:>16}% "
                  f"{r['accuracy_ceiling_pct']:>11}% {r['balanced_accuracy_ceiling_pct']:>15}% "
                  f"{PAPER_TARGETS[task]['accuracy']:>9}%")
    os.makedirs("summary", exist_ok=True)
    with open(os.path.join("summary", "ceiling_by_featureset.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("\nWrote summary/ceiling_by_featureset.json")


if __name__ == "__main__":
    main()
