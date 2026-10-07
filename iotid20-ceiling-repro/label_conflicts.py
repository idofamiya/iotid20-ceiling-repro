"""How much of IoTID20 is label-ambiguous in the 51-feature space?

    python label_conflicts.py

For each task it groups the cleaned rows by their exact 51-feature vector and reports:
  * rows that sit in a vector carrying more than one label (no model can separate these);
  * the accuracy CEILING: predict each vector's majority label -> best possible accuracy on
    the real (imbalanced) data, for ANY model using these 51 features;
  * the balanced-accuracy ceiling: the same, with every class weighted equally. This is the
    ceiling that matters for the paper's balanced (oversampled) test sets;
  * which label pairs share feature vectors most often.
Takes ~1 minute (uses the cached clean data). Writes summary/label_conflicts.json.
"""
import json, os
from collections import Counter
from itertools import combinations
import numpy as np
import pandas as pd

from config import DEFAULT_CSV, SELECTED_FEATURES, PAPER_TARGETS
from data import load_clean


def main():
    df = load_clean(DEFAULT_CSV)
    feats = [c for c in SELECTED_FEATURES if c in df.columns]
    h = pd.util.hash_pandas_object(df[feats].astype("float64"), index=False).to_numpy()
    out = {"rows": int(len(df)), "unique_vectors": int(len(np.unique(h)))}
    print(f"rows {out['rows']:,}   unique 51-feature vectors {out['unique_vectors']:,}\n")
    for task in ("binary", "type", "subtype"):
        y = df[task].to_numpy()
        if task == "binary":
            y = np.where(y == "Normal", "Normal", "Anomaly")
        d = pd.DataFrame({"h": h, "y": y})
        tab = d.groupby(["h", "y"]).size().unstack(fill_value=0)      # vectors x labels
        n_lab = (tab > 0).sum(axis=1)
        conf = tab[n_lab > 1]
        acc_ceiling = tab.max(axis=1).sum() / len(d)
        w = 1.0 / tab.sum(axis=0)                                           # equal weight per class
        bal_ceiling = (tab * w).max(axis=1).sum() / len(tab.columns)
        pairs = Counter()
        for _, row in conf.iterrows():
            labs = [c for c in tab.columns if row[c] > 0]
            for a, b in combinations(sorted(labs), 2):
                pairs[(a, b)] += int(row[a] + row[b])
        res = {
            "conflicting_vectors": int(len(conf)),
            "rows_in_conflicting_vectors": int(conf.values.sum()),
            "rows_in_conflicting_vectors_pct": round(100 * conf.values.sum() / len(d), 2),
            "accuracy_ceiling_pct": round(100 * acc_ceiling, 2),
            "balanced_accuracy_ceiling_pct": round(100 * bal_ceiling, 2),
            "paper_reported_accuracy_pct": PAPER_TARGETS[task]["accuracy"],
            "per_class_rows_in_conflicts_pct": {c: round(float(100 * conf[c].sum() / tab[c].sum()), 1)
                                                for c in tab.columns},
            "top_shared_label_pairs_rows": {f"{a} | {b}": n for (a, b), n in pairs.most_common(8)},
        }
        out[task] = res
        print(f"== {task}")
        print(f"   rows in label-conflicting vectors : {res['rows_in_conflicting_vectors']:,} "
              f"({res['rows_in_conflicting_vectors_pct']}%) across {res['conflicting_vectors']:,} vectors")
        print(f"   accuracy ceiling (real data)      : {res['accuracy_ceiling_pct']}%")
        print(f"   balanced-accuracy ceiling         : {res['balanced_accuracy_ceiling_pct']}%   "
              f"(paper reports {res['paper_reported_accuracy_pct']}% on a balanced test set)")
        print(f"   % of each class in conflicts      : {res['per_class_rows_in_conflicts_pct']}")
        print(f"   label pairs sharing vectors (rows): {res['top_shared_label_pairs_rows']}\n")
    os.makedirs("summary", exist_ok=True)
    with open(os.path.join("summary", "label_conflicts.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("Wrote summary/label_conflicts.json")


if __name__ == "__main__":
    main()
