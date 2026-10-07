"""Collect results/*.json into tables.

    python summarize.py

Writes:
  summary/all_runs.csv            one row per experiment
  summary/A_vs_B.csv / .md        Protocols A / B / C / D side by side (mean +- std over seeds) and the gaps
  summary/per_class_recall.csv    per-class recall for every run (where leakage hides)
"""
import glob, json, os
import pandas as pd

KEYS = ["accuracy", "balanced_accuracy", "macro_f1", "precision", "recall", "f1", "mcc"]


def main(results="results", out="summary"):
    rows, pcr = [], []
    for fn in sorted(glob.glob(os.path.join(results, "*.json"))):
        r = json.load(open(fn))
        t = r["test"]
        row = {k: r.get(k) for k in ("task", "protocol", "model", "oversampler", "frac", "seed")}
        row.update({k: t[k] for k in KEYS})
        row.update(test_synthetic_fraction=r.get("test_synthetic_fraction"),
                   test_copy_in_train=r.get("test_exact_copy_in_train_fraction"),
                   n_train=r.get("n_train"), n_test=r.get("n_test"), n_params=r.get("n_params"),
                   train_minutes=round(r.get("train_seconds", 0) / 60, 2),
                   latency_ms_single=r.get("latency_ms_single_sample_median"),
                   infer_ms_per_sample_batched=r.get("inference_ms_per_sample_batched"))
        rows.append(row)
        for c, v in t["per_class_recall"].items():
            pcr.append({**{k: row[k] for k in ("task", "protocol", "model", "oversampler", "frac", "seed")},
                        "class": c, "recall": v, "n_test": t["test_class_counts"][c]})
    if not rows:
        print("No results yet."); return
    os.makedirs(out, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "all_runs.csv"), index=False)
    pd.DataFrame(pcr).to_csv(os.path.join(out, "per_class_recall.csv"), index=False)

    g = ["task", "model", "oversampler", "frac"]
    recs = []
    for key, sub in df.groupby(g):
        rec = dict(zip(g, key))
        for p in ("A", "B", "C", "D"):
            sp = sub[sub.protocol == p]
            if len(sp) == 0:
                continue
            rec[f"seeds_{p}"] = len(sp)
            rec[f"copy_in_train_{p}"] = round(sp["test_copy_in_train"].mean(), 3)
            for m in ("accuracy", "macro_f1", "balanced_accuracy", "mcc"):
                rec[f"{m}_{p}"] = round(sp[m].mean(), 4)
                if len(sp) > 1:
                    rec[f"{m}_{p}_std"] = round(sp[m].std(), 4)
        for m in ("accuracy", "macro_f1", "mcc"):
            if f"{m}_A" in rec and f"{m}_B" in rec:
                rec[f"{m}_gap_A-B"] = round(rec[f"{m}_A"] - rec[f"{m}_B"], 4)
            if f"{m}_B" in rec and f"{m}_C" in rec:
                rec[f"{m}_gap_B-C"] = round(rec[f"{m}_B"] - rec[f"{m}_C"], 4)
            if f"{m}_B" in rec and f"{m}_D" in rec:
                rec[f"{m}_gap_B-D"] = round(rec[f"{m}_B"] - rec[f"{m}_D"], 4)
        recs.append(rec)
    gap = pd.DataFrame(recs)
    gap.to_csv(os.path.join(out, "A_vs_B.csv"), index=False)
    want = g + [c for p in "ABCD" for c in (f"accuracy_{p}", f"macro_f1_{p}", f"mcc_{p}", f"copy_in_train_{p}")]
    want += ["macro_f1_gap_A-B", "macro_f1_gap_B-D"]
    cols = [c for c in want if c in gap.columns]
    with open(os.path.join(out, "A_vs_B.md"), "w") as f:
        try:
            f.write(gap[cols].to_markdown(index=False))
        except ImportError:
            f.write(gap[cols].to_string(index=False))
    pd.set_option("display.width", 250)
    print(gap[cols].to_string(index=False))
    print(f"\nWrote {out}/all_runs.csv, {out}/A_vs_B.csv, {out}/per_class_recall.csv")


if __name__ == "__main__":
    main()
