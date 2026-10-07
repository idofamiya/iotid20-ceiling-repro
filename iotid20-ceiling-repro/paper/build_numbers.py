"""Aggregate ../results/*.json into numbers.json (mean and std over seeds) for the table and figure scripts.

    cd paper && python build_numbers.py && python gen_tables.py && python make_figures.py
"""
import collections
import glob
import json
import shutil
import statistics as st

R = collections.defaultdict(list)
for fn in sorted(glob.glob("../results/*.json")):
    r = json.load(open(fn))
    t = r["test"]
    R[(r["task"], r["protocol"], r["model"])].append(dict(
        seed=r["seed"], acc=t["accuracy"], mf1=t["macro_f1"], mcc=t["mcc"], bal=t["balanced_accuracy"],
        synth=r["test_synthetic_fraction"], copy=r.get("test_exact_copy_in_train_fraction"),
        ntr=r["n_train"], nte=r["n_test"], train_min=r.get("train_seconds", 0) / 60,
        params=r.get("n_params"), pcr=t["per_class_recall"], cm=t["confusion_matrix"], classes=r["classes"]))

out = {}
for k, v in R.items():
    d = {"n": len(v)}
    for m in ("acc", "mf1", "mcc", "bal", "synth", "copy", "train_min"):
        xs = [x[m] for x in v if x[m] is not None]
        d[m] = (round(st.mean(xs), 4), round(st.stdev(xs), 4) if len(xs) > 1 else None)
    first = sorted(v, key=lambda x: x["seed"])[0]
    d.update(ntr=first["ntr"], nte=first["nte"], params=first["params"], pcr_s42=first["pcr"],
             cm_s42=first["cm"], classes=first["classes"])
    out["|".join(k)] = d
json.dump(out, open("numbers.json", "w"), indent=1)
shutil.copy("../summary/ceiling_by_featureset.json", "ceiling_by_featureset.json")
print(f"numbers.json: {len(out)} task/protocol/model groups")
