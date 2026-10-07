"""Step 0: check the IoTID20 CSV against the counts reported in Qaddos et al. (Figs. 2-3).

    python check_dataset.py          (looks for data/IoT Network Intrusion Dataset.csv)

Takes ~1 minute. Also writes the cleaned cache used by every later run, and dataset_check.json.
"""
import argparse, json
from data import load_clean
from config import DEFAULT_CSV

PAPER = {
    "raw_rows": 625783, "clean_rows": 625415,
    "binary": {"Normal": 40073, "Anomaly": 585710},
    "type": {"Mirai": 415677, "Scan": 75265, "DoS": 59391, "MITM ARP Spoofing": 35377, "Normal": 40073},
    "subtype_note": "Fig. 3: AckFlooding 55,124; HostBruteForce 121,181; HTTPFlooding 55,818; "
                    "UDPFlooding 183,554; HostPort 22,192; OSPort 53,073; SynFlooding 59,391; "
                    "ARP Spoofing 35,377 (Mirai 415,677 and balanced type count 415,309 imply "
                    "the paper's Fig. 3 counts are pre-cleaning).",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=DEFAULT_CSV)
    a = ap.parse_args()
    rep = {}
    df = load_clean(a.csv, rep)
    print(f"raw rows   : {rep.get('raw_rows')}  (paper 625,783)   columns: {rep.get('raw_cols')}")
    print(f"clean rows : {rep['clean_rows']}  (paper 625,415)")
    print(f"features   : {rep['n_features_used']} of 51   missing: {rep['missing_features']}")
    print(f"duplicate rows after cleaning           : {rep['duplicate_rows_after_clean']}")
    print(f"duplicate feature vectors after cleaning: {rep['duplicate_feature_vectors_after_clean']}")
    for k in ("binary", "type", "subtype"):
        print(f"\n{k} counts (cleaned):")
        for c, n in rep[f"counts_{k}"].items():
            print(f"   {c:<28s} {n:>8d}")
    print("\nPaper reference:", json.dumps(PAPER, indent=1))
    with open("dataset_check.json", "w") as f:
        json.dump({"ours": rep, "paper": PAPER}, f, indent=1)
    print("\nWrote dataset_check.json")


if __name__ == "__main__":
    main()
