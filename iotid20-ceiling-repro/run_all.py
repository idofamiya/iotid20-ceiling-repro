"""Run the whole Protocol A vs Protocol B study, resumably.

    python run_all.py --dry_run                 # show the plan and stop
    python run_all.py                           # default stages: rf, dedup_rf, cnngru_binary, cnngru_multi
    python run_all.py --stages grouped_rf                     # Protocol D (split by feature vector)
    python run_all.py --stages seeds_rf                       # 4 more seeds, RF, protocols A/B/D (~1 h)
    python run_all.py --stages seeds_cnngru,ablation,dedup_cnngru,grouped_cnngru   # later, slow
    python run_all.py --dl_frac 1.0             # full-scale deep-learning runs (GPU recommended)

Every experiment is a separate process; finished experiments (results/*.json) are skipped,
so you can stop with Ctrl+C and simply re-run the same command to continue.
Logs go to logs/<experiment>.log. When done, run:  python summarize.py
"""
import argparse, os, subprocess, sys, time
from run_experiment import result_name
from config import DEFAULT_CSV

TASKS = ["binary", "type", "subtype"]


def plan(stages, dl_frac):
    jobs = []
    J = lambda task, prot, model, ovs="fwsmote", frac=1.0, seed=42: dict(
        task=task, protocol=prot, model=model, oversampler=ovs, frac=frac, seed=seed)
    if "rf" in stages:              # fast, full data: gives the A-vs-B gap in minutes
        jobs += [J(t, p, "rf") for t in TASKS for p in "AB"]
    if "dedup_rf" in stages:        # Protocol C: leak-free AND de-duplicated (fast, full data)
        jobs += [J(t, "C", "rf") for t in TASKS]
    if "grouped_rf" in stages:      # Protocol D: split by feature vector (fast, full data)
        jobs += [J(t, "D", "rf") for t in TASKS]
    if "grouped_cnngru" in stages:
        jobs += [J(t, "D", "cnngru", frac=dl_frac) for t in TASKS]
    if "dedup_cnngru" in stages:
        jobs += [J(t, "C", "cnngru", frac=dl_frac) for t in TASKS]
    if "cnngru_binary" in stages:   # the paper's model, binary task (10 epochs)
        jobs += [J("binary", p, "cnngru", frac=dl_frac) for p in "AB"]
    if "cnngru_multi" in stages:    # attack type + subtype (30 epochs each)
        jobs += [J(t, p, "cnngru", frac=dl_frac) for t in ("type", "subtype") for p in "AB"]
    if "seeds" in stages or "seeds_rf" in stages:       # mean +- std, fast (~30-60 min)
        jobs += [J(t, p, "rf", seed=s) for s in (43, 44, 45, 46) for t in TASKS for p in "ABD"]
    if "seeds" in stages or "seeds_cnngru" in stages:   # slow on CPU (many hours)
        jobs += [J(t, p, "cnngru", frac=dl_frac, seed=s)
                 for s in (43, 44) for t in TASKS for p in "AB"]
    if "ablation" in stages:        # leak-free: does FW-SMOTE matter? does the architecture?
        for t in ("binary", "type"):
            jobs += [J(t, "B", "cnngru", ovs, frac=dl_frac) for ovs in ("smote", "none")]
            jobs += [J(t, "B", "rf", ovs) for ovs in ("smote", "none")]
            jobs += [J(t, "B", m, frac=dl_frac) for m in ("cnngru_serial", "conv1d")]
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=DEFAULT_CSV)
    ap.add_argument("--stages", default="rf,dedup_rf,cnngru_binary,cnngru_multi")
    ap.add_argument("--dl_frac", type=float, default=0.2,
                    help="fraction of real rows used for the deep-learning runs (1.0 = paper scale)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--dry_run", action="store_true")
    a = ap.parse_args()

    if not os.path.exists(a.csv):
        sys.exit(f"CSV not found: {a.csv}\nRun from the folder that contains it, or pass --csv PATH")
    jobs = plan(set(a.stages.split(",")), a.dl_frac)
    os.makedirs(a.out, exist_ok=True); os.makedirs("logs", exist_ok=True)

    todo = [j for j in jobs if not os.path.exists(os.path.join(a.out, result_name(**j)))]
    print(f"{len(jobs)} experiments planned, {len(jobs) - len(todo)} already done, {len(todo)} to run.")
    for j in todo:
        print("  ", result_name(**j)[:-5])
    if a.dry_run or not todo:
        return

    failed = []
    for i, j in enumerate(todo, 1):
        name = result_name(**j)[:-5]
        cmd = [sys.executable, "run_experiment.py", "--csv", a.csv, "--out", a.out] + \
              [x for k, v in j.items() for x in (f"--{k}", str(v))]
        print(f"\n[{i}/{len(todo)}] {name}  ({time.strftime('%H:%M:%S')})", flush=True)
        t0 = time.time()
        with open(os.path.join("logs", name + ".log"), "w") as log:
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in p.stdout:
                log.write(line); log.flush()
                if line.startswith("[") or "Epoch" in line or "step" in line or "Error" in line:
                    print("   " + line.rstrip(), flush=True)
            p.wait()
        status = "ok" if p.returncode == 0 else f"FAILED (exit {p.returncode}, see logs/{name}.log)"
        print(f"   -> {status}  in {(time.time() - t0) / 60:.1f} min", flush=True)
        if p.returncode != 0:
            failed.append(name)

    print("\nDone." + (f" Failed: {failed}" if failed else " All experiments succeeded."))
    print("Next: python summarize.py")


if __name__ == "__main__":
    main()
