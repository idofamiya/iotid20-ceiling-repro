"""Run one reproduction experiment.

Protocol A (faithful to the paper): oversample ALL real rows to the majority class count,
    then split 80/10/10, so validation/test contain synthetic rows.
Protocol B (leak-free): split the real rows 80/10/10 first, oversample the TRAINING fold
    only; validation and test stay real and keep the natural class imbalance.

Example:
    python run_experiment.py --task binary --protocol A --model cnngru
"""
import argparse, json, os, time
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support, f1_score,
                             balanced_accuracy_score, matthews_corrcoef, confusion_matrix)

import config
from data import load_iotid20, encode, split_80_10_10
from fwsmote import make_oversampler


def row_hash(X):
    return pd.util.hash_pandas_object(pd.DataFrame(np.asarray(X, dtype=np.float64)), index=False).to_numpy()


def grouped_split(X, y, seed, rep, cap_frac=0.01):
    """80/10/10 split in which all copies of a feature vector go to the same fold.
    Keeps every row (incl. label-conflicting ones). Vectors with more than cap_frac of all rows
    are kept in training so a single giant vector cannot dominate the test set."""
    h = row_hash(X)
    uniq, inv, cnt = np.unique(h, return_inverse=True, return_counts=True)
    n, cap = len(y), cap_frac * len(y)
    fold = np.full(len(uniq), 2)                       # 0 test, 1 val, 2 train
    n_te = n_va = 0
    for gi in np.random.default_rng(seed).permutation(len(uniq)):
        if cnt[gi] > cap:
            continue
        if n_te < 0.1 * n:
            fold[gi] = 0; n_te += cnt[gi]
        elif n_va < 0.1 * n:
            fold[gi] = 1; n_va += cnt[gi]
        else:
            break
    f = fold[inv]
    rep["grouped_giant_vectors_kept_in_train"] = int((cnt > cap).sum())
    rep["grouped_rows_in_giant_vectors"] = int(cnt[cnt > cap].sum())
    tr, va, te = f == 2, f == 1, f == 0
    return X[tr], X[va], X[te], y[tr], y[va], y[te]


def result_name(task, protocol, model, oversampler, frac, seed):
    return f"{task}_P{protocol}_{model}_{oversampler}_frac{float(frac)}_s{seed}.json"


def metrics(y_true, y_pred, n_classes, classes):
    out = dict(accuracy=100 * accuracy_score(y_true, y_pred),
               balanced_accuracy=100 * balanced_accuracy_score(y_true, y_pred),
               mcc=float(matthews_corrcoef(y_true, y_pred)),
               macro_f1=100 * f1_score(y_true, y_pred, average="macro"),
               weighted_f1=100 * f1_score(y_true, y_pred, average="weighted"))
    if n_classes == 2:   # attack = positive class
        p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average="binary")
    else:
        p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average="macro")
    out.update(precision=100 * p, recall=100 * r, f1=100 * f)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))
    out["confusion_matrix"] = cm.tolist()
    out["per_class_recall"] = {str(c): float(100 * cm[i, i] / max(cm[i].sum(), 1))
                               for i, c in enumerate(classes)}
    out["test_class_counts"] = {str(c): int(cm[i].sum()) for i, c in enumerate(classes)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=config.DEFAULT_CSV)
    ap.add_argument("--task", choices=["binary", "type", "subtype"], default="binary")
    ap.add_argument("--protocol", choices=["A", "B", "C", "D"], default="A",
                    help="A: oversample then split (paper); B: split then oversample train; "
                         "C: like B on de-duplicated, label-consistent vectors; "
                         "D: like B but split by feature vector (no test row has a copy in train)")
    ap.add_argument("--model", choices=["cnngru", "cnngru_serial", "conv1d", "rf"], default="cnngru")
    ap.add_argument("--oversampler", choices=["fwsmote", "smote", "none"], default="fwsmote")
    ap.add_argument("--frac", type=float, default=1.0, help="stratified subsample of real rows")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch", type=int, default=config.BATCH_SIZE)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()

    np.random.seed(a.seed)
    rep = dict(vars(a))
    t0 = time.time()
    X, labels = load_iotid20(a.csv, frac=a.frac, seed=a.seed, report=rep)
    y, classes = encode(labels[a.task], a.task)
    n_classes = len(classes)
    rep["classes"] = classes.tolist()

    ovs = make_oversampler(a.oversampler, a.seed,
                           **({} if a.oversampler != "fwsmote" else
                              dict(k=config.FWSMOTE_K, p=config.FWSMOTE_P, alpha=config.FWSMOTE_ALPHA)))
    if a.protocol == "C":
        # IoTID20 has ~75% duplicate feature vectors. Keep one row per unique 51-feature vector;
        # vectors that occur with more than one label (for this task) are dropped as ambiguous.
        h = row_hash(X)
        d = pd.DataFrame({"h": h, "y": y})
        n_lab = d.groupby("h")["y"].nunique()
        conflict = n_lab[n_lab > 1].index
        keep = (~d["h"].isin(conflict)) & (~d["h"].duplicated())
        rep["dedup_rows_before"] = int(len(y))
        rep["dedup_conflicting_vectors"] = int(len(conflict))
        rep["dedup_rows_in_conflicting_vectors"] = int(d["h"].isin(conflict).sum())
        X, y = X[keep.to_numpy()], y[keep.to_numpy()]
        rep["dedup_rows_after"] = int(len(y))
        rep["dedup_class_counts"] = {str(classes[c]): int((y == c).sum()) for c in range(n_classes)}
    n_real = len(y)
    if a.protocol == "A":
        if ovs is not None:
            X, y = ovs.fit_resample(X, y)
        is_synth = np.r_[np.zeros(n_real, bool), np.ones(len(y) - n_real, bool)]
        idx = np.arange(len(y))
        i_tr, i_va, i_te, y_tr, y_va, y_te = split_80_10_10(idx, y, a.seed)
        X_tr, X_va, X_te = X[i_tr], X[i_va], X[i_te]
        rep["test_synthetic_fraction"] = float(is_synth[i_te].mean())
        rep["test_synthetic_fraction_by_class"] = {
            str(classes[c]): float(is_synth[i_te][y_te == c].mean()) for c in range(n_classes)}
    else:
        if a.protocol == "D":
            X_tr, X_va, X_te, y_tr, y_va, y_te = grouped_split(X, y, a.seed, rep)
        else:
            X_tr, X_va, X_te, y_tr, y_va, y_te = split_80_10_10(X, y, a.seed)
        if ovs is not None:
            X_tr, y_tr = ovs.fit_resample(X_tr, y_tr)
        rep["test_synthetic_fraction"] = 0.0
    rep["n_train"], rep["n_val"], rep["n_test"] = len(y_tr), len(y_va), len(y_te)
    # how many test rows have an exact copy (same 51 features) somewhere in the training set
    in_tr = np.isin(row_hash(X_te), row_hash(X_tr))
    rep["test_exact_copy_in_train_fraction"] = float(in_tr.mean())
    rep["test_exact_copy_in_train_by_class"] = {
        str(classes[c]): float(in_tr[y_te == c].mean()) for c in range(n_classes) if (y_te == c).any()}
    rep["prep_seconds"] = time.time() - t0

    scaler = StandardScaler().fit(X_tr)          # paper: "normalization" (scaler unspecified)
    X_tr, X_va, X_te = (scaler.transform(Z).astype(np.float32) for Z in (X_tr, X_va, X_te))

    if a.model == "rf":
        clf = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=a.seed)
        t1 = time.time(); clf.fit(X_tr, y_tr); rep["train_seconds"] = time.time() - t1
        t1 = time.time(); pred = clf.predict(X_te); dt = time.time() - t1
        rep["n_params"] = int(sum(e.tree_.node_count for e in clf.estimators_))
    else:
        import tensorflow as tf
        tf.keras.utils.set_random_seed(a.seed)
        from models import build_cnn_gru, build_conv1d_cnn
        nf = X_tr.shape[1]
        if a.model == "conv1d":
            m = build_conv1d_cnn(nf, n_classes)
        else:
            m = build_cnn_gru(nf, n_classes, arch="serial" if a.model == "cnngru_serial" else "parallel",
                              dropout=config.DROPOUT, lr=config.LEARNING_RATE)
        rep["n_params"] = int(m.count_params())
        epochs = a.epochs or config.EPOCHS[a.task]
        t1 = time.time()
        h = m.fit(X_tr[..., None], y_tr, validation_data=(X_va[..., None], y_va),
                  epochs=epochs, batch_size=a.batch, verbose=2)
        rep["train_seconds"] = time.time() - t1
        rep["history"] = {k: [float(v) for v in vs] for k, vs in h.history.items()}
        t1 = time.time()
        prob = m.predict(X_te[..., None], batch_size=1024, verbose=0)
        dt = time.time() - t1
        pred = (prob[:, 0] > 0.5).astype(int) if n_classes == 2 else prob.argmax(1)
        # single-sample latency (what an edge IDS sees), median of 200 calls
        infer = tf.function(lambda x: m(x, training=False))
        x1 = tf.constant(X_te[:1, :, None]); lat = []
        for _ in range(20):
            infer(x1)                                   # warm-up / tracing
        for _ in range(200):
            s = time.perf_counter(); infer(x1).numpy(); lat.append(time.perf_counter() - s)
        rep["latency_ms_single_sample_median"] = 1000 * float(np.median(lat))
    rep["inference_ms_per_sample_batched"] = 1000 * dt / len(y_te)
    rep["test"] = metrics(y_te, pred, n_classes, classes)
    rep["paper_target"] = config.PAPER_TARGETS[a.task]

    os.makedirs(a.out, exist_ok=True)
    name = result_name(a.task, a.protocol, a.model, a.oversampler, a.frac, a.seed)
    with open(os.path.join(a.out, name), "w") as f:
        json.dump(rep, f, indent=1)
    t = rep["test"]
    print(f"[{name}] acc={t['accuracy']:.2f} bal_acc={t['balanced_accuracy']:.2f} "
          f"macroF1={t['macro_f1']:.2f} P={t['precision']:.2f} R={t['recall']:.2f} "
          f"MCC={t['mcc']:.4f} synth_in_test={rep['test_synthetic_fraction']:.3f} "
          f"test_copy_in_train={rep['test_exact_copy_in_train_fraction']:.3f}")


if __name__ == "__main__":
    main()
