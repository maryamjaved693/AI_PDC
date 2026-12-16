#!/usr/bin/env python3
"""
AI-Based Smart Parking System - model training
Air University | Maryam Javed (231241), Yumna Hussain (231149) | Supervisor: Farhan Zafar Kayani

Trains a small scikit-learn Decision Tree that predicts whether the parking slot
will be OCCUPIED 60 seconds from now, then exports the trained tree to model.h
(plain if/else C++ that runs on the ESP32).

   Task        : binary classification, target = occupancy 60 s in the future
   Features    : occ_now, occ_lag_10s, occ_lag_30s, occ_lag_60s,
                 occ_frac_60s (share of the last 6 epochs that were occupied),
                 duration_s   (time spent in the current state, capped at 600 s)
   Time grid   : one sample every 10 s ("epoch"), same as EPOCH_MS in sketch.ino

IMPORTANT: sample_dataset.csv is SYNTHETIC DEMO DATA produced by a random
generator in this file. It only proves the pipeline works. It says nothing about
how real cars behave. Collect real data (see README) and retrain.

Usage
-----
  python train_model.py                       # train on sample_dataset.csv
  python train_model.py --make-synthetic      # (re)create sample_dataset.csv, then train
  python train_model.py --raw real_log.csv    # train on a real log (columns: timestamp_s,occupied)
  python train_model.py --csv my_features.csv # train on a feature CSV made by this script

Anti-leakage rules used here
----------------------------
 1. Every feature at time t is computed only from samples at times <= t
    (verified by check_causality(), which rebuilds features from a truncated series).
 2. The target (occupancy at t+60 s) is never used as a feature.
 3. Train / validation / test are CHRONOLOGICAL blocks (no shuffling), with a
    60 s gap between blocks so that a training label never looks into the next block.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.tree import DecisionTreeClassifier, _tree, export_text

# ----------------------------------------------------------------------------
# Settings that MUST match sketch.ino
# ----------------------------------------------------------------------------
EPOCH_S = 10            # seconds between samples (EPOCH_MS / 1000 in sketch.ino)
HORIZON_EPOCHS = 6      # 6 * 10 s = 60 s into the future
DURATION_CAP_S = 600    # duration_s is capped at this value in the firmware too
FEATURES = ["occ_now", "occ_lag_10s", "occ_lag_30s", "occ_lag_60s", "occ_frac_60s", "duration_s"]
TARGET = "occupied_in_60s"

HERE = Path(__file__).resolve().parent
DEFAULT_CSV = HERE / "sample_dataset.csv"
DEFAULT_HEADER = HERE / "model.h"

SEED = 42
N_SYNTHETIC_EPOCHS = 4320   # 12 hours at one sample per 10 s
GAMMA_SHAPE = 6.0           # higher = more regular stay times (synthetic generator only)


# ----------------------------------------------------------------------------
# 1. Synthetic raw occupancy (DEMO ONLY)
# ----------------------------------------------------------------------------
def generate_synthetic_raw(n_epochs=N_SYNTHETIC_EPOCHS, seed=SEED):
    """Random alternating vacant/occupied stretches plus a little sensor flicker.

    Gamma-distributed stay times (shape GAMMA_SHAPE) mean a car is more likely to
    leave the longer it has been parked. That structure is put there on purpose, by us,
    so the demo tree has something to learn. Real parking data may look different.
    """
    rng = np.random.default_rng(seed)
    occ = np.zeros(n_epochs, dtype=int)
    t, state = 0, 0
    while t < n_epochs:
        mean_s = 240.0 if state == 1 else 150.0
        stay_s = rng.gamma(shape=GAMMA_SHAPE, scale=mean_s / GAMMA_SHAPE)
        n = max(2, int(round(stay_s / EPOCH_S)))
        occ[t:t + n] = state
        t += n
        state = 1 - state
    flicker = rng.random(n_epochs) < 0.01          # 1 % isolated wrong readings
    occ = np.where(flicker, 1 - occ, occ)
    return pd.DataFrame({"timestamp_s": np.arange(n_epochs) * EPOCH_S, "occupied": occ})


# ----------------------------------------------------------------------------
# 2. Raw occupancy log -> feature table
# ----------------------------------------------------------------------------
def build_features(raw, with_target=True):
    """raw: columns timestamp_s (10 s steps) and occupied (0/1). Row order is kept.

    A new "segment" starts wherever the time step is not exactly EPOCH_S (power
    cycle, sensor fault, missing data). Features never cross a segment boundary.
    """
    df = raw[["timestamp_s", "occupied"]].reset_index(drop=True).copy()
    df["occupied"] = df["occupied"].astype(int)
    step = df["timestamp_s"].diff()
    df["seg"] = (step != EPOCH_S).cumsum()                     # first row also opens a segment
    g = df.groupby("seg")["occupied"]

    df["occ_now"] = df["occupied"]
    df["occ_lag_10s"] = g.shift(1)
    df["occ_lag_30s"] = g.shift(3)
    df["occ_lag_60s"] = g.shift(6)
    df["occ_frac_60s"] = g.transform(lambda s: s.rolling(6, min_periods=6).mean())

    prev = g.shift(1)
    run_id = ((df["occupied"] != prev) | prev.isna()).cumsum()  # new run on change or new segment
    df["duration_s"] = ((df.groupby(run_id).cumcount() + 1) * EPOCH_S).clip(upper=DURATION_CAP_S)

    cols = ["timestamp_s", "occupied"] + FEATURES
    if with_target:
        df[TARGET] = g.shift(-HORIZON_EPOCHS)
        cols.append(TARGET)
    out = df[cols].dropna().reset_index(drop=True)
    for c in ["occupied"] + [c for c in FEATURES if c != "occ_frac_60s"] + ([TARGET] if with_target else []):
        out[c] = out[c].astype(int)
    out["occ_frac_60s"] = out["occ_frac_60s"].astype(float).round(6)
    return out


def check_causality(raw, n_checks=25, seed=0):
    """Leakage test: features at row i must not change if everything after i is deleted."""
    full = build_features(raw, with_target=False)
    rng = np.random.default_rng(seed)
    ts_pick = rng.choice(full["timestamp_s"].to_numpy(), size=min(n_checks, len(full)), replace=False)
    for ts in ts_pick:
        cut = raw[raw["timestamp_s"] <= ts]
        trunc = build_features(cut, with_target=False)
        a = trunc[trunc["timestamp_s"] == ts][FEATURES].to_numpy(dtype=float)
        b = full[full["timestamp_s"] == ts][FEATURES].to_numpy(dtype=float)
        if a.shape != b.shape or not np.allclose(a, b):
            raise AssertionError(f"LEAKAGE: features at t={ts}s depend on future samples")
    return True


# ----------------------------------------------------------------------------
# 3. Chronological split, training, evaluation
# ----------------------------------------------------------------------------
def chronological_split(df):
    n = len(df)
    i_tr, i_va = int(n * 0.60), int(n * 0.80)
    gap = HORIZON_EPOCHS
    return df.iloc[:i_tr], df.iloc[i_tr + gap:i_va], df.iloc[i_va + gap:]


def as_f32(X):
    """Plain float32 array: the same numeric type the ESP32 uses, and no feature-name warnings."""
    return X.to_numpy(dtype=np.float32)


def fit_tree(X, y, depth):
    return DecisionTreeClassifier(max_depth=depth, min_samples_leaf=20, random_state=SEED).fit(as_f32(X), y)


def metrics(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }


def print_metrics(title, m):
    print(f"  {title:<28} acc={m['accuracy']:.3f}  precision={m['precision']:.3f}  "
          f"recall={m['recall']:.3f}  F1={m['f1']:.3f}")


# ----------------------------------------------------------------------------
# 4. Export tree -> C++
# ----------------------------------------------------------------------------
def cpp_float(v):
    s = f"{np.float32(v):.9g}"
    if not any(ch in s for ch in ".eEn"):
        s += ".0"
    return s + "f"


def tree_to_cpp(clf):
    t = clf.tree_
    lines = []

    def walk(node, indent):
        pad = "  " * indent
        if t.feature[node] == _tree.TREE_UNDEFINED:
            counts = t.value[node][0]
            p1 = counts[1] / counts.sum() if len(counts) > 1 else 0.0
            cls = int(np.argmax(counts))
            lines.append(f"{pad}return {cpp_float(p1)};  // leaf: class {cls}, {int(t.n_node_samples[node])} training samples")
            return
        name = FEATURES[t.feature[node]]
        lines.append(f"{pad}if (x[{t.feature[node]}] <= {cpp_float(t.threshold[node])}) {{  // {name}")
        walk(t.children_left[node], indent + 1)
        lines.append(f"{pad}}} else {{")
        walk(t.children_right[node], indent + 1)
        lines.append(f"{pad}}}")

    walk(0, 1)
    return "\n".join(lines)


def pick_selftest_rows(clf, X_test):
    """One test-set row per leaf (max 12) so the on-device self-test exercises every branch."""
    leaves = clf.apply(X_test.to_numpy(dtype=np.float32))
    seen, rows = set(), []
    for idx, leaf in enumerate(leaves):
        if leaf not in seen:
            seen.add(leaf)
            rows.append(idx)
        if len(rows) == 12:
            break
    return rows


def write_model_header(path, clf, X_test, source_label, n_rows, depth, test_acc, persistence_acc):
    proba = clf.predict_proba(X_test.to_numpy(dtype=np.float32))[:, 1]
    rows = pick_selftest_rows(clf, X_test)
    xs = ",\n".join("  {" + ", ".join(cpp_float(v) for v in X_test.iloc[i].to_numpy(dtype=np.float32)) + "}" for i in rows)
    ys = ", ".join(str(int(clf.predict(X_test.iloc[[i]].to_numpy(dtype=np.float32))[0])) for i in rows)
    ps = ", ".join(cpp_float(proba[i]) for i in rows)
    feat_doc = "\n".join(f"//   x[{i}] = {n}" for i, n in enumerate(FEATURES))

    text = f"""// =============================================================================
// model.h  -  AUTO-GENERATED by train_model.py. DO NOT EDIT BY HAND.
// Re-run train_model.py to replace it (see README: "Retrain with real data").
//
// DATA SOURCE : {source_label}
// TRAINED ON  : {n_rows} samples (10 s apart), Decision Tree, max_depth={depth}, min_samples_leaf=20
// HELD-OUT TEST (chronological): accuracy {test_acc:.3f}  (persistence baseline "same as now": {persistence_acc:.3f})
//
// {"!! SYNTHETIC DEMO MODEL: trained on random generated data, NOT on real cars. !!" if source_label.startswith("SYNTHETIC") else "Trained on user-supplied data. Validate on a NEW day of real data before trusting it."}
//
// Meaning: probability that the slot is OCCUPIED 60 seconds from now.
// Feature vector x[] (all float, same order as FEATURES in train_model.py):
{feat_doc}
// =============================================================================
#pragma once
#include <stdint.h>

#define MODEL_N_FEATURES {len(FEATURES)}
#define MODEL_HORIZON_S  {HORIZON_EPOCHS * EPOCH_S}
#define MODEL_EPOCH_S    {EPOCH_S}
#define MODEL_DURATION_CAP_S {DURATION_CAP_S}
#define MODEL_DATA_SOURCE "{source_label}"

// Returns P(occupied in 60 s). Class = (p > 0.5f), identical to scikit-learn predict().
static inline float modelPredictProba(const float *x) {{
{tree_to_cpp(clf)}
}}

static inline uint8_t modelPredictClass(const float *x) {{
  return modelPredictProba(x) > 0.5f ? 1 : 0;
}}

// Self-test vectors: scikit-learn's own answers for real rows of the test block.
// sketch.ino runs these at boot and prints PASS/FAIL, proving the C++ tree
// behaves exactly like the Python tree.
#define MODEL_SELFTEST_N {len(rows)}
static const float   MODEL_SELFTEST_X[MODEL_SELFTEST_N][MODEL_N_FEATURES] = {{
{xs}
}};
static const uint8_t MODEL_SELFTEST_CLASS[MODEL_SELFTEST_N] = {{ {ys} }};
static const float   MODEL_SELFTEST_PROBA[MODEL_SELFTEST_N] = {{ {ps} }};
"""
    Path(path).write_text(text, encoding="utf-8", newline="\n")


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Train the parking occupancy predictor and export model.h")
    ap.add_argument("--csv", help="feature CSV (default: sample_dataset.csv)")
    ap.add_argument("--raw", help="raw log CSV with columns timestamp_s,occupied (from the firmware DATA lines)")
    ap.add_argument("--make-synthetic", action="store_true", help="regenerate sample_dataset.csv (SYNTHETIC DEMO DATA)")
    ap.add_argument("--out", default=str(DEFAULT_HEADER), help="where to write model.h")
    args = ap.parse_args()

    causality_checked = False
    if args.raw:
        raw = pd.read_csv(args.raw)
        if not {"timestamp_s", "occupied"} <= set(raw.columns):
            sys.exit("raw log needs columns: timestamp_s, occupied")
        source = "REAL DATA (" + Path(args.raw).name + ")"
        check_causality(raw)
        causality_checked = True
        df = build_features(raw)
    elif args.make_synthetic or not Path(args.csv or DEFAULT_CSV).exists():
        raw = generate_synthetic_raw()
        check_causality(raw)
        causality_checked = True
        df = build_features(raw)
        df.insert(0, "data_source", "SYNTHETIC_DEMO")
        df.to_csv(DEFAULT_CSV, index=False)
        print(f"Wrote {DEFAULT_CSV.name}  ({len(df)} rows, SYNTHETIC DEMO DATA)")
        source = "SYNTHETIC DEMO DATA"
    else:
        df = pd.read_csv(args.csv or DEFAULT_CSV)
        source = "SYNTHETIC DEMO DATA" if "data_source" in df.columns and df["data_source"].iloc[0].startswith("SYNTH") \
            else "USER CSV (" + Path(args.csv or DEFAULT_CSV).name + ")"
    print(f"Data source: {source}\nRows: {len(df)}   Occupied share of target: {df[TARGET].mean():.2f}")
    if source.startswith("SYNTHETIC"):
        print(">>> SYNTHETIC DEMO DATA: results below do NOT describe real parking behaviour. <<<")
    if len(df) < 300:
        sys.exit("Need at least ~300 rows (about 50 minutes of data) to train and test.")
    print("Causality (no-future-leakage) check: " + ("PASSED" if causality_checked
          else "SKIPPED (feature CSV supplied, no raw series to rebuild; use --raw to run it)"))

    train, val, test = chronological_split(df)
    print(f"\nChronological split: train={len(train)}  gap={HORIZON_EPOCHS}  val={len(val)}  gap={HORIZON_EPOCHS}  test={len(test)}")
    Xtr, ytr = train[FEATURES], train[TARGET]
    Xva, yva = val[FEATURES], val[TARGET]
    Xte, yte = test[FEATURES], test[TARGET]

    # pick depth on the validation block (smallest depth within 0.2 % of the best)
    scores = {d: accuracy_score(yva, fit_tree(Xtr, ytr, d).predict(as_f32(Xva))) for d in range(1, 7)}
    best = max(scores.values())
    depth = min(d for d, s in scores.items() if s >= best - 0.002)
    print("Validation accuracy by depth: " + "  ".join(f"d{d}={s:.3f}" for d, s in scores.items()) + f"   -> chosen depth {depth}")

    # final model: train + validation blocks, test block stays untouched
    trval = pd.concat([train, val])
    clf = fit_tree(trval[FEATURES], trval[TARGET], depth)

    pred = clf.predict(as_f32(Xte))
    print("\nHELD-OUT TEST BLOCK (later in time than all training data)")
    print_metrics("Decision Tree", metrics(yte, pred))
    persistence = Xte["occ_now"].to_numpy()
    print_metrics("Baseline: same as now", metrics(yte, persistence))
    print_metrics("Baseline: always majority", metrics(yte, np.full(len(yte), int(ytr.mean() >= 0.5))))
    cm = confusion_matrix(yte, pred, labels=[0, 1])
    print(f"  Confusion matrix [rows=true 0/1, cols=pred 0/1]: {cm.tolist()}")
    tree_acc = accuracy_score(yte, pred)
    pers_acc = accuracy_score(yte, persistence)
    if tree_acc <= pers_acc + 0.005:
        print("  NOTE: the tree is not clearly better than simply repeating the current state.")
        print("        On real data that is a legitimate finding; report it honestly.")
    print("\nFeature importances: " + ", ".join(f"{n}={v:.2f}" for n, v in zip(FEATURES, clf.feature_importances_)))
    print("\nLearned tree:\n" + export_text(clf, feature_names=FEATURES))

    write_model_header(args.out, clf, Xte, source, len(trval), depth, tree_acc, pers_acc)
    print(f"Wrote {args.out}")
    print("Reminder: accuracy on a held-out slice of one dataset is not proof the system works in a real car park.")


if __name__ == "__main__":
    main()
