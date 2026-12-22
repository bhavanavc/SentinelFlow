"""Hybrid RF + benign-only Isolation Forest, with calibrated thresholds."""
from dataclasses import dataclass
import time
import numpy as np
import pandas as pd
import psutil
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, average_precision_score)
from sklearn.inspection import permutation_importance
from sklearn.pipeline import make_pipeline
from .data import normalize_frame, labels_from, split_data, choose_features, feature_matrix

@dataclass
class Detector:
    features: list
    rf: object
    anomaly: object
    rf_threshold: float
    anomaly_threshold: float
    label: str
    benign_values: list
    metadata: dict

    def scores(self, frame):
        X = feature_matrix(frame, self.features)
        probability = self.rf.predict_proba(X)[:, 1]
        anomaly = -self.anomaly.score_samples(X)
        return probability, anomaly

    def predict(self, frame):
        p, a = self.scores(frame)
        r = p >= self.rf_threshold
        s = a > self.anomaly_threshold
        return pd.DataFrame({"rf_probability": p, "anomaly_score": a,
                             "rf_alert": r, "anomaly_alert": s,
                             "prediction": (r | s).astype(int),
                             "reason": np.select([r & s, r, s],
                                                 ["both", "classifier", "anomaly"],
                                                 default="normal")},
                            index=frame.index)

def metrics(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"accuracy": float(accuracy_score(y, pred)),
            "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred, zero_division=0)),
            "f1": float(f1_score(y, pred, zero_division=0)),
            "false_positive_rate": float(fp / (tn+fp)) if tn+fp else None,
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}

def calibrate(p, a, y, fpr_budget):
    """Maximize calibration recall (then precision) under combined FPR budget."""
    y = np.asarray(y)
    # Explicit disable options ensure a feasible solution, even on tiny calibration sets.
    p_candidates = np.unique(np.r_[0.0, np.quantile(p, np.linspace(0,1,21)), 1.01])
    a_candidates = np.unique(np.r_[np.quantile(a, np.linspace(0,1,21)), 1.01])
    best_key, best = (-1., -1., -1.), None
    for pt in p_candidates:
        for at in a_candidates:
            pred = (p >= pt) | (a > at)
            fp = np.sum(pred & (y == 0)); tp = np.sum(pred & (y == 1))
            fpr = fp / np.sum(y == 0)
            if fpr > fpr_budget + 1e-12:
                continue
            key = (tp / np.sum(y == 1), tp / max(tp+fp, 1), -fpr)
            if key > best_key:
                best_key, best = key, (float(pt), float(at))
    return best

def train(frame, label="label", holdout=None, mode="stratified", seed=42,
          fpr_budget=.05, benign_values=None, exclude=(), max_features=None, trees=120):
    if not 0 <= fpr_budget <= 1:
        raise ValueError("FPR budget must be between 0 and 1.")
    if max_features is not None and max_features < 1:
        raise ValueError("max_features must be positive.")
    frame = normalize_frame(frame).reset_index(drop=True)
    names, y = labels_from(frame, label, benign_values)
    tr, va, te, held = split_data(frame, names, y, holdout, mode, seed)
    cols = choose_features(frame.iloc[tr], label, exclude)
    Xtr = feature_matrix(frame.iloc[tr], cols)
    # Feature reduction uses training rows only.
    if max_features and max_features < len(cols):
        ranker = make_pipeline(SimpleImputer(strategy="median"),
             RandomForestClassifier(n_estimators=60, class_weight="balanced", random_state=seed, n_jobs=1))
        ranker.fit(Xtr, y.iloc[tr])
        importance = ranker[-1].feature_importances_
        cols = [cols[i] for i in np.argsort(importance)[::-1][:max_features]]
        Xtr = Xtr[cols]
    rf = make_pipeline(SimpleImputer(strategy="median"),
          RandomForestClassifier(n_estimators=trees, max_depth=14, min_samples_leaf=2,
                                 class_weight="balanced", n_jobs=1, random_state=seed))
    anomaly = make_pipeline(SimpleImputer(strategy="median"),
                            IsolationForest(n_estimators=trees, contamination="auto",
                                            random_state=seed, n_jobs=1))
    start = time.perf_counter()
    rf.fit(Xtr, y.iloc[tr])
    anomaly.fit(Xtr.loc[y.iloc[tr].eq(0)])
    fit_seconds = time.perf_counter() - start
    meta = {"split": mode, "seed": seed, "held_out_category": holdout,
            "train_rows": len(tr), "calibration_rows": len(va), "test_rows": len(te),
            "held_out_rows": int(held.sum()), "feature_count": len(cols),
            "fpr_budget": fpr_budget, "fit_seconds": fit_seconds,
            "features": cols, "train_class_counts": y.iloc[tr].value_counts().to_dict()}
    det = Detector(cols, rf, anomaly, .5, .5, label, list(benign_values or []), meta)
    p, a = det.scores(frame.iloc[va])
    det.rf_threshold, det.anomaly_threshold = calibrate(p, a, y.iloc[va], fpr_budget)
    v = det.predict(frame.iloc[va])
    test = det.predict(frame.iloc[te])
    # Report isolated branches and combined system at calibrated thresholds.
    report = {"metadata": meta,
              "thresholds": {"rf": det.rf_threshold, "anomaly": det.anomaly_threshold},
              "calibration": metrics(y.iloc[va], v.prediction),
              "test": {k: metrics(y.iloc[te], test[c]) for k,c in
                [("classifier", "rf_alert"), ("anomaly", "anomaly_alert"), ("hybrid", "prediction")]},
              "rf_average_precision": float(average_precision_score(y.iloc[te], test.rf_probability))}
    mask = held.iloc[te].to_numpy()
    if mask.any():
        report["unseen_attack_recall"] = {k: float(test.loc[mask,c].mean()) for k,c in
             [("classifier","rf_alert"),("anomaly","anomaly_alert"),("hybrid","prediction")]}
    test = test.assign(actual=y.iloc[te].to_numpy(), attack_category=names.iloc[te].to_numpy(),
                       held_out=mask)
    report["per_category_recall"] = {str(k): float(g.prediction.mean())
           for k,g in test[test.actual.eq(1)].groupby("attack_category")}
    report["benchmark"] = benchmark(det, frame.iloc[te])
    return det, report, test

def explain(det, frame, top=5):
    """Local median-replacement sensitivity: not SHAP or causal attribution."""
    if len(frame) != 1:
        raise ValueError("Explain exactly one row.")
    X = feature_matrix(frame, det.features)
    p0, a0 = det.scores(X)
    rows = pd.concat([X]*len(det.features), ignore_index=True)
    # RF imputation statistics are medians of training data.
    medians = det.rf[0].statistics_
    for i,col in enumerate(det.features):
        rows.iloc[i,i] = medians[i]
    p,a = det.scores(rows)
    out = pd.DataFrame({"feature": det.features, "value": X.iloc[0].to_numpy(),
                        "reference_median": medians,
                        "rf_probability_drop": p0[0]-p,
                        "anomaly_score_drop": a0[0]-a})
    # Explain the branch that raised the alert; both signed effects are shown.
    rf_alert = p0[0] >= det.rf_threshold
    an_alert = a0[0] > det.anomaly_threshold
    rank = "anomaly_score_drop" if an_alert and not rf_alert else "rf_probability_drop"
    return out.sort_values(rank, key=lambda s: s.abs(), ascending=False).head(top)

def benchmark(det, frame, batch_size=128):
    if batch_size < 1 or len(frame) == 0:
        raise ValueError("Benchmark requires rows and a positive batch size.")
    proc = psutil.Process()
    det.predict(frame.iloc[:min(10,len(frame))])  # warm-up
    rss0 = proc.memory_info().rss
    cpu0 = sum(proc.cpu_times()[:2])
    t0 = time.perf_counter()
    latencies, peak = [], rss0
    for i in range(0,len(frame),batch_size):
        start = time.perf_counter()
        det.predict(frame.iloc[i:i+batch_size])
        latencies.append((time.perf_counter()-start)*1000)
        peak = max(peak, proc.memory_info().rss)
    elapsed = time.perf_counter()-t0
    cpu = sum(proc.cpu_times()[:2])-cpu0
    return {"rows": len(frame), "batch_size": batch_size,
            "throughput_rows_per_second": len(frame)/elapsed,
            "median_batch_latency_ms": float(np.median(latencies)),
            "p95_batch_latency_ms": float(np.quantile(latencies,.95)),
            "process_cpu_percent_one_core": cpu/elapsed*100,
            "sampled_peak_rss_mb": peak/1024**2, "rss_increase_mb": (peak-rss0)/1024**2}
