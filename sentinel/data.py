"""CSV normalization and leakage-aware dataset preparation."""
import re
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

BENIGN = {"benign", "normal", "0", "0.0", "normal traffic", "false"}
EXCLUDED = {
    "label", "attack_cat", "attack_category", "class", "target", "category",
    "is_attack", "attack", "id", "flow_id", "timestamp", "time", "date",
    "src_ip", "dst_ip", "source_ip", "destination_ip", "srcip", "dstip",
    "source_port", "destination_port", "src_port", "dst_port", "sport", "dsport",
    "dport", "srcport", "dstport", "protocol_name",
}

def normalize_name(value):
    return re.sub(r"[^a-z0-9]+", "_", str(value).strip().lower()).strip("_")

def normalize_frame(frame):
    result = frame.copy()
    result.columns = [normalize_name(c) for c in result.columns]
    if result.columns.duplicated().any():
        raise ValueError("Column names collide after normalization. Rename duplicate columns.")
    return result

def labels_from(frame, label="label", benign_values=None):
    label = normalize_name(label)
    if label not in frame:
        raise ValueError(f"Label column '{label}' not found.")
    if frame[label].isna().any():
        raise ValueError("Missing labels: remove or correct unlabeled training rows.")
    names = frame[label].astype(str).str.strip().str.lower()
    if names.eq("").any():
        raise ValueError("Empty labels are not allowed.")
    benign = BENIGN if benign_values is None else {str(x).strip().lower() for x in benign_values}
    y = (~names.isin(benign)).astype(int)
    if set(y.unique()) != {0, 1}:
        raise ValueError("Training requires both benign and suspicious rows. Check --benign.")
    return names, y

def split_data(frame, names, y, holdout=None, mode="stratified", seed=42):
    """Known data only train/calibration; held-out attack category only test."""
    held = names.eq(str(holdout).strip().lower()) if holdout else pd.Series(False, index=frame.index)
    if holdout and not held.any():
        raise ValueError(f"Holdout category {holdout!r} not found.")
    if (held & y.eq(0)).any():
        raise ValueError("Holdout category must be suspicious, not benign.")
    known = np.flatnonzero(~held.to_numpy())
    if mode == "chronological":
        # Requires source rows sorted in actual time order.
        train, val, test = np.split(known, [int(.6*len(known)), int(.8*len(known))])
    elif mode == "stratified":
        train, rest = train_test_split(known, test_size=.4, random_state=seed, stratify=y.iloc[known])
        val, test = train_test_split(rest, test_size=.5, random_state=seed, stratify=y.iloc[rest])
    else:
        raise ValueError("Invalid split mode.")
    test = np.concatenate([test, np.flatnonzero(held.to_numpy())])
    for name, ids in [("train", train), ("calibration", val), ("test", test)]:
        if set(y.iloc[ids].unique()) != {0, 1}:
            raise ValueError(f"{name} split needs both classes; use more representative data.")
    return train, val, test, held

def choose_features(train, label="label", extra_exclude=()):
    blocked = EXCLUDED | {normalize_name(label)} | {normalize_name(x) for x in extra_exclude}
    features = []
    for col in train:
        if col in blocked:
            continue
        values = pd.to_numeric(train[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
        if values.notna().mean() >= .8 and values.nunique() > 1:
            features.append(col)
    if not features:
        raise ValueError("No usable numeric features.")
    return features

def feature_matrix(frame, features):
    frame = normalize_frame(frame)
    missing = sorted(set(features) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing required features: {', '.join(missing)}")
    result = frame[features].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    if result.isna().all(axis=1).any():
        raise ValueError("At least one row contains no usable features.")
    return result
