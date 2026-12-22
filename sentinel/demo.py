"""Synthetic network-flow-shaped data. Not captured traffic or research evidence."""
import numpy as np
import pandas as pd

def generate(n=1800, seed=42):
    rng = np.random.default_rng(seed)
    categories = rng.choice(["benign","flood_pattern","scan_pattern","unseen_pattern"],
                            n, p=[.66,.15,.12,.07])
    means = {"benign":[300,20,1800,12,50,2],
             "flood_pattern":[90,110,8000,5,100,9],
             "scan_pattern":[170,12,440,1,8,5],
             "unseen_pattern":[800,55,2400,65,20,2]}
    scales = np.array([110,10,500,7,14,1.8])
    X = np.vstack([np.maximum(0, rng.normal(means[c],scales)) for c in categories])
    cols = ["duration_ms","forward_packets","total_bytes","mean_iat_ms","mean_packet_size","syn_count"]
    df = pd.DataFrame(X.round(3), columns=cols)
    df["label"] = categories
    return df
