"""Reproducible full vs reduced-feature experiment on the same split."""
import argparse
import json
from pathlib import Path
import pandas as pd
from sentinel.model import train

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True)
    ap.add_argument("--label", default="label")
    ap.add_argument("--benign", nargs="+")
    ap.add_argument("--holdout")
    ap.add_argument("--split", choices=["stratified","chronological"], default="stratified")
    ap.add_argument("--reduced", type=int, default=3)
    ap.add_argument("--exclude", nargs="*",default=[])
    ap.add_argument("--output", default="experiments")
    a = ap.parse_args()
    frame = pd.read_csv(a.data,low_memory=False).drop_duplicates().reset_index(drop=True)
    dest = Path(a.output); dest.mkdir(parents=True,exist_ok=True)
    rows = []
    for name, cap in [("full",None),("reduced",a.reduced)]:
        _, report, _ = train(frame,label=a.label,holdout=a.holdout,mode=a.split,
                             benign_values=a.benign,exclude=a.exclude,max_features=cap)
        (dest/f"{name}.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
        for model, metrics in report["test"].items():
            rows.append({"configuration":name,"model":model,
                         "feature_count":report["metadata"]["feature_count"],
                         **metrics,"unseen_recall":report.get("unseen_attack_recall",{}).get(model),
                         **({k:v for k,v in report["benchmark"].items()
                             if k not in ["rows","batch_size"]} if model=="hybrid" else {})})
    summary = pd.DataFrame(rows)
    summary.to_csv(dest/"comparison.csv",index=False)
    print(summary[["configuration","model","feature_count","precision","recall","f1","false_positive_rate","unseen_recall"]].to_string(index=False))
if __name__ == "__main__":
    main()
