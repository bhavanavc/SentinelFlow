"""Command line entry point for training, scoring, and offline flow replay."""
import argparse
import json
from pathlib import Path
import time
import joblib
import pandas as pd
from sentinel.demo import generate
from sentinel.model import train, benchmark, explain

def main():
    p = argparse.ArgumentParser(description=__doc__)
    sp = p.add_subparsers(dest="command", required=True)
    d = sp.add_parser("demo")
    d.add_argument("--output", default="data/demo.csv")
    d.add_argument("--rows", type=int, default=1800)
    t = sp.add_parser("train")
    t.add_argument("--data", required=True)
    t.add_argument("--output", default="artifacts")
    t.add_argument("--label", default="label")
    t.add_argument("--benign", nargs="+")
    t.add_argument("--holdout")
    t.add_argument("--split", choices=["stratified","chronological"], default="stratified")
    t.add_argument("--fpr-budget", type=float, default=.05)
    t.add_argument("--exclude", nargs="*", default=[])
    t.add_argument("--max-features", type=int)
    t.add_argument("--trees", type=int, default=120)
    for name in ["score","replay","benchmark","explain"]:
        c = sp.add_parser(name)
        c.add_argument("--data", required=True)
        c.add_argument("--model", default="artifacts/detector.joblib")
        if name in ["score","replay"]:
            c.add_argument("--output", default="predictions.csv")
        if name in ["replay","benchmark"]:
            c.add_argument("--batch-size", type=int, default=128)
        if name == "replay":
            c.add_argument("--interval", type=float, default=.25)
        if name == "explain":
            c.add_argument("--row", type=int, default=0)
    args = p.parse_args()
    if args.command == "demo":
        if args.rows < 100:
            p.error("Use at least 100 sample rows.")
        dest = Path(args.output); dest.parent.mkdir(parents=True, exist_ok=True)
        generate(args.rows).to_csv(dest,index=False)
        print(f"Created synthetic demo: {dest}")
        return
    df = pd.read_csv(args.data, low_memory=False)
    if args.command == "train":
        # Duplicate feature/label rows can leak across random splits; remove exact duplicates.
        df = df.drop_duplicates().reset_index(drop=True)
        det, report, test = train(df, label=args.label, holdout=args.holdout, mode=args.split,
            fpr_budget=args.fpr_budget, benign_values=args.benign, exclude=args.exclude,
            max_features=args.max_features, trees=args.trees)
        dest = Path(args.output); dest.mkdir(parents=True, exist_ok=True)
        joblib.dump(det, dest/"detector.joblib", compress=3)
        report["model_size_bytes"] = (dest/"detector.joblib").stat().st_size
        (dest/"report.json").write_text(json.dumps(report,indent=2), encoding="utf-8")
        test.to_csv(dest/"test_predictions.csv",index_label="row")
        print(json.dumps(report,indent=2))
        return
    # Only load your own trusted locally generated artifacts.
    det = joblib.load(args.model)
    if args.command == "benchmark":
        print(json.dumps(benchmark(det,df,args.batch_size),indent=2))
    elif args.command == "explain":
        if not 0 <= args.row < len(df): p.error("Row is outside CSV.")
        row = df.iloc[[args.row]]
        print(det.predict(row).to_string(index=False))
        print(explain(det,row).to_string(index=False))
    elif args.command == "score":
        dest = Path(args.output); dest.parent.mkdir(parents=True,exist_ok=True)
        det.predict(df).to_csv(dest,index_label="row")
        print(f"Saved predictions to {dest}")
    else:
        if args.batch_size < 1 or args.interval < 0: p.error("Invalid batch size or interval.")
        dest = Path(args.output); dest.parent.mkdir(parents=True,exist_ok=True)
        first = True
        for i in range(0,len(df),args.batch_size):
            scored = det.predict(df.iloc[i:i+args.batch_size])
            scored.to_csv(dest,mode="w" if first else "a",header=first,index_label="row")
            first = False
            print(f"Rows {i+1}-{i+len(scored)} | alerts: {scored.prediction.sum()}",flush=True)
            if i+args.batch_size < len(df): time.sleep(args.interval)
if __name__ == "__main__":
    main()
