"""Load a SAVED model (from train.py's pickle) and predict on a data_dir
it has never seen. Matches baseline.py's interface:

    python predict.py --data_dir eot_data/english --out predictions.csv --model_path model_hgb.pkl

No fitting happens here -- only feature extraction + clf.predict_proba.
"""
import argparse
import csv
import os
import pickle

from features import load_wav
from train import extract_features  # reuse the exact same feature code used at train time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out", default="predictions.csv")
    ap.add_argument("--model_path", default="model_hgb.pkl")
    args = ap.parse_args()

    with open(args.model_path, "rb") as f:
        bundle = pickle.load(f)
    clf = bundle["model"]
    window_s = bundle.get("window_s", 1.5)

    rows = list(csv.DictReader(open(os.path.join(args.data_dir, "labels.csv"))))
    cache = {}
    X, keys = [], []
    for r in rows:
        path = os.path.join(args.data_dir, r["audio_file"])
        if path not in cache:
            cache[path] = load_wav(path)
        x, sr = cache[path]
        X.append(extract_features(x, sr, float(r["pause_start"]), window_s=window_s))
        keys.append((r["turn_id"], r["pause_index"]))

    p = clf.predict_proba(X)[:, 1]
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["turn_id", "pause_index", "p_eot"])
        for (tid, pi), pi_p in zip(keys, p):
            w.writerow([tid, pi, f"{pi_p:.4f}"])
    print(f"wrote {len(keys)} predictions -> {args.out} (using {bundle.get('model_name')} from {args.model_path})")


if __name__ == "__main__":
    main()