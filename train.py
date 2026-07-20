"""Prosodic features + classifier for end-of-turn detection.

    python train.py --data_dir eot_data/english --out predictions.csv
    python train.py --data_dir eot_data/english --out predictions.csv --model hgb
    python train.py --data_dir eot_data/english --out predictions.csv --model rf
    python train.py --data_dir eot_data/english --out predictions.csv --model logreg

extract_features() pulls ~28 handcrafted features from the last window_s
seconds of audio STRICTLY BEFORE pause_start (causality is enforced by
features.speech_before, which slices `x[:pause_start*sr]` before any of
this code ever sees the array -- pause_end/pause duration never appear
here).

Feature groups
--------------
Energy (10)   : mean, std, min, max, median, first, last, slope, decay, range
Pitch  (10)   : mean, std, min, max, median, first, last, slope,
                voiced_ratio, voiced_count
Speech (2)    : duration, n_frames
Spectral (6)  : zcr_mean, centroid_mean, bandwidth_mean, rolloff_mean,
                mfcc_mean, mfcc_std

All are ranking features for score.py's threshold/delay sweep -- we don't
need calibrated probabilities, just p_eot(eot) > p_eot(hold) on average.

Scoring workflow (IMPORTANT -- read this):
  This script writes OUT-OF-FOLD predictions to --out. Every pause is scored
  by a model that never saw its own turn during training, so predictions.csv
  is safe to feed straight into score.py as your honest dev number.
  Separately, it fits ONE final model on all data and pickles it to
  model_<name>.pkl -- that file is what predict.py loads for scoring
  brand-new/unseen data_dir folders (see predict.py).
"""
import argparse
import csv
import os
import pickle

import numpy as np

try:
    import librosa
    HAVE_LIBROSA = True
except ImportError:
    HAVE_LIBROSA = False

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score

from features import load_wav, speech_before, frame_energy_db, f0_contour

N_FEATURES = 28  # keep in sync with extract_features() below


def _slope(y):
    """Least-squares slope of y against its own frame index. 0.0 if <2 pts."""
    y = np.asarray(y, dtype=np.float64)
    if len(y) < 2:
        return 0.0
    x = np.arange(len(y), dtype=np.float64)
    return float(np.polyfit(x, y, 1)[0])


def _stats(a, default=0.0):
    """mean, std, min, max, median -- safe on empty arrays."""
    if len(a) == 0:
        return [default] * 5
    return [float(np.mean(a)), float(np.std(a)), float(np.min(a)),
            float(np.max(a)), float(np.median(a))]


def extract_features(x, sr, pause_start, window_s=1.5):
    """Features from audio STRICTLY BEFORE pause_start. Returns len==N_FEATURES."""
    seg = speech_before(x, sr, pause_start, window_s=window_s)
    if len(seg) < sr // 10:
        return np.zeros(N_FEATURES, dtype=np.float32)

    # ---------- energy (10) ----------
    e = frame_energy_db(seg, sr)
    if len(e) == 0:
        e = np.zeros(1)
    e_mean, e_std, e_min, e_max, e_med = _stats(e, default=e[-1] if len(e) else -80.0)
    e_first = float(e[0])
    e_last = float(e[-1])
    e_slope = _slope(e)
    n_edge = max(1, min(5, len(e) // 2)) if len(e) < 10 else 5
    e_decay = float(e[-n_edge:].mean() - e[:n_edge].mean())
    e_range = float(e_max - e_min)

    # ---------- pitch (10) ----------
    f0 = f0_contour(seg, sr)
    voiced = f0[f0 > 0]
    p_mean, p_std, p_min, p_max, p_med = _stats(voiced, default=0.0)
    p_first = float(voiced[0]) if len(voiced) else 0.0
    p_last = float(voiced[-1]) if len(voiced) else 0.0
    p_slope = _slope(voiced) if len(voiced) >= 2 else 0.0
    voiced_ratio = float(len(voiced) / len(f0)) if len(f0) else 0.0
    voiced_count = float(len(voiced))

    # ---------- speech context (2) ----------
    duration = float(len(seg) / sr)
    n_frames = float(len(e))

    # ---------- lightweight spectral shape (6) ----------
    if HAVE_LIBROSA and len(seg) >= 512:
        zcr = librosa.feature.zero_crossing_rate(seg).mean()
        centroid = librosa.feature.spectral_centroid(y=seg, sr=sr).mean()
        bandwidth = librosa.feature.spectral_bandwidth(y=seg, sr=sr).mean()
        rolloff = librosa.feature.spectral_rolloff(y=seg, sr=sr).mean()
        mfcc = librosa.feature.mfcc(y=seg, sr=sr, n_mfcc=13)
        mfcc_mean = float(mfcc.mean())
        mfcc_std = float(mfcc.std())
        zcr, centroid, bandwidth, rolloff = map(float, (zcr, centroid, bandwidth, rolloff))
    else:
        zcr = centroid = bandwidth = rolloff = mfcc_mean = mfcc_std = 0.0

    feats = [
        e_mean, e_std, e_min, e_max, e_med, e_first, e_last, e_slope, e_decay, e_range,
        p_mean, p_std, p_min, p_max, p_med, p_first, p_last, p_slope, voiced_ratio, voiced_count,
        duration, n_frames,
        zcr, centroid, bandwidth, rolloff, mfcc_mean, mfcc_std,
    ]
    return np.nan_to_num(np.array(feats, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)


def build_model(name):
    if name == "logreg":
        return LogisticRegression(max_iter=1000, class_weight="balanced")
    if name == "rf":
        return RandomForestClassifier(
            n_estimators=300, max_depth=6, min_samples_leaf=3,
            class_weight="balanced", random_state=0, n_jobs=-1,
        )
    if name == "hgb":
        return HistGradientBoostingClassifier(
            max_depth=4, max_iter=200, learning_rate=0.06,
            l2_regularization=1.0, class_weight="balanced", random_state=0,
        )
    raise ValueError(f"unknown model {name!r}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out", default="predictions.csv")
    ap.add_argument("--model", default="hgb", choices=["logreg", "rf", "hgb"])
    ap.add_argument("--window_s", type=float, default=1.5)
    ap.add_argument("--n_folds", type=int, default=5)
    args = ap.parse_args()

    rows = list(csv.DictReader(open(os.path.join(args.data_dir, "labels.csv"))))
    cache = {}
    X, y, groups, keys = [], [], [], []
    for r in rows:
        path = os.path.join(args.data_dir, r["audio_file"])
        if path not in cache:
            cache[path] = load_wav(path)
        x, sr = cache[path]
        X.append(extract_features(x, sr, float(r["pause_start"]), window_s=args.window_s))
        y.append(1 if r["label"] == "eot" else 0)
        groups.append(r["turn_id"])
        keys.append((r["turn_id"], r["pause_index"]))
    X, y, groups = np.array(X), np.array(y), np.array(groups)

    # 1. Generate honest Out-Of-Fold (OOF) predictions across n_folds folds.
    #    Every pause is scored by a model that never saw its own turn --
    #    this is what you should actually feed to score.py.
    n_folds = min(args.n_folds, len(set(groups)))
    oof_preds = np.zeros(len(y), dtype=np.float32)
    gkf = GroupKFold(n_splits=n_folds)

    for train_idx, val_idx in gkf.split(X, y, groups):
        fold_clf = build_model(args.model)
        fold_clf.fit(X[train_idx], y[train_idx])
        if hasattr(fold_clf, "predict_proba"):
            oof_preds[val_idx] = fold_clf.predict_proba(X[val_idx])[:, 1]
        else:
            oof_preds[val_idx] = fold_clf.decision_function(X[val_idx])

    try:
        auc = roc_auc_score(y, oof_preds)
    except ValueError:
        auc = float("nan")
    print(f"[{args.model}] {n_folds}-fold GROUP out-of-fold AUC: {auc:.3f} "
          f"(chance ~ {max(np.mean(y), 1 - np.mean(y)):.3f})")

    # 2. Fit ONE final model on 100% of data and save it for predict.py.
    #    Not evaluated here -- there's no unseen data left; that's what the
    #    hidden test set is for.
    final_clf = build_model(args.model)
    final_clf.fit(X, y)

    model_path = f"model_{args.model}.pkl"
    with open(model_path, "wb") as f:
        pickle.dump({"model": final_clf, "model_name": args.model,
                     "window_s": args.window_s}, f)
    print(f"saved trained model -> {model_path}")

    # 3. Write out the HONEST out-of-fold predictions to predictions.csv
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["turn_id", "pause_index", "p_eot"])
        for (tid, pi), prob in zip(keys, oof_preds):
            w.writerow([tid, pi, f"{prob:.4f}"])
    print(f"wrote {len(keys)} honest OOF predictions -> {args.out}")


if __name__ == "__main__":
    main()