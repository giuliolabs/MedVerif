"""Can trivial features separate real from synthetic? If yes, the deep model's
near-perfect score may come from global intensity statistics, not anatomy."""


import json
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image
import os
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
from tqdm import tqdm

DATA, MASK = Path(os.environ.get("MEDVERIF_DATA", "data/processed")), 0.15

def interior(path):
    a = np.asarray(Image.open(DATA / path).convert("L"))
    h, w = a.shape; mh, mw = int(h * MASK), int(w * MASK)
    return a[mh:h - mh, mw:w - mw]                      # same region the masked model sees

def feats_hist(a):
    h = np.histogram(a, bins=64, range=(0, 256), density=True)[0]
    return np.concatenate([h, [a.mean(), a.std(), np.percentile(a, 5), np.percentile(a, 95)]])

def feats_thumb(a):
    return np.asarray(Image.fromarray(a).resize((16, 16), Image.BILINEAR), np.float32).ravel() / 255.0

df = pd.read_csv(DATA / "splits.csv")
df = df[df.split.isin(["train", "test"])].reset_index(drop=True)
imgs = [interior(p) for p in tqdm(df.path, desc="loading")]
results = {}

for name, fn in [("intensity_histogram", feats_hist), ("thumbnail_16x16", feats_thumb)]:
    X = np.stack([fn(a) for a in imgs]); y = df.label.values
    tr, te = (df.split == "train").values, (df.split == "test").values
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    clf.fit(X[tr], y[tr]); p = clf.predict_proba(X[te])[:, 1]
    results[name] = {"auc": float(roc_auc_score(y[te], p)),
                     "balanced_acc": float(balanced_accuracy_score(y[te], p > 0.5))}
    print(f"{name:22s} AUC {results[name]['auc']:.4f} | bal-acc {results[name]['balanced_acc']:.4f}")

json.dump(results, open("results/simple_baselines.json", "w"), indent=2)
