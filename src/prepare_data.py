import csv, random
from pathlib import Path
import pandas as pd
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit
from tqdm import tqdm

SIZE, SEED = 512, 42
RAW, OUT = Path("data/raw"), Path("data/processed")
random.seed(SEED)

def standardise(src, dst):
    """Identical pipeline for real and synthetic: greyscale -> bicubic 512 -> PNG."""
    img = Image.open(src).convert("L")
    if img.size != (SIZE, SIZE):
        img = img.resize((SIZE, SIZE), Image.BICUBIC)
    img.save(dst)

def split_groups(items, groups):
    """70/15/15 split where no group (patient) appears in two sets."""
    gss = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=SEED)
    tr, rest = next(gss.split(items, groups=groups))
    rest_items = [items[i] for i in rest]; rest_groups = [groups[i] for i in rest]
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=SEED)
    va, te = next(gss2.split(rest_items, groups=rest_groups))
    out = {items[i]: "train" for i in tr}
    out.update({rest_items[i]: "val" for i in va})
    out.update({rest_items[i]: "test" for i in te})
    return out

rows = []

# --- Real (NIH), grouped by patient ---
meta = pd.read_csv(RAW / "Data_Entry_2017_v2020.csv")
patient = dict(zip(meta["Image Index"], meta["Patient ID"]))
real_files = sorted(p.name for p in (RAW / "real/images").glob("*.png"))
real_split = split_groups(real_files, [patient[f] for f in real_files])
(OUT / "real").mkdir(parents=True, exist_ok=True)
for f in tqdm(real_files, desc="real"):
    standardise(RAW / "real/images" / f, OUT / "real" / f)
    rows.append([f"real/{f}", 0, real_split[f], f"nih_{patient[f]}"])

# --- Synthetic (SynthCheX / Sana): no patients, each image is its own group ---
syn_files = sorted(p.name for p in (RAW / "synthetic").glob("*.png"))
syn_split = split_groups(syn_files, syn_files)
(OUT / "synthetic").mkdir(parents=True, exist_ok=True)
for f in tqdm(syn_files, desc="synthetic"):
    standardise(RAW / "synthetic" / f, OUT / "synthetic" / f)
    rows.append([f"synthetic/{f}", 1, syn_split[f], f"sana_{f}"])

with open(OUT / "splits.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["path", "label", "split", "group"])  # label: 0 = real, 1 = synthetic
    w.writerows(rows)

df = pd.DataFrame(rows, columns=["path", "label", "split", "group"])
print("\nImages per split (0 = real, 1 = synthetic):")
print(pd.crosstab(df["split"], df["label"]))
leak = set(df[df.split == "train"].group) & set(df[df.split == "test"].group)
print(f"\nPatients in both train and test: {len(leak)} (should be 0)")
