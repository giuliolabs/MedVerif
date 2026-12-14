"""Download a subset of MIMIC-CXR-JPG (frontal views, one image per patient).
Requires PhysioNet credentialed access + signed DUA for MIMIC-CXR-JPG."""
import getpass, io, gzip, time
from pathlib import Path
import pandas as pd, requests
from tqdm import tqdm

N, SEED = 5000, 42
BASE = "https://physionet.org/files/mimic-cxr-jpg/2.1.0/"
OUT = Path("data/raw/mimic"); OUT.mkdir(parents=True, exist_ok=True)

user = input("PhysioNet username: ")
s = requests.Session(); s.auth = (user, getpass.getpass("PhysioNet password: "))

def get_csv(name):
    r = s.get(BASE + name, timeout=120); r.raise_for_status()
    return pd.read_csv(io.BytesIO(gzip.decompress(r.content)))

print("Downloading metadata...")
meta = get_csv("mimic-cxr-2.0.0-metadata.csv.gz")
split = get_csv("mimic-cxr-2.0.0-split.csv.gz")
df = split.merge(meta[["dicom_id", "ViewPosition"]], on="dicom_id")
df = df[df.ViewPosition.isin(["PA", "AP"])]                       # frontal only
df = df.sample(frac=1, random_state=SEED).drop_duplicates("subject_id").head(N)
df["relpath"] = df.apply(lambda r: f"files/p{str(r.subject_id)[:2]}/p{r.subject_id}/"
                                   f"s{r.study_id}/{r.dicom_id}.jpg", axis=1)
df.to_csv("data/raw/mimic_selection.csv", index=False)
print(f"Selected {len(df)} images ({df.ViewPosition.value_counts().to_dict()})")

failed = []
for r in tqdm(df.itertuples(), total=len(df), desc="images"):
    dst = OUT / f"{r.dicom_id}.jpg"
    if dst.exists():
        continue                                                   # resume-safe
    for attempt in range(3):
        try:
            resp = s.get(BASE + r.relpath, timeout=120); resp.raise_for_status()
            dst.write_bytes(resp.content); break
        except Exception as e:
            if attempt == 2: failed.append(r.dicom_id)
            time.sleep(2)
print(f"Done. {len(df) - len(failed)} downloaded, {len(failed)} failed.")
