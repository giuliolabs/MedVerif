"""Build one dataset per autoencoder: real NIH vs its own reconstruction (content-matched).
Paths point back into data/processed, so no images are copied."""
from pathlib import Path
import pandas as pd

SRC = Path("data/processed")
real = pd.read_csv(SRC / "splits.csv").query("label == 0")
for vae in ["sdvae", "sdxlvae", "taesd"]:
    out = Path(f"data/exp_{vae}"); out.mkdir(parents=True, exist_ok=True)
    fn = real.path.str.replace("real/", "", regex=False)
    df = pd.concat([
        real.assign(path="../processed/real/" + fn, label=0),
        real.assign(path=f"../processed/recon_{vae}/" + fn, label=1),
    ])
    df.to_csv(out / "splits.csv", index=False)
    print(vae, df.groupby(["split", "label"]).size().unstack().to_dict())
