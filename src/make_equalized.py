import shutil
from pathlib import Path
from PIL import Image, ImageOps
from tqdm import tqdm

SRC, DST = Path("data/processed"), Path("data/processed_eq")
for sub in ["real", "synthetic"]:
    (DST / sub).mkdir(parents=True, exist_ok=True)
    for p in tqdm(sorted((SRC / sub).glob("*.png")), desc=sub):
        ImageOps.equalize(Image.open(p).convert("L")).save(DST / sub / p.name)
shutil.copy(SRC / "splits.csv", DST / "splits.csv")
print("Done:", DST)
