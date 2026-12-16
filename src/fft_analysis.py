"""Average log-spectrum difference (fake - real). For reconstructions the comparison is
paired (same image), so the map shows only the decoder's fingerprint."""
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from tqdm import tqdm

D, N = Path("data/processed"), 500
names = sorted(p.name for p in (D / "real").glob("*.png"))[:N]

def logspec(path):
    a = np.asarray(Image.open(path).convert("L"), np.float32) / 255.0
    return np.log(np.abs(np.fft.fftshift(np.fft.fft2(a - a.mean()))) + 1e-8)

def radial(img):
    h, w = img.shape; y, x = np.indices(img.shape)
    r = np.hypot(y - h // 2, x - w // 2).astype(int)
    return np.bincount(r.ravel(), img.ravel()) / np.bincount(r.ravel())

real = np.mean([logspec(D / "real" / n) for n in tqdm(names, desc="real")], axis=0)
diffs = {}
for vae in ["sdvae", "sdxlvae", "taesd"]:
    diffs[vae] = np.mean([logspec(D / f"recon_{vae}" / n) - logspec(D / "real" / n)
                          for n in tqdm(names, desc=vae)], axis=0)
syn = sorted((D / "synthetic").glob("*.png"))[:N]
diffs["synthchex (unpaired)"] = np.mean([logspec(p) for p in tqdm(syn, desc="synthchex")], axis=0) - real

out = Path("results/fft"); out.mkdir(parents=True, exist_ok=True)
lim = np.percentile(np.abs(np.stack(list(diffs.values()))), 99)
fig, ax = plt.subplots(1, 4, figsize=(16, 4.4))
for a, (k, v) in zip(ax, diffs.items()):
    im = a.imshow(v, cmap="RdBu_r", vmin=-lim, vmax=lim); a.set_title(k); a.axis("off")
fig.colorbar(im, ax=ax, shrink=0.8, label="log-magnitude difference (fake - real)")
fig.savefig(out / "spectra_diff.png", dpi=150, bbox_inches="tight"); plt.close(fig)

plt.figure(figsize=(7, 4.5))
for k, v in diffs.items():
    rp = radial(v); plt.plot(np.linspace(0, 1, len(rp)), rp, label=k)
plt.axhline(0, color="grey", lw=0.8)
plt.xlabel("spatial frequency (0 = coarse, 1 = finest)"); plt.ylabel("mean log-magnitude difference")
plt.legend(); plt.title("Where in the frequency spectrum each generator differs from real")
plt.savefig(out / "radial_profile.png", dpi=150, bbox_inches="tight")
print("Saved to", out)
