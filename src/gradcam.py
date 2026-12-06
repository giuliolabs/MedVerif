import argparse, json
from pathlib import Path
import numpy as np, pandas as pd, torch, timm
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from tqdm import tqdm

DATA, ARCH = Path("data/processed"), "mobilenetv2_100"

def load(path):
    x = (np.asarray(Image.open(DATA / path).convert("L"), np.float32) / 255.0 - 0.5) / 0.5
    return torch.from_numpy(x)[None].repeat(3, 1, 1)

class GradCAM:
    """Grad-CAM on the last conv block; explains the model's predicted class."""
    def __init__(self, model, layer):
        self.model, self.acts = model, None
        layer.register_forward_hook(self._hook)
    def _hook(self, module, inp, out):
        self.acts = out
        out.retain_grad()
    def __call__(self, x):
        self.model.zero_grad(set_to_none=True)
        logit = self.model(x).squeeze(1)
        sign = torch.where(logit > 0, 1.0, -1.0)            # +: evidence for "fake", -: for "real"
        (logit * sign).sum().backward()
        w = self.acts.grad.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * self.acts).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False).squeeze(1)
        cam = cam / (cam.amax(dim=(1, 2), keepdim=True) + 1e-8)
        return cam.detach().cpu().numpy(), torch.sigmoid(logit).detach().cpu().numpy()

def run(cammer, paths, dev, bs=16):
    cams, probs = [], []
    for i in tqdm(range(0, len(paths), bs), leave=False):
        x = torch.stack([load(p) for p in paths[i:i + bs]]).to(dev)
        c, p = cammer(x); cams.append(c); probs.append(p)
    return np.concatenate(cams), np.concatenate(probs)

def border_fraction(cams, margin=0.10):
    h, w = cams.shape[1:]
    m = np.ones((h, w), bool)
    m[int(h * margin):int(h * (1 - margin)), int(w * margin):int(w * (1 - margin))] = False
    return cams[:, m].sum(1) / (cams.reshape(len(cams), -1).sum(1) + 1e-8)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/robust.pt")
    ap.add_argument("--out", default="results/gradcam_robust")
    ap.add_argument("--n", type=int, default=8, help="examples per class in the grid")
    ap.add_argument("--max_mean", type=int, default=400, help="images per class for the mean map")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = timm.create_model(ARCH, pretrained=False, num_classes=1)
    model.load_state_dict(torch.load(args.model, map_location=dev))
    model.to(dev).eval()
    cammer = GradCAM(model, model.bn2)                       # output of the final conv block

    test = pd.read_csv(DATA / "splits.csv").query("split == 'test'")
    stats, means = {}, {}
    fig, axes = plt.subplots(2, args.n, figsize=(2.2 * args.n, 5))

    for row, (label, name) in enumerate([(0, "real"), (1, "synthetic")]):
        paths = test[test.label == label].path.sample(frac=1, random_state=0).tolist()
        cams, probs = run(cammer, paths[:args.max_mean], dev)
        means[name] = cams.mean(0)
        bf = border_fraction(cams)
        stats[name] = {"n": len(cams), "border_attention_mean": float(bf.mean()),
                       "border_attention_uniform_baseline": 0.36}
        print(f"{name:9s}: border attention {bf.mean():.1%} (uniform would be ~36%), n={len(cams)}")
        for j in range(args.n):
            img = np.asarray(Image.open(DATA / paths[j]).convert("L"))
            ax = axes[row, j]
            ax.imshow(img, cmap="gray"); ax.imshow(cams[j], cmap="jet", alpha=0.4)
            ax.set_title(f"{name}\np(fake)={probs[j]:.2f}", fontsize=8); ax.axis("off")

    fig.tight_layout(); fig.savefig(out / "examples.png", dpi=150); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    for ax, name in zip(axes, ["real", "synthetic"]):
        im = ax.imshow(means[name], cmap="jet", vmin=0, vmax=1)
        ax.set_title(f"Mean Grad-CAM: {name}"); ax.axis("off")
    fig.colorbar(im, ax=axes, shrink=0.8); fig.savefig(out / "mean_maps.png", dpi=150); plt.close(fig)

    json.dump(stats, open(out / "stats.json", "w"), indent=2)
    print(f"\nSaved examples.png, mean_maps.png and stats.json to {out}")

if __name__ == "__main__":
    main()
    