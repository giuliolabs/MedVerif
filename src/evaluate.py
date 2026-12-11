import io, json, argparse
from pathlib import Path
import numpy as np, pandas as pd, torch, timm
from PIL import Image, ImageFilter
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
from tqdm import tqdm
import os

DATA, ARCH = Path(os.environ.get("MEDVERIF_DATA", "data/processed")), "mobilenetv2_100"

def jpeg(img, q):
    buf = io.BytesIO(); img.save(buf, "JPEG", quality=q); buf.seek(0)
    return Image.open(buf).convert("L")

def down_up(img, f):
    w, h = img.size
    return img.resize((int(w * f), int(h * f)), Image.BILINEAR).resize((w, h), Image.BILINEAR)

def noise(img, sigma):
    a = np.asarray(img, np.float32) + np.random.default_rng(0).normal(0, sigma, (img.size[1], img.size[0]))
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))

def screenshot(img):  # rough "photo/screenshot of a PACS screen"
    return jpeg(down_up(img.filter(ImageFilter.GaussianBlur(0.8)), 0.6), 75)

CONDITIONS = {
    "clean": lambda im: im,
    "jpeg_q90": lambda im: jpeg(im, 90),
    "jpeg_q70": lambda im: jpeg(im, 70),
    "jpeg_q50": lambda im: jpeg(im, 50),
    "downscale_0.5": lambda im: down_up(im, 0.5),
    "downscale_0.25": lambda im: down_up(im, 0.25),
    "blur_1.0": lambda im: im.filter(ImageFilter.GaussianBlur(1.0)),
    "noise_5": lambda im: noise(im, 5),
    "screenshot": screenshot,
}

def to_tensor(img):
    x = (np.asarray(img, np.float32) / 255.0 - 0.5) / 0.5
    return torch.from_numpy(x)[None].repeat(3, 1, 1)

def mask_border(img, frac):
    if frac <= 0:
        return img
    a = np.asarray(img).copy(); h, w = a.shape
    mh, mw = int(h * frac), int(w * frac)
    a[:mh, :] = 127; a[-mh:, :] = 127; a[:, :mw] = 127; a[:, -mw:] = 127
    return Image.fromarray(a)

@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/baseline.pt", help="path to trained weights")
    ap.add_argument("--out", default="results/robustness.json", help="where to save results")
    ap.add_argument("--mask", type=float, default=0.0, help="border fraction to grey out")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Evaluating {args.model} on {dev}")
    model = timm.create_model(ARCH, pretrained=False, num_classes=1)
    model.load_state_dict(torch.load(args.model, map_location=dev))
    model.to(dev).eval()

    test = pd.read_csv(DATA / "splits.csv").query("split == 'test'").reset_index(drop=True)
    imgs = [Image.open(DATA / p).convert("L") for p in tqdm(test.path, desc="loading test")]
    y = test.label.values
    results = {}

    for name, fn in CONDITIONS.items():
        probs = []
        for i in tqdm(range(0, len(imgs), 32), desc=name, leave=False):
            batch = torch.stack([to_tensor(mask_border(fn(im), args.mask)) for im in imgs[i:i + 32]]).to(dev)
            with torch.autocast("cuda", enabled=dev == "cuda"):
                probs.append(torch.sigmoid(model(batch).squeeze(1)).float().cpu())
        p = torch.cat(probs).numpy()
        results[name] = {"auc": float(roc_auc_score(y, p)),
                         "balanced_acc": float(balanced_accuracy_score(y, p > 0.5)),
                         "real_flagged_fake": float((p[y == 0] > 0.5).mean()),
                         "fake_passed_real": float((p[y == 1] <= 0.5).mean())}
        r = results[name]
        print(f"{name:15s} AUC {r['auc']:.4f} | bal-acc {r['balanced_acc']:.4f} | "
              f"real->fake {r['real_flagged_fake']:.1%} | fake->real {r['fake_passed_real']:.1%}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(results, open(args.out, "w"), indent=2)
    print(f"\nSaved to {args.out}")

if __name__ == "__main__":
    main()