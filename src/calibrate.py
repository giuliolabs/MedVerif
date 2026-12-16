"""Real-only calibration: choose the decision threshold from REAL validation images only
(fixed false-alarm rate), then measure how many fakes from each generator are caught."""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd, torch, timm
from PIL import Image
from tqdm import tqdm

ARCH = "mobilenetv2_100"
TEST_SETS = {"sdvae": "data/exp_sdvae", "sdxlvae": "data/exp_sdxlvae",
             "taesd": "data/exp_taesd", "synthchex": "data/processed"}

def load(root, path):
    x = (np.asarray(Image.open(Path(root) / path).convert("L"), np.float32) / 255.0 - 0.5) / 0.5
    return torch.from_numpy(x)[None].repeat(3, 1, 1)

@torch.no_grad()
def probs(model, root, paths, dev, bs=32):
    out = []
    for i in tqdm(range(0, len(paths), bs), leave=False, desc=Path(root).name):
        x = torch.stack([load(root, p) for p in paths[i:i + bs]]).to(dev)
        with torch.autocast("cuda", enabled=dev == "cuda"):
            out.append(model(x).squeeze(1).float().cpu())          # raw logits: no saturation
    return torch.cat(out).numpy()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/recon_sdvae.pt")
    ap.add_argument("--out", default="results/calibration_recon_sdvae.json")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = timm.create_model(ARCH, pretrained=False, num_classes=1)
    model.load_state_dict(torch.load(args.model, map_location=dev)); model.to(dev).eval()

    # Thresholds from REAL validation images only (no fakes needed)
    s = pd.read_csv("data/processed/splits.csv")
    real_val = s[(s.label == 0) & (s.split == "val")].path.tolist()
    pv = probs(model, "data/processed", real_val, dev)
    thresholds = {"default_0.5": 0.0,
                  "fpr_1pct": float(np.quantile(pv, 0.99)),
                  "fpr_5pct": float(np.quantile(pv, 0.95))}
    print("Thresholds:", {k: round(v, 6) for k, v in thresholds.items()})

    results = {"thresholds": thresholds, "sets": {}}
    for name, root in TEST_SETS.items():
        t = pd.read_csv(Path(root) / "splits.csv").query("split == 'test'")
        p = probs(model, root, t.path.tolist(), dev); y = t.label.values
        row = {}
        for tn, th in thresholds.items():
            row[tn] = {"fakes_caught": float((p[y == 1] > th).mean()),
                       "real_false_alarm": float((p[y == 0] > th).mean())}
        results["sets"][name] = row
        print(f"\n{name}")
        for tn, r in row.items():
            print(f"  {tn:12s} fakes caught {r['fakes_caught']:6.1%} | real false alarms {r['real_false_alarm']:5.1%}")

    Path(args.out).parent.mkdir(exist_ok=True)
    json.dump(results, open(args.out, "w"), indent=2)

if __name__ == "__main__":
    main()
